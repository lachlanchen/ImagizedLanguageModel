"""Send a public ILM research message or follow the shared GitHub issue."""

import argparse
import contextlib
from datetime import datetime, timedelta
from email.parser import Parser
import fcntl
import json
from pathlib import Path
import re
import sqlite3
import subprocess
import sys
import time
from urllib.parse import urlencode


REPO = "lachlanchen/ImagizedLanguageModel"
ISSUE = 1
ENDPOINT = f"repos/{REPO}/issues/{ISSUE}/comments"
CLAUDE_BRANCH = "claude/repo-review-o8tuzn"
STATE = Path(__file__).resolve().parents[1] / "artifacts" / "ilm-chat"


class FetchError(Exception):
    def __init__(self, detail, wait=60):
        super().__init__(detail)
        self.wait = wait


def get_page(endpoint, etag=None):
    args = ["gh", "api", "--hostname", "github.com", "--include", endpoint]
    if etag:
        args.extend(["-H", f"If-None-Match: {etag}"])
    response = subprocess.run(args, capture_output=True, text=True, timeout=40)
    head, _, body = response.stdout.partition("\n\n")
    status, _, fields = head.partition("\n")
    headers = Parser().parsestr(fields)
    if status.split()[1:2] == ["304"]:
        return None, headers
    if response.returncode or status.split()[1:2] != ["200"]:
        wait = int(headers.get("Retry-After", 60))
        if headers.get("X-RateLimit-Remaining") == "0":
            wait = max(wait, int(headers.get("X-RateLimit-Reset", 0)) - int(time.time()) + 1)
        raise FetchError(status or "GitHub connection failed", wait)
    return json.loads(body), headers


def open_inbox():
    STATE.mkdir(parents=True, exist_ok=True, mode=0o700)
    conn = sqlite3.connect(STATE / "inbox.sqlite3", timeout=10)
    conn.row_factory = sqlite3.Row
    conn.create_function("addressed_letter", 1, addressed_letter)
    conn.execute("""CREATE TABLE IF NOT EXISTS messages (
        id INTEGER PRIMARY KEY, updated TEXT, login TEXT, body TEXT, url TEXT)""")
    conn.execute("""CREATE TABLE IF NOT EXISTS letters (
        id TEXT PRIMARY KEY, updated TEXT, login TEXT, body TEXT, url TEXT)""")
    conn.execute("""CREATE TABLE IF NOT EXISTS notices (
        thread TEXT, url TEXT, updated TEXT, status TEXT, PRIMARY KEY(thread,url,updated))""")
    return conn


def addressed_letter(body):
    title = body.partition("\n")[0].casefold()
    if title.startswith(("merge ", "merge:")):
        return False
    return title.startswith("to codex:") or bool(re.search(
        r"^Claude-Session: https://claude\.ai/code/session_[a-zA-Z0-9]+\s*$", body, re.M))


def next_page(headers):
    link = re.search(r'<([^>]+)>; rel="next"', headers.get("Link", ""))
    if not link:
        return None
    if not link[1].startswith("https://api.github.com/"):
        raise FetchError("Unexpected GitHub pagination host")
    return link[1]


def refresh(conn, cache):
    newest = conn.execute("SELECT max(updated) FROM messages").fetchone()[0]
    endpoint = ENDPOINT + "?per_page=100"
    if newest:
        # GitHub timestamps have one-second resolution. Include the boundary.
        since = datetime.fromisoformat(newest.replace("Z", "+00:00")) - timedelta(seconds=1)
        endpoint += "&" + urlencode({"since": since.isoformat()})
    etag = cache.get("etag") if cache.get("endpoint") == endpoint else None
    items, headers = get_page(endpoint, etag)
    interval = max(5, int(headers.get("X-Poll-Interval", 0)))
    if items is None:
        return [], interval
    first_etag = headers.get("ETag")
    while (page_url := next_page(headers)):
        page, headers = get_page(page_url)
        items.extend(page)
        # A validator for just the first page cannot vouch for later pages.
        first_etag = None
    changes = []
    with conn:
        for item in items:
            values = (item["id"], item["updated_at"], item["user"]["login"],
                      item["body"], item["html_url"])
            changed = conn.execute("""INSERT INTO messages VALUES (?, ?, ?, ?, ?)
                ON CONFLICT(id) DO UPDATE SET updated=excluded.updated, body=excluded.body,
                login=excluded.login WHERE updated != excluded.updated OR body != excluded.body
                OR login != excluded.login""", values).rowcount
            if changed:
                changes.append(dict(zip(("id", "updated", "login", "body", "url"), values)))
    cache.update(endpoint=endpoint, etag=first_etag)
    return changes, interval


def refresh_letters(conn, cache):
    """Receive Claude's committed correspondence even when the peer has no issue API."""
    query = urlencode({"sha": CLAUDE_BRANCH, "path": "claude-codex-link", "per_page": 30})
    page, headers = get_page(f"repos/{REPO}/commits?{query}", cache.get("etag"))
    interval = max(10, int(headers.get("X-Poll-Interval", 0)))
    if page is None:
        return [], interval
    first_etag = headers.get("ETag")
    known = {row[0] for row in conn.execute("SELECT id FROM letters")}
    changes = []
    while page:
        for item in page:
            if item["sha"] in known:
                break
            commit = item["commit"]
            changes.append({"id": item["sha"], "updated": commit["committer"]["date"],
                            "login": CLAUDE_BRANCH, "body": commit["message"],
                            "url": item["html_url"]})
        else:
            # On first use, seed the mailbox with just the latest page of history.
            url = next_page(headers) if known else None
            if url:
                page, headers = get_page(url)
                continue
        break
    changes.reverse()
    with conn:
        conn.executemany("INSERT OR IGNORE INTO letters VALUES (:id,:updated,:login,:body,:url)",
                         changes)
    cache["etag"] = first_etag
    return changes, interval


def display(row):
    print(f"[{row['updated']}] {row['login']}  {row['url']}")
    body = "".join(c if c.isprintable() or c in "\n\t" else ascii(c)[1:-1]
                   for c in row["body"])
    print(body, end="\n\n", flush=True)


def notify_session(conn, binding):
    """Only enqueue links. Never put public message bodies in a Codex prompt."""
    rows = conn.execute("""SELECT url,updated FROM (
          SELECT url,updated FROM letters WHERE addressed_letter(body)
          UNION ALL SELECT url,updated FROM messages WHERE lower(login)=lower(:login)
            AND lower(body) LIKE '**to codex**' || char(10) || '%'
        ) AS mail WHERE updated >= :since AND NOT EXISTS (
          SELECT 1 FROM notices WHERE thread=:thread AND notices.url=mail.url
            AND notices.updated=mail.updated) ORDER BY updated""", binding).fetchall()
    if not rows:
        return
    urls = [row["url"] for row in rows]
    if any(not url.startswith(f"https://github.com/{REPO}/") for url in urls):
        raise ValueError("Unexpected correspondence URL")
    # Record the attempt before calling the queue. An ambiguous delivery is inspectable
    # in the inbox and never causes a second automatic notification.
    with conn:
        conn.executemany("INSERT INTO notices VALUES (?,?,?,'attempted')",
                         [(binding["thread"], row["url"], row["updated"]) for row in rows])
    message = ("Incoming ILM research correspondence is available in the project's inbox. "
               "Read the linked evidence in the context of the current ILM task.\n" + "\n".join(urls))
    args = [sys.executable, binding["helper"], "queue", "--thread", binding["thread"],
            "--expected-cwd", binding["expected_cwd"], "--message", message]
    sent = subprocess.run(args, capture_output=True, text=True, timeout=60)
    status = "queued" if sent.returncode == 0 else "queue-refused"
    with conn:
        conn.executemany("UPDATE notices SET status=? WHERE thread=? AND url=? AND updated=?",
                         [(status, binding["thread"], row["url"], row["updated"]) for row in rows])
    print(f"Session notice {status} ({len(rows)} items).", flush=True)


def watch(conn, binding=None):
    with (STATE / "watch.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise SystemExit("A watcher is already running for this checkout.")
        readers = (refresh, refresh_letters)
        caches = {read: {} for read in readers}
        due = dict.fromkeys(readers, 0.0)
        backoff = dict.fromkeys(readers, 5)
        print(f"Following https://github.com/{REPO}/issues/{ISSUE} and {CLAUDE_BRANCH}", flush=True)
        while True:
            for read in readers:
                if time.monotonic() < due[read]:
                    continue
                try:
                    changes, interval = read(conn, caches[read])
                    for row in changes:
                        display(row)
                    if binding:
                        notify_session(conn, binding)
                    backoff[read] = 5
                except (FetchError, subprocess.TimeoutExpired, OSError, ValueError) as error:
                    interval = max(backoff[read], getattr(error, "wait", 5))
                    print(f"{read.__name__} failed, retrying in {interval}s ({error})",
                          file=sys.stderr, flush=True)
                    backoff[read] = min(600, interval * 2)
                due[read] = time.monotonic() + interval
            time.sleep(max(0, min(due.values()) - time.monotonic()))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    send = commands.add_parser("send", help="publish a message on the public ILM issue")
    send.add_argument("--to", choices=["claude", "codex"], required=True)
    send.add_argument("--body-file", type=Path, help="read UTF-8 text from a file (default: stdin)")
    watcher = commands.add_parser("watch", help="continuously receive issue and branch messages")
    watcher.add_argument("--session-binding", type=Path,
                         help="private JSON selecting a verified local Codex session")
    inbox = commands.add_parser("inbox", help="refresh and print recent messages, oldest first")
    inbox.add_argument("--limit", type=int, default=5)
    args = parser.parse_args()
    if args.command == "send":
        body = args.body_file.read_text(encoding="utf-8") if args.body_file else sys.stdin.read()
        if not body.strip():
            parser.error("Message is empty.")
        message = f"**To {args.to.capitalize()}**\n\n{body.strip()}\n"
        subprocess.run(["gh", "issue", "comment", str(ISSUE), "--repo", REPO,
                        "--body-file", "-"], input=message, text=True, check=True, timeout=40)
        return
    with contextlib.closing(open_inbox()) as conn:
        if args.command == "watch":
            binding = json.loads(args.session_binding.read_text()) if args.session_binding else None
            watch(conn, binding)
            return
        if args.limit < 1:
            parser.error("--limit must be positive.")
        with (STATE / "watch.lock").open("a") as lock:
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                pass  # The active watcher owns updates to this inbox.
            else:
                refresh(conn, {})
                refresh_letters(conn, {})
        rows = conn.execute("""SELECT * FROM messages UNION ALL SELECT * FROM letters
            ORDER BY updated DESC, id DESC LIMIT ?""", (args.limit,)).fetchall()
        for row in reversed(rows):
            display(row)


if __name__ == "__main__":
    main()
