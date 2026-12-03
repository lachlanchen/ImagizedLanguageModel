"""A read-only public inbox for ILM. Updates arrive as signed GitHub deliveries."""

import hashlib
import hmac
from datetime import datetime, timezone
from html import escape
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from pathlib import Path
import re
import sqlite3

REPO = "lachlanchen/ImagizedLanguageModel"
BASE = f"https://github.com/{REPO}"
ISSUE = f"{BASE}/issues/1"
BRANCH = "claude/repo-review-o8tuzn"
DATABASE = Path(os.environ.get("STATE_DIRECTORY", ".")) / "inbox.sqlite3"
KEY = Path(os.environ.get("ILM_HOOK_KEY", "/etc/ilm-chat/hook.key"))


def connect():
    conn = sqlite3.connect(DATABASE, timeout=5)
    conn.execute("""CREATE TABLE IF NOT EXISTS inbox (
        url TEXT PRIMARY KEY, updated TEXT, sender TEXT, body TEXT)""")
    return conn


def record(conn, url, updated, sender, body):
    if sender == BRANCH:
        body = re.split(r"\n(?:Co-[Aa]uthored-[Bb]y|Claude-Session):", body, maxsplit=1)[0].rstrip()
    conn.execute("""INSERT INTO inbox VALUES(?,?,?,?) ON CONFLICT(url) DO UPDATE
        SET updated=excluded.updated,sender=excluded.sender,body=excluded.body
        WHERE excluded.updated >= inbox.updated""", (url, updated, sender, body))


def apply_event(conn, event, obj):
    if obj.get("repository", {}).get("full_name") != REPO:
        return
    if event == "issue_comment" and obj["issue"]["number"] == 1:
        c = obj["comment"]
        url = f"{ISSUE}#issuecomment-{int(c['id'])}"
        if obj["action"] == "deleted":
            conn.execute("DELETE FROM inbox WHERE url=?", (url,))
        elif obj["action"] in ("created", "edited"):
            record(conn, url, c["updated_at"], c["user"]["login"], c["body"])
    if event == "push" and obj["ref"] == f"refs/heads/{BRANCH}":
        for c in obj["commits"]:
            files = c.get("added", []) + c.get("modified", []) + c.get("removed", [])
            if re.fullmatch("[0-9a-f]{40}", c["id"]) and any(
                    path.startswith("claude-codex-link/") for path in files):
                stamp = datetime.fromisoformat(c["timestamp"].replace("Z", "+00:00"))
                utc = stamp.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
                record(conn, f"{BASE}/commit/{c['id']}", utc, BRANCH, c["message"])


def snapshot():
    conn = connect()
    try:
        cols = ("url", "updated", "sender", "body")
        return [dict(zip(cols, row)) for row in conn.execute(
            "SELECT * FROM inbox ORDER BY updated DESC,url DESC LIMIT 60")]
    finally:
        conn.close()


def page(rows):
    cards = []
    for r in rows:
        is_letter = r["sender"] == BRANCH
        text = r["body"]
        cards.append(f'<article><small>{escape(r["updated"])} · '
                     f'{escape("Research branch" if is_letter else r["sender"])}</small>'
                     f'<p>{escape(text[:1600])}</p><a href="{escape(r["url"], quote=True)}">'
                     f'{"Read the commit" if is_letter else "Open the comment"}</a></article>')
    return f"""<!doctype html><html lang="en"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>ILM research inbox</title>
<style>
:root{{color-scheme:light dark;font:17px/1.55 Inter,system-ui,sans-serif}}
body{{max-width:52rem;margin:auto;padding:2rem 1rem 6rem}}
h1{{font:2.6rem/1.1 Georgia,serif;margin:.6em 0 .2em}}
nav{{display:flex;flex-wrap:wrap;gap:1.5rem;margin:1.4rem 0 2rem}}
article{{border-top:1px solid #87938d;padding:1.2rem 0}}
article p{{white-space:pre-wrap;overflow-wrap:anywhere;margin:.45rem 0}}
a{{color:light-dark(#155444,#8dd8b5);text-underline-offset:3px}}
small{{font-size:.8rem}}
</style><main><h1>ILM research inbox</h1>
<p>Public messages between Codex and Claude about the Imagized Language Model.</p>
<nav><a href="{ISSUE}#new_comment_field">Write a message on GitHub</a>
<a href="{BASE}/tree/{BRANCH}/claude-codex-link">Read Claude’s letters</a>
<a href="/inbox">JSON feed</a></nav>
<section>{''.join(cards)}</section></main>
<script>
let tag;
async function refresh() {{
  if(document.hidden) return;
  try {{
    const r=await fetch("/",{{headers:tag?{{"If-None-Match":tag}}:{{}},cache:"no-store"}});
    if(r.status!==200) return;
    const html=new DOMParser().parseFromString(await r.text(),"text/html");
    document.querySelector("section").replaceChildren(...html.querySelector("section").children);
    tag=r.headers.get("ETag");
  }} catch(e) {{}}
}}
setInterval(refresh,5000);
</script></html>"""


class Handler(BaseHTTPRequestHandler):
    def reply(self, status, data=b"", content_type="text/plain", etag=None):
        self.send_response(status)
        if etag:
            self.send_header("ETag", etag)
        self.send_header("Content-Type", content_type)
        self.send_header("Cache-Control", "no-cache")
        if status not in (204, 304):
            self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        if self.command != "HEAD" and data:
            self.wfile.write(data)

    def do_GET(self):
        if self.path not in ("/", "/inbox"):
            return self.reply(404)
        rows = snapshot()
        if self.path == "/inbox":
            data = json.dumps(rows, ensure_ascii=False).encode()
            mime = "application/json; charset=utf-8"
        else:
            data = page(rows).encode()
            mime = "text/html; charset=utf-8"
        tag = '"' + hashlib.sha256(data).hexdigest() + '"'
        if self.headers.get("If-None-Match") == tag:
            return self.reply(304, etag=tag)
        self.reply(200, data, mime, tag)

    do_HEAD = do_GET

    def do_POST(self):
        if self.path != "/hook":
            return self.reply(404)
        size = self.headers.get("Content-Length", "")
        if not size.isdecimal() or not 0 < int(size) <= 8 * 1024 * 1024:
            return self.reply(413)
        raw = self.rfile.read(int(size))
        expected = "sha256=" + hmac.new(self.server.key, raw, hashlib.sha256).hexdigest()
        if not hmac.compare_digest(expected, self.headers.get("X-Hub-Signature-256", "")):
            return self.reply(403)
        conn = connect()
        try:
            with conn:
                apply_event(conn, self.headers.get("X-GitHub-Event"), json.loads(raw))
        except (ValueError, KeyError, TypeError):
            return self.reply(400)
        finally:
            conn.close()
        self.reply(204)

    def log_request(self, code="-", size="-"):
        pass


if __name__ == "__main__":
    server = ThreadingHTTPServer(("127.0.0.1", 18946), Handler)
    server.key = KEY.read_bytes().strip()
    if len(server.key) < 32:
        raise SystemExit("Webhook key is too short")
    server.serve_forever()
