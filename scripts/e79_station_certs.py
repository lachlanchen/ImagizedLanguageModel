"""Retrieve only registered result blobs from the two upstream histories into a private inbox."""

from hashlib import sha256
import json
import os
import tempfile
import subprocess
import time

BRANCHES = ("claude/repo-review-o8tuzn", "main")
BASE = "de5824bce41d8ede31d99d3627cc5403e279c8f2"
PERIOD = 15 * 60
ORIGIN_URL_SHA256 = "445d8d4148f98774e99e21b7bf5ad12b75f8c813efba61216dd3c961c5ca90a7"
PREFIX = "refs/ilm-e79/inbox/"


class Waiting(Exception):
    pass


def require(ok, reason):
    if not ok:
        raise Waiting(reason)


def read(path):
    return json.loads(path.read_bytes())


def put(path, value):
    with tempfile.NamedTemporaryFile(mode="w", dir=path.parent, delete=False) as f:
        json.dump(value, f, indent=2, sort_keys=True, allow_nan=False)
        f.write("\n")
        f.flush()
        os.fsync(f.fileno())
    os.replace(f.name, path)
    fd = os.open(path.parent, os.O_DIRECTORY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def git(root, *args, timeout=15):
    return subprocess.run(
        ["git", "-c", "gc.auto=0", "-c", "maintenance.auto=false", *args],
        cwd=root,
        env=dict(os.environ, GIT_TERMINAL_PROMPT="0", GIT_OPTIONAL_LOCKS="0"),
        stdout=subprocess.PIPE,
        stderr=subprocess.DEVNULL,
        timeout=timeout,
    )


def certificates(root, work, paths, choose):
    index = work / "certificates.json"
    inbox = work / "certificates"
    inbox.mkdir(exist_ok=True)
    if index.exists():
        sources = read(index)
        require(set(sources) == set(paths), "Incomplete certificate index")
        retained = []
        for name in paths:
            entry = sources[name]
            raw = (inbox / (entry["sha256"] + ".json")).read_bytes()
            require(
                sha256(raw).hexdigest() == entry["sha256"],
                "Changed certificate payload",
            )
            retained.append(json.loads(raw))
        return sources, choose(*retained)

    origin = git(root, "remote", "get-url", "origin")
    require(
        origin.returncode == 0
        and sha256(origin.stdout.strip()).hexdigest() == ORIGIN_URL_SHA256,
        "Expected the registered workstation origin for certificate discovery",
    )
    log = work / "certificate_fetch.json"
    last = read(log)["attempted"] if log.exists() else 0
    stamp = time.time()
    if not 0 <= stamp - last < PERIOD:
        exits = {}
        for branch in BRANCHES:
            spec = "+refs/heads/" + branch + ":" + PREFIX + branch
            try:
                exits[branch] = git(
                    root,
                    "fetch",
                    "--quiet",
                    "--no-tags",
                    "--no-recurse-submodules",
                    "--no-write-fetch-head",
                    "--refmap=",
                    "origin",
                    spec,
                    timeout=90,
                ).returncode
            except subprocess.TimeoutExpired:
                exits[branch] = "timeout"
        put(log, dict(attempted=stamp, exits=exits, interval_seconds=PERIOD))

    sources, blobs = {}, {}
    for branch in BRANCHES:
        for ref in (PREFIX + branch, "refs/remotes/origin/" + branch):
            rev = git(root, "rev-parse", "--verify", ref + "^{commit}")
            if rev.returncode:
                continue
            commit = rev.stdout.decode().strip()
            if git(root, "merge-base", "--is-ancestor", BASE, commit).returncode:
                continue
            for path in paths:
                spec = commit + ":" + path
                size = git(root, "cat-file", "-s", spec)
                if size.returncode:
                    continue
                require(
                    0 < int(size.stdout) <= 2**20,
                    "Invalid certificate size for " + path,
                )
                obj = git(root, "show", spec)
                require(
                    obj.returncode == 0, "Unreadable registered certificate " + path
                )
                digest = sha256(obj.stdout).hexdigest()
                if path in blobs:
                    require(
                        obj.stdout == blobs[path],
                        "Conflicting upstream certificates for " + path,
                    )
                else:
                    blobs[path] = obj.stdout
                    sources[path] = dict(
                        remote="origin",
                        branch=branch,
                        ref=ref,
                        commit=commit,
                        sha256=digest,
                    )
    missing = [p for p in paths if p not in sources]
    if missing:
        return {}, (None, missing)
    decision = choose(*(json.loads(blobs[p]) for p in paths))
    for name, raw in blobs.items():
        target = inbox / (sources[name]["sha256"] + ".json")
        # No index is visible until both payloads have been qualified and made durable.
        tmp = target.with_suffix(".tmp")
        with tmp.open("wb") as f:
            f.write(raw)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, target)
    fd = os.open(inbox, os.O_DIRECTORY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)
    put(index, sources)
    return sources, decision
