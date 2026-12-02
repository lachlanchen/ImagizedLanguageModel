"""Verify the E66 full-corpus bundle locally, or explicitly publish an isolated results PR."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

if __package__:
    from .finish_e66_full_corpus import DEFAULT, PUBLIC, verify
else:
    from finish_e66_full_corpus import DEFAULT, PUBLIC, verify

REPOSITORY = "lachlanchen/ImagizedLanguageModel"
BRANCH = "results/e66-full-corpus-workstation"
REL = Path("references/evidence/e66_full_corpus_workstation")


def publish(tree, payload):
    def git(*args):
        return subprocess.check_output(["git", "-C", tree, *args], text=True).strip()

    def gh(*args):
        return subprocess.check_output(
            ["gh", "pr", *args, "--repo", REPOSITORY], text=True
        ).strip()

    git("init", "-q")
    git("remote", "add", "origin", f"git@github.com:{REPOSITORY}.git")
    exists = bool(git("ls-remote", "--heads", "origin", f"refs/heads/{BRANCH}"))
    refs = ["+refs/heads/main:refs/remotes/origin/main"]
    if exists:
        refs.append(f"+refs/heads/{BRANCH}:refs/remotes/origin/{BRANCH}")
    git("fetch", "--no-tags", "--filter=blob:none", "origin", *refs)
    git("sparse-checkout", "set", "--no-cone", "/" + REL.as_posix() + "/")
    git("checkout", "-q", "-b", BRANCH, "origin/" + (BRANCH if exists else "main"))
    paths = {(REL / name).as_posix() for name in PUBLIC}
    if exists:
        changed = set(git("diff", "--name-only", "origin/main...HEAD").splitlines())
        if changed - paths or int(git("rev-list", "--count", "origin/main..HEAD")) > 1:
            raise ValueError("Remote results branch includes other work")

    folder = tree / REL
    folder.mkdir(parents=True, exist_ok=True)
    for name, data in payload.items():
        path = folder / name
        if path.exists() and path.read_bytes() != data:
            raise ValueError(f"Existing published aggregate differs: {name}")
        path.write_bytes(data)
    git("add", "--", *sorted(paths))
    pending = set(git("diff", "--cached", "--name-only").splitlines())
    if pending:
        if pending - paths or exists:
            raise ValueError("Unexpected changes on existing results branch")
        git("commit", "-m", "research(e66): publish verified full-corpus GPU endpoints")
        git("push", "origin", f"HEAD:refs/heads/{BRANCH}")
    elif not git("diff", "--name-only", "origin/main...HEAD"):
        print("Verified aggregates already on main")
        return

    prior = json.loads(
        gh(
            "list",
            "--state",
            "all",
            "--base",
            "main",
            "--head",
            BRANCH,
            "--json",
            "url,state,headRepositoryOwner",
        )
    )
    for pr in prior:
        if (
            pr["headRepositoryOwner"]["login"].casefold()
            == REPOSITORY.split("/")[0].casefold()
        ):
            print(pr["state"], pr["url"])
            return
    body = tree / "pr-body.txt"
    body.write_text(
        "Both full-corpus GPU arms and the registered equal-memory endpoint replay are complete.\n\n"
        "The four aggregate files include both five-minute learning curves, token and memory preparation costs, "
        "end-to-end timing, the literal-character correction, and all sixteen paired block differences.\n",
        encoding="utf-8",
    )
    print(
        gh(
            "create",
            "--draft",
            "--base",
            "main",
            "--head",
            BRANCH,
            "--title",
            "Verified E66 full-corpus curves and equal-memory endpoints",
            "--body-file",
            str(body),
        )
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=DEFAULT)
    p.add_argument(
        "--publish",
        action="store_true",
        help="push the four aggregates and open a draft PR",
    )
    args = p.parse_args()
    dest = verify(args.root.resolve())
    hashes = json.loads((dest / "manifest.json").read_bytes())["files"]
    payload = {name: (dest / name).read_bytes() for name in PUBLIC}
    if any(sha256(v).hexdigest() != hashes[k] for k, v in payload.items()):
        raise ValueError("Aggregate changed after verification")
    if args.publish:
        with TemporaryDirectory(prefix="e66-full-corpus-pr-") as tmp:
            publish(Path(tmp), payload)
    else:
        print("Verified public payload", *(str(REL / k) for k in payload), sep="\n")


if __name__ == "__main__":
    main()
