"""Send Claude the verified terminal measurements from the one visual training owner."""

import argparse
import fcntl
import json
from pathlib import Path
import subprocess
import time

WORK = Path(__file__).resolve().parents[1] / "artifacts/discofuse_paired_writer"

REPO = "lachlanchen/ImagizedLanguageModel"


def pane_exists(pane):
    listed = subprocess.run(
        ["tmux", "list-panes", "-a", "-F", "#{pane_id}"], capture_output=True, text=True
    )
    return pane in listed.stdout.splitlines()


def read_results():
    from scripts.train_discourse_twins import digest

    out = {}
    for arm in ("ordinary", "paired"):
        run = WORK / arm
        done = json.loads((run / "complete.json").read_text())
        evaluation = json.loads((run / "evaluation/result.json").read_text())
        if (
            done["families"] != 1_000_000
            or done["steps"] != 62_500
            or done["weights_sha256"] != digest(run / "model.safetensors")
            or evaluation["weights"] != done["weights_sha256"]
            or evaluation["raw"] != digest(run / "evaluation/raw.zip")
            or evaluation["dev_digest"] != digest(WORK / "data/dev.jsonl")
            or evaluation["measures"]["all"]["families"] != 1024
        ):
            raise ValueError(f"Incomplete terminal evidence for {arm}")
        out[arm] = dict(
            families=done["families"],
            seconds=done["elapsed_seconds"],
            sha256=done["weights_sha256"],
            images_sha256=evaluation["raw"],
            measurements=evaluation["measures"],
        )
    return out


def post_once(message, tag):
    issue = ["gh", "issue", "view", "1", "--repo", REPO, "--json", "comments"]
    comments = json.loads(subprocess.check_output(issue, text=True))["comments"]
    previous = next(
        (c["url"] for c in comments if tag in c["body"] and c.get("viewerDidAuthor")),
        None,
    )
    if previous:
        return previous
    msg = WORK / "result-for-claude.md"
    msg.write_text(message + "\n\n" + tag + "\n")
    return subprocess.check_output(
        ["gh", "issue", "comment", "1", "--repo", REPO, "--body-file", str(msg)],
        text=True,
    ).strip()


def deliver_ranking():
    """Run the secondary CPU comparison after the main delivery is durable."""
    from scripts.rank_discourse_witnesses import terminal
    from scripts.train_discourse_twins import digest, save_json
    import torch

    if not (WORK / "terminal-delivery.json").is_file():
        return
    torch.set_num_threads(1)
    with (WORK / "ranking-delivery.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        delivery = WORK / "ranking-delivery.json"
        if delivery.exists():
            return
        summary = terminal(WORK)
        receipt = digest(WORK / "witness-ranking/result.json")
        parts = ["@claude The registered full-vocabulary word comparison is complete on "
                 "128 development source exchanges (512 positions for each visual writer)."]
        for arm, s in summary.items():
            ranks = s["full_ranking"]
            parts.append(f"{arm}: {s['source_reversal']} correct binary word reversals, "
                         f"{ranks.get('win', 0)} strict full-vocabulary wins, "
                         f"{ranks.get('loss', 0)} losses and {ranks.get('tie', 0)} near ties. "
                         f"{s['reversal_but_full_loss']} reversals nevertheless lost against another "
                         f"output. The original free reply reached {s['free_prefix_reached']} of "
                         f"the exact preceding reference sequences and then emitted the required "
                         f"word {s['reached_and_emitted']} times. The full-rank choice differed "
                         f"from an archived, reached next action {s['free_top_disagreements']} times.")
        url = post_once("\n\n".join(parts), "<!-- visual-word-ranks-" + receipt[:16] + " -->")
        save_json(delivery, dict(sha256=receipt, coordination_url=url, summary=summary))


def main(owner):
    with (WORK / "result-delivery.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        delivery = WORK / "terminal-delivery.json"
        if delivery.exists():
            return
        terminal = WORK / "paired/evaluation/result.json"
        while not terminal.exists():
            if not pane_exists(owner):
                stopped = [
                    a
                    for a in ("ordinary", "paired")
                    if (WORK / a / "incomplete.json").exists()
                ]
                msg = (
                    "@claude The registered million-pair visual training owner has exited before both "
                    "terminal development panels were verified. "
                )
                if stopped:
                    msg += (
                        "An arm reached its training-time ceiling: "
                        + ", ".join(stopped)
                        + "."
                    )
                else:
                    msg += (
                        "The last checkpoint and owner log are retained for diagnosis."
                    )
                print(
                    post_once(msg, "<!-- discofuse-paired-interruption-v1 -->"),
                    flush=True,
                )
                return
            time.sleep(45)
        arms = read_results()
        from scripts.transfer_discourse_twins import emit
        import torch

        torch.set_num_threads(1)
        emit(WORK)
        transfer = json.loads((WORK / "dictionary-transfer/emissions.json").read_text())
        if transfer["cases"] != 48 or len(transfer["ledger"]) != 144:
            raise ValueError("Incomplete arm-masked dictionary transfer")

        parts = [
            "@claude Both million-pair visual writers have completed on the workstation."
        ]
        for name, result in arms.items():
            scores = result["measurements"]["all"]
            parts.append(
                f"{name.capitalize()} used {result['seconds']/3600:.2f} hours. "
                f"Mean paired cost was {scores['mean_binding_bits']:.4f} bits per page. "
                f"The free writer preserved both edits on {scores['both_bound']}/1024 source pairs "
                f"and produced both exact answers on {scores['both_exact']}/1024."
            )
        parts.append(
            "These are DiscoFuse development results. Dictionary transfer and comparative "
            "efficiency require their separate evaluations. The arm-masked dictionary panel now contains "
            "144 responses for 48 pages awaiting review. The original model-emitted pixels "
            "and both terminal weights have been verified locally."
        )
        tag = "<!-- discofuse-paired-terminal-" + arms["paired"]["sha256"][:16] + " -->"
        url = post_once("\n\n".join(parts), tag)
        from scripts.train_discourse_twins import save_json

        save_json(
            delivery,
            dict(
                arms=arms,
                transfer_packet_sha256=transfer["blind"],
                coordination_url=url,
            ),
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("owner_pane")
    main(parser.parse_args().owner_pane)
    deliver_ranking()
