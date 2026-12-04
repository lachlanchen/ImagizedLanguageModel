"""Reproduce the first correct and first missed native answer in the Qwen panel order."""
import json
from pathlib import Path
import subprocess
import sys
import os

from scripts.etym import oracle_account_data as data


def main():
    public=data.ROOT/"references/evidence/hyz_topic_comparison"
    cases=list(data.jsonlines(public/"cases.jsonl.gz"))
    sources={r["id"]:r for r in data.roster("huadong")}
    for wanted,name in [(True,"first_native_success"),(False,"first_native_error")]:
        row=next(r for r in cases if r["native_hit"]==wanted)
        folder=public/"examples"/name
        folder.mkdir(parents=True,exist_ok=True)
        path=folder/"source.png"
        path.write_bytes(data.strip(sources[row["id"]],"rubbing"))
        if data.hash_file(path)!=row["source"]: raise ValueError("Changed rubbing")
        cmd=[sys.executable,"-m","scripts.replay_hyz_topic","--held-piece",row["piece"],
             "--view","rubbing","--source",str(path)]
        raw=subprocess.check_output(cmd,env=dict(os.environ,OPENBLAS_NUM_THREADS="1",OMP_NUM_THREADS="1"))
        observed=json.loads(raw)
        if observed["answer"]!=row["native"] or observed["source_sha256"]!=row["source"]:
            raise ValueError("Held model did not replay")
        (folder/"held_answer.json").write_bytes(raw)
        (folder/"edition.json").write_text(json.dumps({k:row[k] for k in ("id","account","piece","gold","qwen_text","stop")},indent=2)+"\n")
        print(name,row["account"],row["gold"],observed["answer"])


if __name__=="__main__":
    main()
