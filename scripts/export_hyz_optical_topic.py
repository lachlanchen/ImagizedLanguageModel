"""Recover the frozen bag baseline, check every fold, then export the full topic bank."""
import gzip
import json
import torch

from ilm.hyz_factual_reader import Facts,features
from ilm.hyz_optical_topic import OpticalTopic
from ilm.oracle_account_reader import VIEWS
from scripts.etym import oracle_account_data as data
from scripts.fit_hyz_pictured_facts import CODES,MODEL,PUBLIC,SIGN,SIGN_MODEL


def export():
    if (MODEL/"optical_topic.json").exists(): raise FileExistsError("Already exported")
    seal=json.loads((PUBLIC/"freeze.json").read_bytes())
    if data.hash_file(PUBLIC/"freeze.json")!="573b6ee6b6b34f30f0fe4a633651c27bd80b8802848f92f311cbb3f1d6ddd177":
        raise ValueError("Unexpected fold release")
    for path in (CODES,SIGN/"freeze.json"):
        if data.hash_file(path)!=seal["bindings"][str(path.relative_to(data.ROOT))]: raise ValueError("Source changed")
    output=list(data.jsonlines(PUBLIC/"outputs.jsonl.gz"))
    truth={f'{r["piece"]}/{r["group_index"]}':r["features"].get("topic") for r in data.jsonlines(CODES)}
    readings={r["id"]:r for r in data.jsonlines(SIGN/"huadong.emissions.jsonl.gz")}
    bank={}
    checked=0
    def fit(training,docs):
        ids=[k for k in training if truth[k] is not None]
        return Facts.fit([docs[k] for k in ids],[truth[k] for k in ids])
    for view in VIEWS:
        docs={k:features(readings[k]["views"][view]["methods"]["optical"]["ids"],False) for k in truth}
        for piece,train in seal["folds"].items():
            model=fit(train,docs)
            for row in output:
                if row["piece"]==piece:
                    if model.predict(docs[row["id"]])!=row["views"][view]["bag"]["topic"]:
                        raise ValueError("Changed held answer")
                    checked+=1
        bank[view]=fit([r["id"] for r in output],docs).serialize()
    path=MODEL/"optical_topic.json.gz"
    path.write_bytes(gzip.compress(json.dumps(bank,separators=(",",":")).encode(),mtime=0))
    receipt=dict(sign_model_sha256=data.hash_file(SIGN_MODEL),bank_sha256=data.hash_file(path),
                 fold_sha256=data.hash_file(PUBLIC/"freeze.json"),identical_fold_answers=checked,
                 annotated_topics=sum(v is not None for v in truth.values()),classes=sorted(set(truth.values())-{None}))
    (MODEL/"optical_topic.json").write_text(json.dumps(receipt,indent=2)+"\n")
    deployed=OpticalTopic.load()
    source=next(r for r in data.roster("huadong") if r["id"]==output[0]["id"])
    for view in VIEWS:
        actual=deployed.answer(data.strip(source,view),view)
        if actual["sign_ids"]!=readings[source["id"]]["views"][view]["methods"]["optical"]["ids"]:
            raise ValueError("Deployment does not recover optical input")
    print(checked)


if __name__=="__main__":
    torch.set_num_threads(1)
    export()
