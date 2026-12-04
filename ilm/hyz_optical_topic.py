"""Deploy the registered order-free topic classifier from optical sign counts."""
import gzip
from hashlib import sha256
import json
from pathlib import Path

from ilm.hyz_factual_reader import Facts, QUESTIONS, features
from ilm.oracle_account_reader import Reader


class OpticalTopic:
    def __init__(self, signs, banks):
        self.signs = signs
        self.banks = banks

    @classmethod
    def load(cls, model="models/hyz_factual_reader", signs="models/oracle_account_reader"):
        directory=Path(model)
        seal=json.loads((directory/"optical_topic.json").read_bytes())
        state=(directory/"optical_topic.json.gz").read_bytes()
        if sha256(state).hexdigest()!=seal["bank_sha256"] or sha256((Path(signs)/"fit.json").read_bytes()).hexdigest()!=seal["sign_model_sha256"]:
            raise ValueError("Optical topic assets changed")
        banks={v:Facts(**record) for v,record in json.loads(gzip.decompress(state)).items()}
        return cls(Reader.load(signs),banks)

    def answer(self,png,view):
        q=self.signs.optical(png,view)
        labels=[self.signs.labels[i] for i in q.argmax(1)]
        choice=self.banks[view].predict(features(labels,False))
        return dict(question=QUESTIONS["topic"],answer=choice,display=choice.replace("_"," "),
                    method="optical_sign_counts",view=view,source_sha256=sha256(png).hexdigest(),sign_ids=labels)
