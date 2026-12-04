"""Answer fixed edition-based questions about a pictured Huadong inscription."""
from collections import Counter
import gzip
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
from rapidfuzz.distance import Levenshtein
from scipy import sparse

from ilm.oracle_account_reader import Reader


QUESTIONS = {
    "topic": "What is the main subject of this account?",
    "relation": "What action, condition or relation does the charge concern?",
    "divination_day": "On which named day was the divination performed?",
    "event_day": "For which day is the event proposed or expected?",
    "divination_time": "At what time of day was the divination performed?",
    "event_time": "At what time of day is the event proposed or expected?",
    "polarity": "Is the principal event affirmed or negated in the rendering?",
    "weather": "Which weather phenomenon is at issue?",
    "actor": "Who performs the principal action?",
    "patient": "Who or what is affected, moved or placed?",
    "recipient": "Who receives the action, object or communication?",
    "place": "Where does the rendering place the event or its theme?",
}


def features(signs, ordered):
    counts = Counter(("gram", sign) for sign in signs)
    if signs and ordered:
        for k in (2, 3):
            counts.update(("gram", *signs[i:i+k]) for i in range(len(signs)-k+1))
        counts["first", signs[0]] += 1
        counts["last", signs[-1]] += 1
    return counts


class Facts:
    def __init__(self, classes, terms, idf, coef, prior):
        self.classes = classes
        self.index = {tuple(term): i for i,term in enumerate(terms)}
        self.idf = np.array(idf)
        self.coef = np.array(coef)
        self.prior = np.array(prior)

    @classmethod
    def fit(cls, documents, answers):
        classes = sorted(set(answers))
        if not classes:
            return cls([],[],[],[],[])
        freq = Counter()
        for doc in documents:
            freq.update(doc.keys())
        terms = sorted(freq)
        index = {term:i for i,term in enumerate(terms)}
        idf = np.array([1+np.log((1+len(documents))/(1+freq[t])) for t in terms])
        rows, cols, vals = [], [], []
        for i,doc in enumerate(documents):
            for key,count in doc.items():
                j = index[key]
                rows.append(i)
                cols.append(j)
                vals.append(count*idf[j])
        X = sparse.csr_matrix((vals,(rows,cols)),shape=(len(documents),len(terms)))
        norm = np.sqrt(X.multiply(X).sum(axis=1).A1)
        X = X.multiply((1/np.maximum(norm,1e-30))[:,None]).tocsr()
        classes_ix = {value:i for i,value in enumerate(classes)}
        Y = np.eye(len(classes))[[classes_ix[value] for value in answers]]
        prior = Y.mean(axis=0)
        gram = (X @ X.T).toarray()
        gram.flat[::len(gram)+1] += .25
        coef = X.T @ np.linalg.solve(gram,Y-prior)
        return cls(classes,terms,idf,coef,prior)

    def predict(self, doc):
        if not self.classes:
            return None
        terms = sorted((self.index[k],n) for k,n in doc.items() if k in self.index)
        score = self.prior.copy()
        if terms:
            ix, n = zip(*terms)
            weights = np.array(n) * self.idf[list(ix)]
            score += (weights / np.linalg.norm(weights)) @ self.coef[list(ix)]
        largest = score.max()
        tolerance = 1e-12 * max(1.0, abs(largest))
        return self.classes[np.flatnonzero(score >= largest-tolerance)[0]]

    def serialize(self):
        return dict(classes=self.classes,terms=list(self.index),idf=self.idf.tolist(),
                    coef=self.coef.tolist(),prior=self.prior.tolist())


def build_banks(train, view):
    banks = {}
    for field in QUESTIONS:
        admitted = [r for r in train if field in r["answers"]]
        answers = [r["answers"][field] for r in admitted]
        banks[field] = {}
        for method in ("context","bag"):
            docs = [features(r["signs"][view][method],method=="context") for r in admitted]
            banks[field][method] = Facts.fit(docs,answers)
    return banks


def all_predictions(signs, train, banks, view):
    out = {m:{} for m in ("context","bag","nearest","majority")}
    # train is in numerical bone and original group order, including tie breaks.
    dist = [Levenshtein.normalized_distance(signs["context"],r["signs"][view]["context"]) for r in train]
    for field, bank in banks.items():
        for method in ("context","bag"):
            out[method][field] = bank[method].predict(features(signs[method],method=="context"))
        model = bank["context"]
        out["majority"][field] = model.classes[model.prior.argmax()] if model.classes else None
        choices = [(d,i) for i,d in enumerate(dist) if field in train[i]["answers"]]
        out["nearest"][field] = train[min(choices)[1]]["answers"][field] if choices else None
    return out


class PicturedFacts:
    def __init__(self, signs, banks):
        self.signs = signs
        self.banks = banks

    @classmethod
    def load(cls, model="models/hyz_factual_reader", signs="models/oracle_account_reader"):
        folder = Path(model)
        fit = json.loads((folder/"fit.json").read_bytes())
        raw = (folder/"facts.json.gz").read_bytes()
        if sha256(raw).hexdigest()!=fit["files"]["facts.json.gz"] or sha256((Path(signs)/"fit.json").read_bytes()).hexdigest()!=fit["sign_model_sha256"]:
            raise ValueError("Question and sign models do not match the release")
        weights = json.loads(gzip.decompress(raw))
        banks = {v:{field:Facts(**state) for field,state in view.items()} for v,view in weights.items()}
        return cls(Reader.load(signs),banks)

    def answer(self, png, view, field="topic"):
        if field not in QUESTIONS:
            raise ValueError("Choose a registered question")
        dist = self.signs.language.posterior(self.signs.optical(png,view))
        labels = [self.signs.labels[i] for i in dist.argmax(axis=1)]
        code = self.banks[view][field].predict(features(labels,True))
        return dict(question=QUESTIONS[field],answer=code,display=code.replace("_"," ") if code else "Unavailable",
                    view=view,sign_ids=labels,source_sha256=sha256(png).hexdigest())
