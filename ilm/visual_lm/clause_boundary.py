"""Choose among frozen literal clause edits using full-sentence optical boundary scores."""

from hashlib import sha256
import json
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import load_file
from torch import nn

from .clause_split import ClauseSplitter
from .natural_reason import CELL
from .optical_rewrite import optical_words

CONFIG = dict(seed=261210, epochs=8, batch=128, sort_window=1024, channels=48,
              dilations=[1, 2, 4, 8, 16, 32, 64], bins=20, learning_rate=0.001,
              weight_decay=0.01, grad_clip=1.0, min_source=8, max_source=100,
              feature_size=193, optimizer="AdamW", arithmetic="float32")
PARENT_SHA = "6faaf7d9e60dd72cff07179b9e667ee1685ed80f1c156e85dc50432da5b92cad"


def descriptor(run):
    """Unsigned byte features: 8x8 means for the full run and its edge glyphs, then width."""
    cells = np.frombuffer(run, dtype=np.uint8).reshape(-1, CELL, CELL)
    if not len(cells):
        raise ValueError("Empty word-image run")
    def pool(im):
        return np.rint(im.reshape(8, 4, 8, im.shape[1]//8).mean(axis=(1,3))).astype(np.uint8).ravel()
    strip = cells.transpose(1,0,2).reshape(CELL,-1)
    return np.concatenate((pool(strip),pool(cells[0]),pool(cells[-1]),[min(len(cells),255)])).astype(np.uint8)


class BoundaryNetwork(nn.Module):
    def __init__(self):
        super().__init__()
        h = CONFIG["channels"]
        self.projection = nn.Linear(CONFIG["feature_size"], h)
        self.layers = nn.ModuleList(nn.Conv1d(h,h,3,padding=d,dilation=d) for d in CONFIG["dilations"])
        self.norms = nn.ModuleList(nn.LayerNorm(h) for _ in self.layers)
        self.scorer = nn.Sequential(nn.Linear(2*h,h), nn.GELU(), nn.Linear(h,1))

    def forward(self, features, lengths):
        # At index i the boundary separates words i-1 and i.
        x = features.float() / 255.
        x = torch.cat((x[:,:,:-1],torch.log1p(features[:,:,-1:].float())/4.),dim=-1)
        pos = torch.arange(x.shape[1],device=x.device)
        mask = (pos[None,:] < lengths[:,None]).unsqueeze(-1)
        x = self.projection(x) * mask
        for conv,norm in zip(self.layers,self.norms,strict=True):
            update = conv(x.transpose(1,2)).transpose(1,2)
            x = norm(x + torch.nn.functional.gelu(update)) * mask
        prev = torch.nn.functional.pad(x[:,:-1],(0,0,1,0))
        scores = self.scorer(torch.cat((prev,x),dim=-1)).squeeze(-1)
        legal = (pos[None,:]>=3) & (pos[None,:]<=lengths[:,None]-3)
        return scores.masked_fill(~legal, -torch.inf)


def position_bin(site, length):
    return min(CONFIG["bins"]-1, CONFIG["bins"]*site//length)


def site_winners(words, literal):
    """Return the minimum original rank at each applicable site, before ranking across sites."""
    n = len(words)
    if not 6 <= n <= 100:
        return {}
    hashes = [sha256(w).digest() for w in words]
    winners = {}
    for (left, width, right), table in literal.tables.items():
        for site in range(3, n-width-2):
            end = site+width
            k = tuple(hashes[site-left:site]), tuple(hashes[site:end]), tuple(hashes[end:end+right])
            for order, stable, action, support, denominator in table.get(k,()):
                if n-width+len(action)-1 > 100:
                    continue
                rank = (*order,site,stable)
                if site not in winners or rank<winners[site][0]:
                    winners[site] = rank,width,action,support,denominator
    return winners


def literal_proposal(words, literal, site, winner):
    rank,width,action,support,denominator = winner
    br = action.index(None)
    groups = [words[:site]+[literal.ink[t] for t in action[:br]],
              [literal.ink[t] for t in action[br+1:]]+words[site+width:]]
    meta = dict(arm="literal",split=True,source_words=len(words),splice=site,consumed=width,
                copy_span=None,copy_target=None,support=support,denominator=denominator,
                operation=sha256(rank[-1].encode()).hexdigest())
    return groups,meta


class ClauseBoundaryWriter:
    def __init__(self, model_dir, arm):
        if arm not in ("literal","position","learned"):
            raise ValueError(f"Unknown boundary arm {arm!r}")
        self.arm = arm
        root = Path(model_dir)
        if sha256((root/"operations.zip").read_bytes()).hexdigest()!=PARENT_SHA:
            raise ValueError("Literal operation bank differs from the frozen parent")
        self.literal = ClauseSplitter(root,"literal")
        state = json.loads((root/"config.json").read_bytes())
        if state["config"]!=CONFIG:
            raise ValueError("Incompatible boundary configuration")
        self.prior = state["position_prior"]
        self.net = None
        if arm=="learned":
            self.net = BoundaryNetwork()
            self.net.load_state_dict(load_file(str(root/"boundary.safetensors"),device="cpu"),strict=True)
            self.net.eval()

    def _proposals(self,image):
        words = optical_words(image)
        winners = site_winners(words,self.literal)
        parent_groups,parent = self.literal.answer(image)
        if not winners:
            if parent.get("split") or parent_groups!=[words]:
                raise ValueError("Literal abstention mismatch")
            return [],words
        ordered = sorted(winners,key=lambda s:winners[s][0])
        scores = None
        if self.net is not None:
            with torch.inference_mode():
                desc=torch.from_numpy(np.stack([descriptor(w) for w in words]))
                scores=self.net(desc[None],torch.tensor([len(words)]))[0].tolist()
        rows=[]
        for rank,site in enumerate(ordered):
            groups,decision=literal_proposal(words,self.literal,site,winners[site])
            if rank==0 and (groups!=parent_groups or decision!=parent):
                raise ValueError("Per-site winners do not reproduce the literal parent")
            rows.append(dict(splice=site,groups=groups,literal_decision=decision,literal_best=(rank==0),
                             literal_rank=rank,position_score=self.prior[position_bin(site,len(words))],
                             learned_score=None if scores is None else scores[site]))
        return rows,words

    def proposals(self,image):
        """One dict per available splice, in original literal rank order; the first is the baseline."""
        return self._proposals(image)[0]

    def _reply(self,choice,words,n,reason):
        if choice is None:
            return [words],dict(arm=self.arm,split=False,splice=None,source_words=len(words),
                                sites=n,reason=reason)
        decision=choice["literal_decision"]
        return choice["groups"],dict(**{**decision,"arm":self.arm},sites=n,literal_decision=decision,
                                     literal_rank=choice["literal_rank"],literal_best=choice["literal_best"],
                                     position_score=choice["position_score"],learned_score=choice["learned_score"])

    def answer_at(self,image,splice):
        """Realize the frozen winner at the supplied splice, or explicitly report its absence."""
        rows,words=self._proposals(image)
        return self._reply(next((r for r in rows if r["splice"]==splice),None),words,len(rows),
                           "no_proposal_at_splice")

    def answer(self,image):
        rows,words=self._proposals(image)
        if not rows:
            return self._reply(None,words,0,"no_applicable_operation")
        choice=rows[0] if self.arm=="literal" else max(rows,key=lambda r:r[self.arm+"_score"])
        return self._reply(choice,words,len(rows),None)
