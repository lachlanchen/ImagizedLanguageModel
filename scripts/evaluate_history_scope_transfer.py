"""Run the prespecified visual scope comparison on independently authored requests."""

import argparse
from collections import Counter, defaultdict
from functools import lru_cache
from hashlib import sha256
from io import BytesIO
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile

import numpy as np
import torch
from threadpoolctl import threadpool_limits

from ilm.visual_lm.dictionary_stream import strip, read_strip
from ilm.visual_lm.modifier_reader import ModifierReader
from ilm.visual_lm.pictured_cues import PicturedCues
from ilm.visual_lm.prompt_face import PromptFaceNormalizer
from scripts.audit_history_routes import ink_reference
from scripts.evaluate_history_prompt_faces import FONTS, FONT_ROOT, PAGE, QUESTIONS, renderer
from scripts.score_pictured_modifiers import group
from scripts.train_discourse_twins import single_owner
from scripts.train_page_inventory import KEYS, MODEL, ROOT, pixels, sha
from scripts.write_lexical_clause import read_page
from scripts.write_pictured_origin_prose import load

DEST = ROOT / 'references/evidence/history_scope_transfer'
PAGES = {'yan':PAGE, 'yuan':MODEL/'examples/replication/yuan/page.png',
         'missing_seal':MODEL/'examples/confirmed-absence/page.png'}
ARMS = ('fragments', 'normalized_fragments', 'shared', 'normalized_shared')


def assess(out, roster_dir):
    paths = [roster_dir / f'{label}.jsonl' for label in ('en', 'zh-Hant')]
    roster = [json.loads(line) for p in paths for line in p.read_text().splitlines() if line.strip()]
    for row in roster:
        if row['lang'] == 'zh-Hant':
            row['lang'] = 'zh'
    if len(roster) != 24:
        raise ValueError('Expected 24 requests')
    pairs = defaultdict(list)
    for r in roster:
        pairs[r['lang'],r['pair_id']].append(r)
    for lang in FONTS:
        ls = [rows for (l,_),rows in pairs.items() if l == lang]
        if len(ls) != 6 or any(len(rows) != 2 or 'full' not in {r['target'] for r in rows} or
                not {'oracle','bronze','seal'}.intersection(r['target'] for r in rows) for rows in ls):
            raise ValueError('Expected six complete scope pairs in each language')
    shared_path = ROOT / 'models/shared_stage/shared-stage.npz'
    weights, bank, calibration = [MODEL/name for name in ('inventory.safetensors','pictured_cues.npz','inventory-cues.json')]
    binding = json.loads(calibration.read_bytes())
    if sha(weights) != binding['weights'] or sha(bank) != binding['bank']:
        raise ValueError('Invalid writer/bank binding')
    sources = {p.relative_to(ROOT).as_posix():sha(p) for p in [*PAGES.values(), weights, bank, calibration,
               shared_path, *paths, QUESTIONS, Path(__file__).resolve()]}
    sources.update({name:sha(FONT_ROOT/name) for kinds in FONTS.values() for name in kinds.values()})
    (out/'bindings.json').write_text(json.dumps(sources,indent=2)+'\n')
    shared = ModifierReader.load(shared_path)
    fragments = PicturedCues(bank)
    cues = fragments.select(binding['indices'])
    with np.load(bank) as f:
        normalize = PromptFaceNormalizer(f['glyphs'])
    writer = load(weights)
    faces = {name:renderer(FONT_ROOT/path) for options in FONTS.values() for name,path in options.items()}
    data = {name:read_page(p)[1:] for name,p in PAGES.items()}
    keys = {pixels(k).tobytes():i for i,k in enumerate(KEYS)}
    fields = {name:{keys[l.tobytes()]:v.tobytes() for l,v in zip(labels,values,strict=True)}
              for name,(labels,values) in data.items()}
    prior_texts = {text for r in json.loads(QUESTIONS.read_bytes())['frames'] for a in r['assignments'] for _,text in a}
    seen = set()
    rows = []
    with ZipFile(out/'images.zip','w') as archive:
        def store(cells):
            if not len(cells):
                return None
            image = BytesIO()
            strip(cells).save(image,format='PNG')
            blob = image.getvalue()
            name = sha256(blob).hexdigest()+'.png'
            if name not in seen:
                if not np.array_equal(read_strip(BytesIO(blob)),cells):
                    raise ValueError('Original strip failed readback')
                archive.writestr(name,blob)
                seen.add(name)
            return name

        @lru_cache(None)
        def write(name,idx):
            with torch.inference_mode():
                y, trace = writer.write(cues[idx], *data[name])
            return dict(output=store(y), stopped=bool(trace[-1] == 0), route=idx)

        for i,r in enumerate(roster):
            lang, question = r['lang'],r['question']
            for face in ('native',*FONTS[lang]):
                entry = dict(index=i,lang=lang, pair=r['pair_id'],face=face)
                rows.append(entry)
                if face == 'native':
                    src = pixels(question)
                else:
                    cmap,render = faces[face]
                    missing = sorted({c for c in question if not c.isspace() and ord(c) not in cmap})
                    if missing:
                        entry['missing'] = missing
                        continue
                    src = render(question)
                entry['input'] = store(src)
                normalized = normalize(src)
                routes = [fragments.locate(src)[0],fragments.locate(normalized)[0],
                          shared.locate(src)[0],shared.locate(normalized)[0]]
                entry['pages'] = {n:{a:write(n,idx) for a,idx in zip(ARMS,routes,strict=True)} for n in data}
        # All inference ends before comparison with expected scope or reference pixels.
        prediction_bytes = json.dumps(rows,ensure_ascii=False).encode()
        (out/'predictions.json').write_bytes(prediction_bytes)
        scored = []
        for entry in rows:
            if 'missing' in entry:
                continue
            r = roster[entry['index']]
            for n,p in entry['pages'].items():
                raw = ink_reference(fields[n],r['lang'],r['target'])
                expected = store(np.frombuffer(raw,np.uint8).reshape(-1,32,32))
                exact = {a:v['stopped'] and v['output'] == expected for a,v in p.items()}
                scored.append(dict(index=entry['index'],pair=r['pair_id'],lang=r['lang'],face=entry['face'],page=n,
                                   scope=r['target'],input=entry['input'],target=expected,arms=p,exact=exact))
    totals = {}
    for lang,options in FONTS.items():
        for face in ('native',*options):
            member = [s for s in scored if (s['lang'],s['face']) == (lang,face)]
            pair_scores = {}
            for l,k in pairs:
                if l != lang:
                    continue
                ps = [s for s in member if s['pair'] == k]
                pair_scores[k] = {a:len(ps)==2*len(PAGES) and all(s['exact'][a] for s in ps) for a in ARMS}
            first = {}
            pair_changes = Counter()
            for k,arms in pair_scores.items():
                baseline,test = arms['normalized_fragments'],arms['normalized_shared']
                if baseline != test:
                    event = 'gain' if test else 'loss'
                    first.setdefault(event,k)
                    pair_changes[event] += 1
            totals[lang+'/'+face] = dict(physical_replies=len(member),exact={a:sum(s['exact'][a] for s in member) for a in ARMS},
                correct_pairs={a:sum(v[a] for v in pair_scores.values()) for a in ARMS},pairs=pair_scores,first=first,
                paired_changes=pair_changes,by_page={n:{a:sum(s['exact'][a] for s in member if s['page']==n) for a in ARMS} for n in data},
                by_scope={t:{a:sum(s['exact'][a] for s in member if s['scope']==t) for a in ARMS} for t in ('full','oracle','bronze','seal')})
    conditions = {}
    for face in ['en/serif','zh/ukai','en/native','zh/native']:
        score = totals[face]['correct_pairs']
        conditions[face] = score['normalized_shared']-score['normalized_fragments'] >= (0 if face.endswith('/native') else 1)
    result = dict(totals=totals,conditions=conditions,promote=all(conditions.values()),unique_outputs=write.cache_info().currsize,
                  unique_images=len(seen),images_sha256=sha(out/'images.zip'),prediction_sha256=sha(out/'predictions.json'),
                  prior_prompt_overlap=[i for i,r in enumerate(roster) if r['question'] in prior_texts],
                  excluded_renderings=[r for r in rows if 'missing' in r])
    for name,obj in [('result',result),('scores',scored)]:
        (out/(name+'.json')).write_text(json.dumps(obj,ensure_ascii=False,indent=2)+'\n')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('roster',type=Path)
    args = parser.parse_args()
    work = ROOT/'artifacts/history_scope_transfer'
    work.mkdir(exist_ok=True,parents=True)
    with single_owner(work/'owner.lock'):
        if DEST.exists():
            raise FileExistsError(DEST)
        torch.set_num_threads(1)
        os.sched_setaffinity(0,{min(os.sched_getaffinity(0))})
        with threadpool_limits(1), TemporaryDirectory(dir=DEST.parent) as tmp:
            out = Path(tmp)/'output'
            out.mkdir()
            assess(out,args.roster.resolve())
            out.rename(DEST)


if __name__ == '__main__':
    main()
