"""Measure whether printed questions about the archived 言 page survive a change of face."""

import os
from collections import Counter, defaultdict
from functools import lru_cache
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile

import numpy as np
import torch
from fontTools.ttLib import TTFont
from PIL import Image, ImageDraw, ImageFont
from threadpoolctl import threadpool_limits

from ilm.visual_lm.dictionary_stream import read_strip, strip
from ilm.visual_lm.pictured_cues import PicturedCues
from ilm.visual_lm.prompt_face import PromptFaceNormalizer
from scripts.audit_history_routes import ink_reference
from scripts.score_pictured_modifiers import group
from scripts.train_discourse_twins import single_owner
from scripts.train_page_inventory import KEYS, MODEL, ROOT, pixels, sha
from scripts.write_lexical_clause import read_page
from scripts.write_pictured_origin_prose import load

DEST = ROOT / 'references/evidence/history_prompt_face'
QUESTIONS = ROOT / 'references/evidence/named_example_history_v1/panel.json'
PAGE = MODEL / 'examples/catalogue-yan/page.png'
FONTS = {
    'en': {'serif': 'dejavu/DejaVuSerif.ttf', 'mono': 'dejavu/DejaVuSansMono.ttf'},
    'zh': {'ukai': 'arphic/ukai.ttc', 'uming': 'arphic/uming.ttc'},
}
FONT_ROOT = Path('/usr/share/fonts/truetype')


def renderer(filename):
    with TTFont(filename, fontNumber=0) as file:
        coverage = set(file.getBestCmap())
    font = ImageFont.truetype(str(filename), 25, index=0)

    @lru_cache(maxsize=8192)
    def tile(c):
        image = Image.new('L', (32, 32))
        l, t, r, b = font.getbbox(c)
        ImageDraw.Draw(image).text(((32-r+l)//2-l, (32-b+t)//2-t), c, fill=255, font=font)
        return np.asarray(image)

    def render(text):
        return np.stack([tile(c) for c in text])
    return coverage, render


def run(out):
    weights, bank, calibration = [MODEL / s for s in ('inventory.safetensors', 'pictured_cues.npz', 'inventory-cues.json')]
    binding = json.loads(calibration.read_bytes())
    if sha(weights) != binding['weights'] or sha(bank) != binding['bank']:
        raise ValueError('Historical writer or instruction bank differs from calibration')
    with np.load(bank) as f:
        normalize = PromptFaceNormalizer(f['glyphs'])
    router = PicturedCues(bank)
    cues = router.select(binding['indices'])
    writer = load(weights)
    _, labels, values = read_page(PAGE)
    lookup = {pixels(k).tobytes(): i for i, k in enumerate(KEYS)}
    fields = {lookup[k.tobytes()]: v.tobytes() for k, v in zip(labels, values, strict=True)}
    frames = json.loads(QUESTIONS.read_bytes())['frames']
    trials, seen = [], set()
    (out/'page.png').write_bytes(PAGE.read_bytes())
    with ZipFile(out/'images.zip', 'w') as archive:
        def store(cells):
            if not len(cells):
                return None
            b = BytesIO()
            strip(cells).save(b, format='PNG')
            data = b.getvalue()
            member = sha256(data).hexdigest() + '.png'
            if member not in seen:
                if not np.array_equal(read_strip(BytesIO(data)), cells):
                    raise ValueError('Failed pixel round trip')
                archive.writestr(member, data)
                seen.add(member)
            return member

        @lru_cache(None)
        def emission(idx):
            with torch.inference_mode():
                answer, trace = writer.write(cues[idx], labels, values)
            return answer.tobytes(), store(answer), bool(trace[-1] == 0)

        @lru_cache(None)
        def expected(lang, task):
            raw = ink_reference(fields, lang, task)
            return raw, store(np.frombuffer(raw, np.uint8).reshape(-1, 32, 32))

        @lru_cache(1024)
        def route(raw):
            return router.locate(np.frombuffer(raw, np.uint8).reshape(-1, 32, 32))[0]

        faces = {name: renderer(FONT_ROOT / file) for kinds in FONTS.values() for name, file in kinds.items()}
        for frame in frames:
            lang = frame['lang']
            for assignment, items in enumerate(frame['assignments']):
                for slot, (task, question) in enumerate(items):
                    target, ref_png = expected(lang, task)
                    native = pixels(question)
                    native_route = route(native.tobytes())
                    for face in ('native', *FONTS[lang]):
                        row = dict(lang=lang, kind=frame['kind'], frame=frame['frame'], assignment=assignment,
                                   slot=slot, task=task, question=question, face=face, target=ref_png)
                        trials.append(row)
                        if face == 'native':
                            source = native
                        else:
                            cmap, render = faces[face]
                            missing = sorted({c for c in question if not c.isspace() and ord(c) not in cmap})
                            if missing:
                                row['missing'] = missing
                                continue
                            source = render(question)
                        row['input'] = store(source)
                        converted = normalize(source)
                        row['changed_cells'] = int(np.any(converted != source, axis=(1, 2)).sum())
                        for arm, seq in [('raw', source), ('optical', converted)]:
                            idx = route(seq.tobytes())
                            result, answer_png, stop = emission(idx)
                            row[arm] = dict(route=idx, route_correct=idx == group(lang, task),
                                            matches_native_pixels=answer_png == emission(native_route)[1],
                                            output=answer_png, stopped=stop, exact=stop and result == target)
    totals = {}
    for lang, kinds in FONTS.items():
        for face in ('native', *kinds):
            selected = [r for r in trials if r['lang'] == lang and r['face'] == face]
            ok = [r for r in selected if 'input' in r]
            frame_rows = defaultdict(list)
            for r in selected:
                frame_rows[r['kind'], r['frame']].append(r)
            summary = dict(enrolled=len(selected), rendered=len(ok), missing=dict(Counter(c for r in selected for c in r.get('missing', []))),
                           frames=len(frame_rows), evaluable_frames=sum(all('input' in r for r in rs) for rs in frame_rows.values()))
            for a in ('raw','optical'):
                summary[a] = dict(exact=sum(r[a]['exact'] for r in ok), route=sum(r[a]['route_correct'] for r in ok),
                                  same_native_output=sum(r[a]['matches_native_pixels'] for r in ok),
                                  stopped=sum(r[a]['stopped'] for r in ok),
                                  frames=sum(all('input' in r and r[a]['exact'] for r in rs) for rs in frame_rows.values()))
            for event, before, after in [('gain', False, True), ('loss', True, False)]:
                cases = [r for r in ok if r['raw']['exact'] == before and r['optical']['exact'] == after]
                summary[event] = len(cases)
                summary['first_'+event] = cases[0] if cases else None
            totals[lang+'/'+face] = summary
    conditions = {name: bool(s['rendered'] and (s['optical']['exact']-s['raw']['exact'])/s['rendered'] >=
                  (-0.02 if name.endswith('/native') else 0.1)) for name,s in totals.items()}
    files = [weights, bank, calibration, PAGE, QUESTIONS, Path(__file__).resolve(), ROOT/'ilm/visual_lm/prompt_face.py']
    evidence = dict(totals=totals, conditions=conditions, supported=all(conditions.values()), unique_images=len(seen),
                    executed_cues=emission.cache_info().currsize, archives={'images.zip':sha(out/'images.zip')},
                    files={str(p.relative_to(ROOT)): sha(p) for p in files},
                    fonts={file:sha(FONT_ROOT/file) for kinds in FONTS.values() for file in kinds.values()})
    for name, obj in [('trials', trials), ('result', evidence)]:
        (out/(name+'.json')).write_text(json.dumps(obj, ensure_ascii=False, indent=2)+'\n')


def main():
    scratch = ROOT / 'artifacts/history_prompt_face'
    scratch.mkdir(parents=True,exist_ok=True)
    with single_owner(scratch/'run.lock'):
        if DEST.exists():
            raise FileExistsError(DEST)
        torch.set_num_threads(1)
        os.sched_setaffinity(0, {min(os.sched_getaffinity(0))})
        with threadpool_limits(1), TemporaryDirectory(dir=DEST.parent) as tmp:
            out = Path(tmp)/'result'
            out.mkdir()
            run(out)
            out.rename(DEST)


if __name__ == '__main__':
    main()
