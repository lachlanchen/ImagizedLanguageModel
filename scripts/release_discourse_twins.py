"""Package terminal visual writers and catalogue their original held page and answer PNGs."""

from collections import Counter
from hashlib import sha256
from io import BytesIO
import json
from math import comb
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory
from zipfile import ZipFile, ZIP_DEFLATED

from PIL import Image
from scripts.train_discourse_twins import ROOT, WORK, digest

ARMS = ('ordinary', 'paired')
PUBLIC = ROOT / 'references/evidence/discofuse_paired_writer'
MODELS = ROOT / 'models/discofuse_visual_twins'


def save(p, obj):
    p.write_text(json.dumps(obj, ensure_ascii=False, indent=2) + '\n')


def pixel_id(blob):
    with Image.open(BytesIO(blob)) as im:
        image = im.convert('L')
        return (image.size, sha256(image.tobytes()).digest())


def package(stage):
    dest = stage / 'evidence'
    models = stage / 'models'
    models.mkdir()
    dest.mkdir()
    terminal = json.loads((WORK / 'terminal-delivery.json').read_bytes())
    scores = {}
    manifests = {}
    for arm in ARMS:
        src = WORK / arm
        model_dir = models / arm
        model_dir.mkdir()
        fit = json.loads((src / 'complete.json').read_bytes())
        report = json.loads((src / 'evaluation/result.json').read_bytes())
        if (fit['families'],len(report['cases'])) != (1_000_000,1024):
            raise ValueError('Incomplete training or development coverage')
        hashes = {}
        for name in ('model.safetensors','motors.zip','complete.json','progress.jsonl'):
            shutil.copyfile(src/name,model_dir/name)
            hashes[name] = digest(model_dir/name)
        if hashes['model.safetensors'] != report['weights'] or hashes['motors.zip'] != fit['motors_sha256']:
            raise ValueError('Terminal model payload drift')
        if digest(src/'evaluation/raw.zip') != report['raw'] or report['raw'] != terminal['arms'][arm]['images_sha256']:
            raise ValueError('Original inference archive changed')
        shutil.copyfile(src/'evaluation/result.json',dest/(arm+'.json'))
        manifests[arm] = dict(weights=hashes,source_archive=report['raw'],result=digest(dest/(arm+'.json')),
                              measures=report['measures'],seconds=fit['elapsed_seconds'],steps=fit['steps'],
                              positions=fit['positions'],parameters=fit['parameters'])
        scores[arm] = report['cases']
    roster = [r['id'] for r in scores['ordinary']]
    if len(set(roster)) != 1024 or roster != [r['id'] for r in scores['paired']]:
        raise ValueError('Development evaluations use different rosters')
    seen = set()
    mappings = []
    events = {metric:Counter() for metric in ('exact','bound')}
    samples = {}
    spellings = ('source','target','answer','copy-control')
    with ZipFile(WORK/'ordinary/evaluation/raw.zip') as ordinary, ZipFile(WORK/'paired/evaluation/raw.zip') as paired, ZipFile(dest/'held-images.zip','w',ZIP_DEFLATED,compresslevel=3) as release:
        for i, ident in enumerate(roster):
            case = dict(id=ident, versions=[])
            for side in range(2):
                images = {}
                for name in spellings:
                    path = f'{i:04d}/{side}-{name}.png'
                    blobs = [z.read(path) for z in (ordinary,paired)]
                    if name != 'answer' and blobs[0] != blobs[1]:
                        raise ValueError(f'Mismatched shared input, target or copying control at {path}')
                    for arm,b in zip(ARMS,blobs):
                        key = sha256(b).hexdigest()+'.png'
                        if key not in seen:
                            release.writestr(key,b)
                            seen.add(key)
                        images[arm if name=='answer' else name] = key
                    if name=='target':
                        target = pixel_id(blobs[0])
                    elif name=='answer':
                        for arm,blob in zip(ARMS,blobs):
                            verdict = scores[arm][i]['free'][side]
                            exact = bool(verdict['stopped'] and pixel_id(blob)==target)
                            if exact != verdict['exact']:
                                raise ValueError(f'Pixel recount disagrees for {arm}, case {i}, side {side}')
                case['versions'].append(images)
            for metric in events:
                flags = tuple(all(v[metric] for v in scores[a][i]['free']) for a in ARMS)
                decision = {(False,True):'gain',(True,False):'loss',(True,True):'both',(False,False):'neither'}[flags]
                events[metric][decision] += 1
                if metric=='exact' and decision not in samples:
                    samples[decision] = dict(row=i,id=ident,files=case['versions'])
            mappings.append(case)
    save(dest/'held-index.json',mappings)
    for outcome, example in samples.items():
        folder = dest/'examples'/outcome
        folder.mkdir(parents=True)
        with ZipFile(dest/'held-images.zip') as archive:
            for side,images in enumerate(example['files']):
                for kind,name in images.items():
                    (folder/f'{side}-{kind}.png').write_bytes(archive.read(name))
    for c in events.values():
        changed = c['gain']+c['loss']
        c['sign_test_two_sided'] = min(1., 2*sum(comb(changed,i) for i in range(min(c['gain'],c['loss'])+1))/2**changed)
    save(dest/'release.json',dict(cases=1024,versions_per_case=2,arms=manifests,comparisons=events,
         distinct_pngs=len(seen),archive_sha256=digest(dest/'held-images.zip'),index_sha256=digest(dest/'held-index.json'),
         selection='First occurrence in original development order for each paired exact-match outcome.',
         examples=samples, dataset_manifest=digest(PUBLIC/'manifest.json'),
         attribution='Wikipedia contributors via DiscoFuse (Geva et al. 2019), CC BY-SA 3.0. Modified into glyph images and generated revisions.'))


if __name__ == '__main__':
    if MODELS.exists() or (PUBLIC/'terminal').exists():
        raise FileExistsError('Terminal export has already been installed')
    with TemporaryDirectory(dir=ROOT/'artifacts') as t:
        stage = Path(t)
        package(stage)
        (stage/'models').rename(MODELS)
        (stage/'evidence').rename(PUBLIC/'terminal')
