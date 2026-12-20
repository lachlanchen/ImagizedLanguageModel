"""Verify the current reading edition against original answer pixels and model scores."""
from collections import Counter
from hashlib import sha256
from io import BytesIO
from gzip import open as open_gzip
from math import fsum, isclose
import json
from pathlib import Path
from zipfile import ZipFile

import fitz
import numpy as np
from lxml import etree
from openpyxl import load_workbook
from PIL import Image


PAPER=Path(__file__).resolve().parent
FIG=PAPER/'figures'
ARCHIVES=PAPER/'evidence'
EVIDENCE=PAPER.parents[1]/'references/evidence'


def read(path):
    return json.loads(path.read_text())


def hash_file(path):
    return sha256(path.read_bytes()).hexdigest()


def bitmap(blob):
    with Image.open(BytesIO(blob)) as image:
        return image.size,sha256(image.convert('RGB').tobytes()).hexdigest()


def shown(doc,page):
    return Counter(bitmap(doc.extract_image(info['xref'])['image']) for info in page.get_image_info(xrefs=True))


def verify_passage_strips(details):
    def array(z, name):
        return np.load(BytesIO(z.read('fiction/'+name+'.npy')), allow_pickle=False)

    def strips(z, name):
        x = array(z, name+'-pixels')
        offsets = array(z, name+'-offsets')
        return [x[a:b] for a, b in zip(offsets[:-1], offsets[1:], strict=True)]

    def check(z, member, cells):
        with Image.open(BytesIO(z.read(member))) as im:
            ink = np.asarray(im.convert('L')) < 128
        h, w = ink.shape
        packed = np.packbits(ink.reshape(h//32, 32, w//32, 32).transpose(0, 2, 1, 3).reshape(-1, 1024), axis=1)
        assert np.array_equal(packed[:len(cells)], cells) and not packed[len(cells):].any()

    with ZipFile(ARCHIVES/'learned_passage_words.zip') as z, ZipFile(ARCHIVES/'learned_passage_examples.zip') as small:
        gold = [strips(z, 'gold'+str(j)) for j in range(3)]
        emitted = strips(z, 'intact')
        present = array(z, 'present')
        first = next(i for i in range(len(emitted)) if not present[i] and np.array_equal(gold[0][i], emitted[i]))
        check(small, f'{first}/reference.png', gold[0][first])
        check(small, f'{first}/output.png', emitted[first])
        stream = [strips(z, 'stream'+str(j)) for j in range(3)]
        rows = array(z, 'stream-rows')
        ends = array(z, 'ends')
        j = next(j for j,i in enumerate(rows) if not ends[i,:2].any() and all(np.array_equal(stream[k][j], gold[k][i]) for k in (0,1)))
        idx = int(rows[j])
        assert details['examples'] == [first, idx]
        space = np.zeros((1,128),np.uint8)
        for name, words in [('output',[r[j] for r in stream]), ('reference',[r[idx] for r in gold])]:
            check(small, f'{idx}/{name}.png', np.concatenate((words[0],space,words[1],space,words[2])))


def verify_consecutive_strips(figures, scores):
    source = ARCHIVES / 'causal_book_streams.zip'
    clips = ARCHIVES / 'causal_book_examples.zip'
    assert hash_file(source) == figures['archive'] == scores['archive']
    assert hash_file(clips) == figures['clips']

    def array(z, key):
        return np.load(BytesIO(z.read(key + '.npy')), allow_pickle=False)

    def word(z, key, row):
        offsets = array(z, key + '-offsets')
        return array(z, key + '-pixels')[offsets[row]:offsets[row+1]]

    with ZipFile(source) as z, ZipFile(clips) as small:
        for eg in figures['examples']:
            group = eg['dataset']
            mode = eg['mode']
            row = eg['archive_index']
            key = group + '/' + mode
            assert array(z, key + '/indices')[row] == eg['index']
            for role, prefix, idx, length in [
                ('output', key + '/word', row, eg['length']),
                ('gold', group + '/gold', eg['index'], 3)
            ]:
                parts = []
                for step in range(1, length+1):
                    w = word(z, prefix + str(step), idx)
                    if len(w):
                        if parts:
                            parts.append(np.zeros((1,128), dtype=np.uint8))
                        parts.append(w)
                cells = np.concatenate(parts)
                with Image.open(BytesIO(small.read(key+'/'+role+'.png'))) as im:
                    ink = np.asarray(im.convert('L')) < 128
                h,w = ink.shape
                result = np.packbits(ink.reshape(h//32,32,w//32,32).transpose(0,2,1,3).reshape(-1,1024), axis=1)
                assert np.array_equal(cells, result[:len(cells)]) and not result[len(cells):].any()


def verify_optical_field(details):
    def arr(z, k):
        return np.load(BytesIO(z.read(k+'.npy')), allow_pickle=False)

    def first(z, key):
        end = arr(z,key+'/offsets')[1]
        return arr(z,key+'/pixels')[:end]

    source = ARCHIVES/'optical_field_outputs.zip'
    sampled = ARCHIVES/'optical_field_samples.zip'
    clips = ARCHIVES/'optical_field_examples.zip'
    assert (hash_file(source),hash_file(sampled),hash_file(clips)) == tuple(details[k] for k in ('source','samples','clips'))
    assert details['selection']=={'row':0,'seed':6101,'input_tail':64}
    with ZipFile(source) as a, ZipFile(sampled) as b, ZipFile(clips) as c:
        cells = {'input': arr(a,'given/input-pixels')[0,-64:], 'reference':arr(a,'given/published-pixels')[0],
                 'greedy':first(a,'long'), 'sample':first(b,'6101')}
        for key, expected in cells.items():
            with Image.open(BytesIO(c.read(key+'.png'))) as im:
                ink = np.asarray(im.convert('L'))<128
            h,w=ink.shape
            packed=np.packbits(ink.reshape(h//32,32,w//32,32).transpose(0,2,1,3).reshape(-1,1024),axis=1)
            assert np.array_equal(packed[:len(expected)],expected) and not packed[len(expected):].any()


def verify_spatial_ink(writer):
    folder = EVIDENCE / "duan_spatial_ink"
    result = read(folder / "result.json")
    independent = read(folder / "verification.json")
    model = PAPER.parents[1] / "models/duan_spatial_ink/frequencies.npz"
    assert result["old_score_sha256"] == writer["score"] and result["old_freeze_sha256"] == writer["freeze"]
    assert hash_file(model) == result["byte_model_sha256"]
    assert hash_file(folder / "tiles.bin") == result["distinct_wire_sha256"]
    assert hash_file(folder / "tiles.jsonl.gz") == result["ledger_sha256"]
    with open_gzip(folder / "tiles.jsonl.gz", "rt") as stream:
        tiles = [json.loads(line) for line in stream]
    total = sum(row["occurrences"] for row in tiles)
    assert total == result["unseen_occurrences"] and len(tiles) == result["distinct_unseen"] == independent["verified_forms"]
    assert len({row["tile"] for row in tiles}) == len(tiles)
    offset = 0
    for row in tiles:
        assert row["offset"] == offset
        offset += row["frame_bytes"]
    assert offset == (folder / "tiles.bin").stat().st_size == independent["spatial_frame_bytes"]
    assert model.stat().st_size == independent["additional_model_bytes"] == result["stored_model_bytes"]
    old = fsum(row["iid_escape_bits"] * row["occurrences"] for row in tiles) / total
    new = fsum(row["spatial_escape_bits"] * row["occurrences"] for row in tiles) / total
    assert isclose(old, result["old_unseen_bpg"]) and isclose(new, result["new_unseen_bpg"])
    scores = read(EVIDENCE / "duan_glyph_writer/score.json")
    for arm, values in result["arms"].items():
        control = scores["arms"][arm]["likelihood"]
        assert values["events"] == control["events"] and isclose(values["old_bpe"], control["bits_per_event"])
        assert isclose(values["new_bpe"], values["old_bpe"] + (new - old) * total / values["events"])
    assert result["greedy_unchanged_certificate"]
    assert result["unseen_probability_upper_bound"] < result["best_seen_or_eos_lower_bound"]
    return dict(result=hash_file(folder / "result.json"), verification=hash_file(folder / "verification.json"))


def verify_kangxi_source():
    folder = EVIDENCE / "duan_kangxi"
    result = read(folder / "result.json")
    assert all(hash_file(folder / name) == digest for name, digest in result["assets"].items())
    coverage = read(folder / "coverage.json")
    review = read(folder / "material_review.json")
    replay = read(folder / "pixel_replay.json")
    assert hash_file(folder / "train.jsonl.gz") == coverage["ledger_sha256"]
    assert hash_file(folder / "coverage.json") == replay["coverage_sha256"]
    assert hash_file(folder / "examples.zip") == replay["examples_sha256"]
    assert review["packet_sha256"] == coverage["training_review_packet_sha256"]
    with open_gzip(folder / "train.jsonl.gz", "rt") as stream:
        eligible = [row for line in stream if (row := json.loads(line))["eligible"]]
    assert len(eligible) == coverage["counts"]["eligible"]
    for arm in ("native", "exchanged_native"):
        hits = [row for row in eligible if row[arm]]
        assert len(hits) == coverage["counts"][arm] == replay["per_condition"][arm]
        assert len({row["head"] for row in hits}) == coverage["heads"][arm]
    for panel, cases in review["panels"].items():
        assert [case["id"] for case in cases] == coverage["panel_ids"][panel]
        assert sum(case["material"] for case in cases) == review["counts"][panel]["material"]
    assert result["qualifies"] and review["qualifies"]
    return dict(result=hash_file(folder / "result.json"), coverage=hash_file(folder / "coverage.json"),
                review=hash_file(folder / "material_review.json"),
                pixels=hash_file(folder / "pixel_replay.json"))


def main():
    folder=EVIDENCE/'book_order_prior_v1'
    charts=read(folder/'figures.json')
    for name,receipt in [('book_order_translations.zip','generation'),('book_order_continuations.zip','prose')]:
        assert hash_file(ARCHIVES/name)==read(folder/(receipt+'.json'))['archive']
    assert read(folder/'meaning.json')['archive']==read(folder/'generation.json')['archive']
    assert hash_file(folder/'grammar_scores.npz')==read(folder/'grammar.json')['score_file']
    assert hash_file(ARCHIVES/'book_order_discourse.npz')==read(folder/'discourse.json')['arrays']
    news=read(folder/'meaning.json')
    assert news['totals']['news']=={'baseline':1,'intact':1,'scrambled':1,'reference':107,'foil':0} and not news['passed']
    raw_origins=read(EVIDENCE/'pictured_path_translation_v1/origins.json')
    plates=[(x['file'],x['items'],x['file']+'.pptx') for x in charts]
    memory=EVIDENCE/'book_page_memory_v1'
    details=read(memory/'figure.json'); outcome=read(memory/'result.json')
    assert hash_file(ARCHIVES/'book_page_words.zip')==details['archive']==outcome['archive']
    assert hash_file(ARCHIVES/'book_page_memory_examples.zip')==details['examples']
    assert read(memory/'audit.json')['output_recounts']==5*outcome['eligible']
    passage=EVIDENCE/'passage_selector_v1'
    learned=read(passage/'figure.json')
    scored=read(passage/'scores.json')
    assert hash_file(ARCHIVES/'learned_passage_words.zip')==learned['archive']==scored['archive']
    assert hash_file(ARCHIVES/'learned_passage_examples.zip')==learned['clips']
    verify_passage_strips(learned)
    new = EVIDENCE/'causal_book_words_v1'
    consecutive = read(new/'figures.json')
    results = read(new/'scores.json')
    rich = read(new/'dense_counts.json')['combined']
    verify_consecutive_strips(consecutive, results)
    optical = read(EVIDENCE/'optical_field_v1/figure.json')
    verify_optical_field(optical)
    dictionary=read(EVIDENCE/'dictionary_parts_v1/figure.json')
    assert dictionary['archive']==hash_file(ARCHIVES/'dictionary_typeface_answers.zip')
    with ZipFile(ARCHIVES/'dictionary_typeface_answers.zip') as records:
        samples=[json.loads(line) for line in records.open('predictions.jsonl')]
        for example in dictionary['examples']:
            correct=example['reference']==example['two_faces']
            selected=next(r for r in samples if r['condition']==example['condition'] and (r['reference']==r['two_faces'])==correct)
            assert all(selected[k]==v for k,v in example.items())
    plates[:0] = [(v['file'], v['items'], v['file']+'.pptx') for v in (dictionary,optical,consecutive['panels'][0])]
    plates.append(('Pictured_path_origins',[r for r in raw_origins['items'] if r['type']=='strip'],'Pictured_source_paths.pptx'))
    stream=read(EVIDENCE/'dictionary_stream_v1/figure.json')
    assert stream['archive']==hash_file(ARCHIVES/'dictionary_stream_replays.zip')
    plates.insert(0,(stream['file'],stream['items'],stream['file']+'.pptx'))
    graph=read(EVIDENCE/'word_graph_v1/figure.json')
    free=read(EVIDENCE/'word_graph_v1/free_replay.json')
    lexical=ARCHIVES/'word_graph_samples.zip'
    assert hash_file(lexical)==graph['archive']
    assert hash_file(ARCHIVES/'word_graph_continuations.zip')==free['archive']
    with ZipFile(lexical) as z:
        sample=json.loads(z.read('cases.json'))
        assert sample['hit']['rank']==1 and sample['miss']['rank']>1
        assert sample['card']['pred']==sample['card']['target'][::-1]
    plates.insert(0,(graph['file'],graph['items'],graph['file']+'.pptx'))
    transfer=read(EVIDENCE/'lexical_clause_v1/figure.json')
    transfer_result=read(EVIDENCE/'lexical_clause_v1/score.json')
    assert hash_file(ARCHIVES/'lexical_clause_outputs.zip')==transfer['archive']
    counts=[[transfer_result['counts'][p+'/'+a+'/all']['both_pages'] for p in ('direct','scope')] for a in ('paired','unaided','localized')]
    assert counts==list(transfer['series'].values())
    plates.insert(0,(transfer['file'],transfer['items'],transfer['file']+'.pptx'))
    prose=read(EVIDENCE/'pictured_origin_prose_v1/figure.json')
    natural=read(EVIDENCE/'pictured_origin_prose_v1/score.json')
    assert hash_file(ARCHIVES/'origin_prose_output_examples.zip')==prose['archive']
    figures_prose=[[natural['counts'][arm+'/0'][metric] for metric in ('families_both','families_exact')] for arm in ('once','repeated')]
    assert figures_prose==list(prose['series'].values())
    plates.insert(0,(prose['file'],prose['items'],prose['file']+'.pptx'))
    question=read(EVIDENCE/'optical_question_v1/figure.json')
    answer=read(EVIDENCE/'optical_question_v1/result.json')
    assert hash_file(ARCHIVES/'optical_question_outputs.zip')==question['archive']
    question_counts=[[sum(answer['cases'][f'{arm}/{lang}/{kind}']['hit'] for kind in ('origin','term','language','gloss')) for arm in ('direct','quarters','ordered','oracle')] for lang in ('en','zh')]
    assert question_counts==list(question['series'].values())
    plates.insert(0,(question['file'],question['items'],question['file']+'.pptx'))
    scope=read(EVIDENCE/'scope_field_v1/figure.json')
    field=read(EVIDENCE/'scope_field_v1/result.json')
    scope_counts=[[field['scores'][f'{arm}/natural/{lang}/{domain}']['hit'] for domain in ('origin','historical') for lang in ('en','zh')] for arm in ('local','persistent')]
    assert scope['ladder']==hash_file(EVIDENCE/'scope_ladder_v1/frozen_writers.json')
    history=read(EVIDENCE/'sourced_history_v1/figure.json')
    written=read(EVIDENCE/'sourced_history_v1/result.json')
    history_counts=[[written['stats'][f'repeated/new/{lang}/{kind}/original']['exact'] for kind in ('full','list','reverse')] for lang in ('en','zh')]
    for info,counts_measured in ((scope,scope_counts),(history,history_counts)):
        assert list(info['series'].values())==counts_measured
        assert hash_file(ARCHIVES/info['items'][0]['archive'])==info['archive']
        plates.insert(0,(info['file'],info['items'],info['file']+'.pptx'))
    editable_comparisons={question['file']:(question_counts,302/1152),prose['file']:(figures_prose,290/240),
                          scope['file']:(scope_counts,289/384),history['file']:(history_counts,285/128)}
    inventory=read(EVIDENCE/'page_inventory_v1/figure.json')
    result_path=EVIDENCE/'page_inventory_v1/calibrated_results.json'
    routed=read(result_path)
    assert hash_file(result_path)==inventory['results']
    assert hash_file(ARCHIVES/'page_inventory_outputs.zip')==inventory['archive']
    inventory_counts=[[routed['edits'][f'confirmation/inventory/{mode}/{lang}']['exact'] for mode in ('direct','first','calibrated','intended')] for lang in ('en','zh')]
    assert list(inventory['series'].values())==inventory_counts
    with ZipFile(ARCHIVES/'page_inventory_outputs.zip') as clip:
        for name, pieces in inventory['pieces'].items():
            raw=clip.read(name)
            assert name == sha256(raw).hexdigest()+'.png'
            arrays=[np.asarray(Image.open(BytesIO(clip.read(piece)))) for piece in pieces]
            assert np.array_equal(np.concatenate(arrays,axis=1), np.asarray(Image.open(BytesIO(raw))))
    for row in inventory['items']:
        assert row['member']==row['sha256']+'.png'
    plates.insert(0,(inventory['file'],inventory['items'],inventory['file']+'.pptx'))
    editable_comparisons[inventory['file']]=(inventory_counts,270/32)
    modifier=read(EVIDENCE/'pictured_modifiers_v1/figure.json')
    modifier_result=EVIDENCE/'pictured_modifiers_v1/result.json'
    assert modifier['result']==hash_file(modifier_result)
    trial=read(modifier_result)
    assert hash_file(ARCHIVES/'pictured_modifier_outputs.zip')==modifier['archive']
    modifier_counts=[[sum(trial['routes'][f'{mode}/{lang}/{kind}']['correct'] for kind in ('stage','order','gloss')) for mode in ('fragment','local','pooled','ordered')] for lang in ('en','zh')]
    assert list(modifier['series'].values())==modifier_counts
    plates.insert(1,(modifier['file'],modifier['items'],modifier['file']+'.pptx'))
    editable_comparisons[modifier['file']]=(modifier_counts,250/20)
    shared=read(EVIDENCE/'shared_stage_v1/figure.json')
    shared_result=EVIDENCE/'shared_stage_v1/result.json'
    assert shared['result']==hash_file(shared_result)
    assert hash_file(ARCHIVES/'shared_stage_outputs.zip')==shared['archive']
    stage_trial=read(shared_result)
    stage_modes=('fragment','ordered','canonical-stage','shared-stage')
    stage_counts=[[sum(row['correct']==3 for key,row in stage_trial['frames'].items() if key.startswith(f'{mode}/{lang}/')) for mode in stage_modes] for lang in ('en','zh')]
    assert list(shared['series'].values())==stage_counts
    for j,answer in enumerate(stage_trial['examples'][shared['example']]['answers']):
        assert shared['items'][2*j+1]['member']==answer
    inclusive=read(EVIDENCE/'named_example_history_v1/figure.json')
    inclusive_result=EVIDENCE/'named_example_history_v1/result.json'
    assert inclusive['result']==hash_file(inclusive_result)
    assert hash_file(ARCHIVES/'selected_and_complete_outputs.zip')==inclusive['archive']
    current=read(inclusive_result)
    inclusive_counts=[[current['routes'][f'{mode}/{lang}/pairs/frame']['correct'] for mode in ('fragments','previous','unnamed','named')] for lang in ('en','zh')]
    assert list(inclusive['series'].values())==inclusive_counts
    prior_examples=stage_trial['examples']['zh-gain']['answers']
    assert [i['member'] for i in inclusive['items'][:2]]==prior_examples
    owner=PAPER.parents[1]/'models/named_example_history/examples'
    files=[owner/'yan-named/question.png',owner/'yan-deployed/answer.png',owner/'yan-named/answer.png']
    assert [i['sha256'] for i in inclusive['items'][2:5]]==[hash_file(p) for p in files]
    with Image.open(files[1]) as full, ZipFile(ARCHIVES/'selected_and_complete_outputs.zip') as z:
        for inset in inclusive['enlarged']:
            j=inset['index']
            with Image.open(BytesIO(z.read(inset['member']))) as excerpt:
                assert np.array_equal(np.asarray(full.crop((32*j,0,32*(j+1),32)).convert('L')), np.asarray(excerpt.convert('L')))
    plates.insert(2,(inclusive['file'],inclusive['items'],inclusive['file']+'.pptx'))
    editable_comparisons[inclusive['file']]=(inclusive_counts,40)
    natural=read(EVIDENCE/'visual_reason_passage_v1/figure.json')
    natural_stats=read(EVIDENCE/'visual_reason_passage_v1/result.json')
    assert natural['result']==hash_file(EVIDENCE/'visual_reason_passage_v1/result.json')
    assert natural['packed']==hash_file(ARCHIVES/'natural_reason_display_crops.zip')
    assert natural['crop_result']==hash_file(EVIDENCE/'visual_suffix_writer_v1/result.json')
    for study in ('natural_reason_writer_v1','visual_reason_passage_v1','visual_suffix_writer_v1'):
        assert hash_file(ARCHIVES/(study+'_outputs.zip'))==read(EVIDENCE/study/'result.json')['archive']
    paired_folder=EVIDENCE/'paired_reason_revision'
    paired=read(paired_folder/'figure.json')
    paired_rows=read(paired_folder/'outputs.json')
    paired_result=read(paired_folder/'result.json')
    paired_grades=read(paired_folder/'first_assessment.json')['grades']
    assert paired['result']==hash_file(paired_folder/'result.json')
    assert paired_result['archive']==paired_rows['archive']==hash_file(ARCHIVES/'paired_reason_revision.zip')
    assert paired['packed']==hash_file(ARCHIVES/'paired_reason_display_ink.zip')
    assert all(sum(paired_grades[r['id']]['complete'] and r['stopped'] for r in paired_rows['entries']
                   if r['arm']==arm and r['version']==v.lower())==n
               for v,ns in paired['series'].items() for arm,n in zip(paired['arms'],ns,strict=True))
    with ZipFile(ARCHIVES/'paired_reason_display_ink.zip') as display:
        for transform in paired['transforms']:
            with ZipFile(ARCHIVES/transform['archive']) as original:
                raw=original.read(transform['member'])
            assert sha256(raw).hexdigest()==transform['raw_sha']
            with Image.open(BytesIO(raw)) as im:
                pix=np.array(im.convert('L'))
            if transform.get('last_line'):
                pix=pix[-32:]
            cells=[]
            for top in range(0,pix.shape[0],32):
                gap=7
                for x in range(0,pix.shape[1],32):
                    block=pix[top:top+32,x:x+32]
                    idx=np.flatnonzero(block.min(axis=0)<255)
                    if not len(idx):
                        gap=7
                        continue
                    if cells: cells.append(np.full((32,gap),255,dtype=np.uint8))
                    cells.append(block[:,idx[0]:idx[-1]+1])
                    gap=2
            with Image.open(BytesIO(display.read(transform['compact']))) as im:
                assert np.array_equal(np.array(im.convert('L')),np.concatenate(cells,axis=1))
    readings=[[natural_stats['arms'][a][k] for a in natural['arms']] for k in ('full','partial')]
    assert readings==list(natural['series'].values())
    assert plates[6][0]==prose['file']
    plates[6]=(paired['file'],paired['items'],paired['file']+'.pptx')
    editable_comparisons[paired['file']]=(list(paired['series'].values()),29)
    pdf=PAPER/'manuscript.pdf'
    assert hash_file(pdf)==hash_file(PAPER/'visual_language_paper.pdf')
    ctx_folder=EVIDENCE/'contextual_optical_edit'
    ctx=read(ctx_folder/'figure.json')
    ctx_score=read(ctx_folder/'assessment.json')
    assert ctx['study']==hash_file(ctx_folder/'assessment.json')
    assert ctx['archive']==hash_file(ARCHIVES/'contextual_edit_reviewed_outputs.zip')
    assert ctx['strips']==hash_file(ARCHIVES/'contextual_edit_figure_strips.zip')
    with ZipFile(ARCHIVES/'contextual_edit_reviewed_outputs.zip') as full, ZipFile(ARCHIVES/'contextual_edit_figure_strips.zip') as crops:
        for item in ctx['transforms']:
            raw=full.read(item['full'])
            assert sha256(raw).hexdigest()==item['raw']
            with Image.open(BytesIO(raw)) as im:
                pix=np.asarray(im.convert('L'))
            runs=[]
            for y in range(0,pix.shape[0],32):
                run=[]
                for x in range(0,pix.shape[1],32):
                    block=pix[y:y+32,x:x+32]
                    active=np.flatnonzero((block<255).any(axis=0))
                    if len(active):
                        run.append(block[:,active[0]:active[-1]+1])
                    elif run:
                        runs.append(run)
                        run=[]
                if run: runs.append(run)
            a,b=item['range']
            assert 0<=a<b<=len(runs)
            excerpt=[]
            for run in runs[a:b]:
                if excerpt: excerpt.append(np.full((32,7),255,np.uint8))
                for i,cell in enumerate(run):
                    if i: excerpt.append(np.full((32,2),255,np.uint8))
                    excerpt.append(cell)
            with Image.open(BytesIO(crops.read(item['compact']))) as im:
                assert np.array_equal(np.asarray(im.convert('L')),np.concatenate(excerpt,axis=1))
    ctx_counts=[[ctx_score['arms'][arm][field] for arm in ctx['order']] for field in ('useful','damaging')]
    assert list(ctx['series'].values())==ctx_counts
    plates.insert(7,(ctx['file'],ctx['items'],ctx['file']+'.pptx'))
    editable_comparisons[ctx['file']]=(ctx_counts,5.0)
    clause_dir=EVIDENCE/'visual_clause_split'
    clause=read(clause_dir/'figure.json')
    assess=read(clause_dir/'assessment.json')
    assert clause['assessment']==hash_file(clause_dir/'assessment.json')
    assert clause['raw']==hash_file(ARCHIVES/'clause_split_reviewed_pages.zip')
    assert clause['strips']==hash_file(ARCHIVES/'clause_split_figure_strips.zip')
    import sys
    sys.path.insert(0,str(PAPER.parents[1]))
    from scripts.figure_visual_clause_split import excerpt
    with ZipFile(ARCHIVES/'clause_split_reviewed_pages.zip') as full, ZipFile(ARCHIVES/'clause_split_figure_strips.zip') as strips:
        for item in clause['shown']:
            raw=full.read(item['full'])
            assert sha256(raw).hexdigest()==item['raw']
            assert excerpt(raw,item['group'],item['begin'],item['end'])==strips.read(item['excerpt'])
    counts_clause=[[assess['panels']['unselected'][arm][field] for arm in ('copy','comma','literal','referent')] for field in ('grammatical_both','complete')]
    assert list(clause['series'].values())==counts_clause
    pointer_dir=EVIDENCE/'pictured_subject_pointer'
    pointer=read(pointer_dir/'figure.json')
    measurement=read(pointer_dir/'assessment.json')
    assert pointer['research']==hash_file(pointer_dir/'assessment.json')
    assert pointer['historical']==hash_file(pointer_dir/'historical.json')
    assert pointer['public']==hash_file(ARCHIVES/'pictured_subject_reviewed_pages.zip')
    assert pointer['strips']==hash_file(ARCHIVES/'pictured_subject_figure_strips.zip')
    from scripts.evaluate_visual_clause_split import groups_from_png
    with ZipFile(ARCHIVES/'pictured_subject_reviewed_pages.zip') as full, ZipFile(ARCHIVES/'pictured_subject_figure_strips.zip') as strips:
        for item in pointer['examples']:
            raw=full.read(item['full'])
            assert sha256(raw).hexdigest()==item['sha256']
            assert excerpt(raw,item['group'],item['begin'],item['end'])==strips.read(item['excerpt'])
        historical=read(pointer_dir/'historical.json')
        for name in ('source-oracle.png','reply-oracle.png'):
            rune,=groups_from_png(strips.read(name))[0]
            assert sha256(rune).hexdigest()==historical['oracle_word']==pointer['oracle']['word']
        r=next(r for r in historical['rows'] if r['case']==pointer['oracle']['case'])
        assert r['arms']['pointer']['png']==pointer['oracle']['out_hash'] and r['arms']['pointer']['exact']
    subject_counts=[[measurement['panels'][panel][arm]['complete'] for arm in ('literal','first','pointer')] for panel in ('unselected','triggered')]
    assert list(pointer['series'].values())==subject_counts
    plates.insert(8,(pointer['file'],pointer['items'],pointer['file']+'.pptx'))
    editable_comparisons[pointer['file']]=(subject_counts,12)
    boundary_dir=EVIDENCE/'visual_clause_boundary'
    boundary=read(boundary_dir/'figure.json')
    boundary_scores=read(boundary_dir/'assessment.json')
    assert boundary['study']==hash_file(boundary_dir/'assessment.json')
    assert boundary['archive']==hash_file(ARCHIVES/'visual_boundary_reviewed_pages.zip')
    assert boundary['strips']==hash_file(ARCHIVES/'visual_boundary_figure_ink.zip')
    with ZipFile(ARCHIVES/'visual_boundary_reviewed_pages.zip') as full, ZipFile(ARCHIVES/'visual_boundary_figure_ink.zip') as strips:
        for item in boundary['details']:
            raw=full.read(item['member'])
            assert sha256(raw).hexdigest()==item['png']
            assert excerpt(raw,item['group'],item['start'],item['end'])==strips.read(item['excerpt'])
    bc=[[boundary_scores['panels'][panel][arm]['complete'] for arm in ('literal','position','learned')] for panel in ('unselected','disagreement')]
    assert list(boundary['series'].values())==bc
    plates.insert(9,(boundary['file'],boundary['items'],boundary['file']+'.pptx'))
    editable_comparisons[boundary['file']]=(bc,9)
    origin_dir=EVIDENCE/'visual_boundary_origins'
    origins=read(origin_dir/'figure.json')
    oa=read(origin_dir/'assessment.json')
    assert origins['assessment']==hash_file(origin_dir/'assessment.json')
    assert origins['archive']==oa['archive']==hash_file(ARCHIVES/'visual_boundary_origins.zip')
    assert origins['strips']==hash_file(ARCHIVES/'visual_origin_figure_ink.zip')
    from scripts.figure_natural_reasons import tighten
    from scripts.evaluate_visual_clause_split import as_png
    with ZipFile(ARCHIVES/'visual_boundary_origins.zip') as raw, ZipFile(ARCHIVES/'visual_origin_figure_ink.zip') as display:
        for detail in origins['details']:
            spec=detail['original']
            full=raw.read(spec['member'])
            assert sha256(full).hexdigest()==spec['sha256']
            with Image.open(BytesIO(full)) as im:
                strip=as_png(im.crop(spec['box_xyxy']))
            assert strip==display.read(detail['native'])
            assert tighten(strip)==display.read(detail['display'])
    arm_order=('reader','literal','learned')
    counts_origin=[[oa['counts'][arm][key] for arm in arm_order] for key in ('grounded','complete')]
    assert list(origins['series'].values())==counts_origin
    for suffix in ('.pdf','.png','.pptx'):
        name=origins['file']+suffix
        assert hash_file(FIG/name)==origins['outputs'][name]
    plates.insert(10,(origins['file'],origins['items'],origins['file']+'.pptx'))
    from scripts.figure_grounded_ink_writer import strip as grounded_strip
    grounded_dir=EVIDENCE/'grounded_ink_eval'
    grounded=read(grounded_dir/'figure.json')
    grounded_scores=read(grounded_dir/'assessment.json')
    assert grounded['assessment']==hash_file(grounded_dir/'assessment.json')
    assert grounded['full_archive']==hash_file(ARCHIVES/'grounded_ink_pages.zip')
    assert grounded['excerpt_archive']==hash_file(ARCHIVES/'grounded_ink_original_strips.zip')
    with ZipFile(ARCHIVES/'grounded_ink_pages.zip') as raw, ZipFile(ARCHIVES/'grounded_ink_original_strips.zip') as excerpts:
        assert len(raw.namelist())==grounded['original_png_count']==97
        for clip in grounded['details']:
            full=raw.read(clip['original'])
            assert sha256(full).hexdigest()==clip['original_sha256']
            assert grounded_strip(full,clip['start'],clip['end'])==excerpts.read(clip['member'])
    for ext,sha in grounded['outputs'].items():
        assert hash_file(FIG/(grounded['file']+ext))==sha
    counts_grounded=[[grounded_scores['counts'][a]['natural'][k] for a in ('reader','ordinary','witnessed')] for k in ('grounded','complete')]
    assert list(grounded['series'].values())==counts_grounded
    from scripts.figure_attested_openings import verify_figure as verify_opening
    opening = read(EVIDENCE/'attested_openings/figure.json')
    assert verify_opening()['original_png_instances'] == len(opening['items'])
    confirmed = read(EVIDENCE/'standalone_etymology/result.json')
    assert confirmed['archive'] == hash_file(ARCHIVES/'standalone_etymology.zip')
    plates.insert(11,(opening['file'],opening['items'],opening['file']+'.pptx'))
    from scripts.figure_word_derivation import verify_figure as verify_word_derivation
    derived=read(EVIDENCE/'optical_word_derivation/figure.json')
    verified=verify_word_derivation()
    assert verified['original_png_instances']==len(derived['details'])==8
    items=[dict(original=d['original'],sha256=d['display_sha256']) for d in derived['details']]
    plates.insert(14,(derived['file'],items,derived['file']+'.pptx'))


    from scripts.figure_paired_word_binding import verify_figure as verify_binding
    binding = read(EVIDENCE/'paired_word_binding/figure.json')
    assert verify_binding()['instances'] == len(binding['items'])
    plates.insert(12,(binding['file'],binding['items'],binding['file']+'.pptx'))

    from scripts.figure_visual_span_grammar import verify_figure as verify_span_grammar
    span = read(EVIDENCE/'visual_span_grammar/figure.json')
    assert verify_span_grammar()['instances'] == len(span['items'])
    plates.insert(13,(span['file'],span['items'],span['file']+'.pptx'))

    from scripts.figure_reviewed_span_choice import verify_choice_companions, verify_figure as verify_reviewed_choice
    choice, choice_ink = verify_reviewed_choice()
    choice_companions = verify_choice_companions()
    plates.insert(14,(choice['file'],choice['details'],choice['file']+'.pptx'))

    from scripts.figure_finite_subject import verify_figure as verify_finite_subject
    finite, finite_ink = verify_finite_subject()
    plates.insert(15,(finite['file'],finite['details'],finite['file']+'.pptx'))
    reversal = read(EVIDENCE/'finite_subject_writer/probability_replay.json')
    assert reversal['receipt'] == finite['fit'] and reversal['clauses'] == 203
    assert reversal['ordered_changes_above_one_percent'] == 194 and reversal['pooled_reversal_max'] < 1e-12
    choice_pixels = {choice['file']: choice_ink, finite['file']: finite_ink}

    from scripts.figure_optical_event_arguments import verify_figure as verify_event_arguments
    arguments, argument_ink = verify_event_arguments()
    plates.insert(16, (arguments['file'], arguments['details'], arguments['file'] + '.pptx'))
    choice_pixels[arguments['file']] = argument_ink

    from scripts.figure_clause_splice_language import verify_figure as verify_splice
    splice, splice_ink = verify_splice()
    plates.insert(17, (splice['file'], splice['details'], splice['file'] + '.pptx'))
    choice_pixels[splice['file']] = splice_ink

    from scripts.figure_opening_choice import publish, scope_outcomes
    typeface, typeface_ink = publish("history")
    opening_choice, opening_ink = publish("choice")
    from scripts.figure_coordination_endpoint import publish as coordination_figure
    endpoint, endpoint_ink = coordination_figure()
    meaning_dir = EVIDENCE / "coordination_semantic"
    meaning = read(meaning_dir / "result.json")
    meaning_hash = hash_file(meaning_dir / "result.json")
    verification = read(meaning_dir / "verification.json")
    assert verification["verified"] and verification["result_sha256"] == meaning_hash
    assert meaning["original_exact_result_sha256"] == endpoint["result"]
    assert meaning["catalogue_sha256"] == hash_file(meaning_dir / "catalogue.jsonl")
    assert meaning["ballot_seal_sha256"] == hash_file(meaning_dir / "ballot_seal.json")
    from scripts.figure_discofuse_neural import publish as neural_figure
    neural, neural_ink = neural_figure()
    from scripts.figure_discourse_transfer import publish as dictionary_transfer_figure
    dictionary_transfer, transfer_ink = dictionary_transfer_figure()
    from scripts.figure_terminal_ink import fresh_review, publish as terminal_ink_figure
    terminal_mark, terminal_pixels = terminal_ink_figure()
    fresh_origins = fresh_review()
    fresh_scope = scope_outcomes()
    plates.insert(18, (opening_choice["file"], opening_choice["details"], opening_choice["file"] + ".pptx"))
    choice_pixels[opening_choice["file"]] = opening_ink
    plates.insert(19, (endpoint["file"], endpoint["details"], endpoint["file"] + ".pptx"))
    choice_pixels[endpoint["file"]] = endpoint_ink
    plates.insert(20, (neural["file"], neural["details"], neural["file"] + ".pptx"))
    choice_pixels[neural["file"]] = neural_ink
    plates.insert(21, (dictionary_transfer["file"], dictionary_transfer["details"], dictionary_transfer["file"] + ".pptx"))
    choice_pixels[dictionary_transfer["file"]] = transfer_ink
    plates.insert(22, (terminal_mark["file"], terminal_mark["details"], terminal_mark["file"] + ".pptx"))
    choice_pixels[terminal_mark["file"]] = terminal_pixels

    from scripts.figure_standalone_edits import publish as standalone_figure
    edits, edit_ink = standalone_figure()
    plates.insert(23, (edits["file"], edits["details"], edits["file"] + ".pptx"))
    choice_pixels[edits["file"]] = edit_ink

    from scripts.figure_context_span import publish as context_span_figure
    pointer_edit, span_ink = context_span_figure()
    plates.insert(24, (pointer_edit["file"], pointer_edit["details"], pointer_edit["file"] + ".pptx"))
    choice_pixels[pointer_edit["file"]] = span_ink

    from scripts.figure_edit_utility import publish as utility_figure
    edit_value, value_ink = utility_figure()
    plates.insert(25, (edit_value["file"], edit_value["details"], edit_value["file"] + ".pptx"))
    choice_pixels[edit_value["file"]] = value_ink

    from scripts.figure_sentence_translation import publish as sentence_figure
    sentence, sentence_pixels = sentence_figure()
    plates.insert(-1, (sentence["file"], sentence["details"], sentence["file"] + ".pptx"))
    choice_pixels[sentence["file"]] = sentence_pixels

    from scripts.figure_ordered_translation_blocks import publish as ordered_figure
    ordered, ordered_pixels = ordered_figure()
    plates.insert(-1, (ordered["file"], ordered["details"], ordered["file"] + ".pptx"))
    choice_pixels[ordered["file"]] = ordered_pixels

    from scripts.figure_word_image_translation import publish as word_image_figure
    word_image, word_image_pixels = word_image_figure()
    plates.insert(-1, (word_image["file"], word_image["details"], word_image["file"] + ".pptx"))
    choice_pixels[word_image["file"]] = word_image_pixels

    from scripts.figure_duan_commentary import publish as duan_figure
    duan, duan_ink = duan_figure()
    plates.insert(-1, (duan["file"], duan["details"], duan["file"] + ".pptx"))
    choice_pixels[duan["file"]] = duan_ink

    from scripts.figure_duan_glyph_writer import publish as duan_writer_figure
    duan_writer, writer_ink = duan_writer_figure()
    spatial_ink = verify_spatial_ink(duan_writer)
    kangxi_source = verify_kangxi_source()
    plates.insert(-1, (duan_writer["file"], duan_writer["details"], duan_writer["file"] + ".pptx"))
    choice_pixels[duan_writer["file"]] = writer_ink

    from scripts.figure_duan_visible_glyph import publish as visible_figure
    visible, visible_ink = visible_figure()
    plates.insert(-1, (visible["file"], visible["details"], visible["file"] + ".pptx"))
    choice_pixels[visible["file"]] = visible_ink

    from scripts.figure_duan_spelling_program import publish as duan_program_figure
    program, program_ink = duan_program_figure()
    plates.insert(-1, (program["file"], program["details"], program["file"] + ".pptx"))
    choice_pixels[program["file"]] = program_ink

    from scripts.figure_duan_passage import publish as passage_figure
    passage, passage_ink = passage_figure()
    plates.insert(-1, (passage["file"], passage["details"], passage["file"] + ".pptx"))
    choice_pixels[passage["file"]] = passage_ink

    from scripts.figure_visual_usage import publish as usage_figure
    usage_free, free_pixels = usage_figure("free")
    usage_choice, selected_pixels = usage_figure("choice")
    for figure, pixels in ((usage_free, free_pixels), (usage_choice, selected_pixels)):
        plates.insert(-1, (figure["file"], figure["details"], figure["file"] + ".pptx"))
        choice_pixels[figure["file"]] = pixels

    from scripts.figure_visual_usage_planner import publish as planner_figure
    usage_planner, planned_pixels = planner_figure()
    plates.insert(-1, (usage_planner["file"], usage_planner["details"], usage_planner["file"] + ".pptx"))
    choice_pixels[usage_planner["file"]] = planned_pixels

    from scripts.figure_visual_cue_writer import publish as cue_figure
    cue_writer, cue_pixels = cue_figure()
    plates.insert(-1, (cue_writer["file"], cue_writer["details"], cue_writer["file"] + ".pptx"))
    choice_pixels[cue_writer["file"]] = cue_pixels

    from scripts.figure_visual_dictionary_writer import publish as dictionary_breadth_figure
    breadth, breadth_pixels = dictionary_breadth_figure()
    plates.insert(-1, (breadth["file"], breadth["details"], breadth["file"] + ".pptx"))
    choice_pixels[breadth["file"]] = breadth_pixels

    from scripts.figure_obimd_restoration import publish as obimd_figure
    obimd, obimd_pixels = obimd_figure()
    plates.insert(4, (obimd["file"], obimd["details"], obimd["file"] + ".pptx"))
    choice_pixels[obimd["file"]] = obimd_pixels

    from scripts.figure_tla_translation import publish as tla_figure
    tla, tla_pixels = tla_figure()
    plates.insert(5, (tla["file"], tla["details"], tla["file"] + ".pptx"))
    choice_pixels[tla["file"]] = tla_pixels

    from scripts.figure_tla_word_reading import publish as tla_words_figure
    tla_words, word_pixels = tla_words_figure()
    plates.insert(6, (tla_words["file"], tla_words["details"], tla_words["file"] + ".pptx"))
    choice_pixels[tla_words["file"]] = word_pixels

    from scripts.figure_tla_glossary import publish as glossary_figure
    glossary, glossary_pixels = glossary_figure()
    plates.insert(7, (glossary["file"], glossary["details"], glossary["file"] + ".pptx"))
    choice_pixels[glossary["file"]] = glossary_pixels

    from scripts.figure_tla_phrases import publish as phrase_figure
    phrases, phrase_pixels = phrase_figure()
    plates.insert(8, (phrases["file"], phrases["details"], phrases["file"] + ".pptx"))
    choice_pixels[phrases["file"]] = phrase_pixels

    from scripts.figure_tla_open_spelling import publish as open_spelling_figure
    open_spelling, spelling_pixels = open_spelling_figure()
    plates.insert(7, (open_spelling["file"], open_spelling["details"], open_spelling["file"] + ".pptx"))
    choice_pixels[open_spelling["file"]] = spelling_pixels

    from scripts.figure_tla_dictionary import publish as dictionary_figure
    dictionary, dictionary_pixels = dictionary_figure()
    plates.insert(8, (dictionary["file"], dictionary["details"], dictionary["file"] + ".pptx"))
    choice_pixels[dictionary["file"]] = dictionary_pixels

    from scripts.figure_seal_gloss import publish as seal_gloss_figure
    seals, seal_pixels = seal_gloss_figure()
    plates.insert(4, (seals["file"], seals["details"], seals["file"] + ".pptx"))
    choice_pixels[seals["file"]] = seal_pixels

    from scripts.figure_oracle_account import publish as sign_figure
    from scripts.figure_hyz_topics import publish as topic_figure
    signs, sign_pixels = sign_figure()
    topics, topic_pixels = topic_figure()
    for page, record, pixels in ((6, signs, sign_pixels), (7, topics, topic_pixels)):
        plates.insert(page, (record["file"], record["details"], record["file"] + ".pptx"))
        choice_pixels[record["file"]] = pixels

    from scripts.verify_e79_article_figure import FIGURE as crossing_figure, SOURCE as crossing_receipt, verify as verify_crossings
    following = next(i for i, (name, _, _) in enumerate(plates) if name == "Book_order_learning") + 1
    plates.insert(following, (crossing_figure, [], crossing_figure + ".pptx"))

    from scripts.figure_headword_analysis import publish as headword_figure
    headword, headword_pixels = headword_figure()
    following = next(i for i, (name, _, _) in enumerate(plates) if name == "Writing_a_related_word_from_its_headword") + 1
    plates.insert(following, (headword["file"], headword["details"], headword["file"] + ".pptx"))
    choice_pixels[headword["file"]] = headword_pixels

    from scripts.figure_printed_head import publish as printed_head_figure
    printed, printed_pixels = printed_head_figure()
    plates.insert(following + 1, (printed["file"], printed["details"], printed["file"] + ".pptx"))
    choice_pixels[printed["file"]] = printed_pixels

    from scripts.figure_definition_count import publish as definition_count_figure
    definitions, definition_pixels = definition_count_figure()
    following = next(i for i, (name, _, _) in enumerate(plates) if name == word_image["file"]) + 1
    plates.insert(following, (definitions["file"], definitions["details"], definitions["file"] + ".pptx"))
    choice_pixels[definitions["file"]] = definition_pixels

    from scripts.figure_masked_count_definition import publish as masked_definition_figure
    masked_definition, masked_definition_pixels = masked_definition_figure()
    plates.insert(following + 1, (masked_definition["file"], masked_definition["details"], masked_definition["file"] + ".pptx"))
    choice_pixels[masked_definition["file"]] = masked_definition_pixels

    from scripts.figure_seal_radical import publish as seal_radical_figure
    radical, radical_pixels = seal_radical_figure()
    following = next(i for i, (name, _, _) in enumerate(plates) if name == seals["file"]) + 1
    plates.insert(following, (radical["file"], radical["details"], radical["file"] + ".pptx"))
    choice_pixels[radical["file"]] = radical_pixels

    from scripts.figure_shuowen_context import publish as shuowen_context_figure
    quotation, quotation_pixels = shuowen_context_figure()
    plates.insert(following + 1, (quotation["file"], quotation["details"], quotation["file"] + ".pptx"))
    choice_pixels[quotation["file"]] = quotation_pixels

    index=[]
    with fitz.open(pdf) as paper:
        from figure_stream_evidence import verify_front
        index.extend(verify_front(paper, PAPER))
        shift = len(index) + 1  # One page of discussion and methods without a figure.
        expected_pages = shift + 68
        assert len(paper) == expected_pages, len(paper)
        legacy = (p + shift for p in range(68) if p not in (45, 51))
        for page,(filename,items,deck) in zip(legacy,plates,strict=True):
            expected=Counter()
            for i, row in enumerate(items):
                if filename in choice_pixels:
                    blob = choice_pixels[filename][i]
                    assert sha256(blob).hexdigest() == row['display_sha256']
                    expected[bitmap(blob)] += 1
                    continue
                if 'original' in row:
                    blob=(EVIDENCE.parents[1]/row['original']).read_bytes()
                else:
                    with ZipFile(ARCHIVES/row['archive']) as original:
                        blob=original.read(row['member'])
                assert sha256(blob).hexdigest()==row['sha256']
                expected[bitmap(blob)]+=1
            with fitz.open(FIG/(filename+'.pdf')) as plate,ZipFile(FIG/deck) as slides:
                assert expected == shown(plate, plate[0])
                companion = Counter(bitmap(blob) for blob in typeface_ink) if filename == inclusive["file"] else Counter()
                assert expected + companion == shown(paper, paper[page])
                media={bitmap(slides.read(n)) for n in slides.namelist() if n.startswith('ppt/media/')}
                assert set(expected)<=media
                assert f'Fig. {len(index)+1}' in ' '.join(paper[page].get_text().split())
                if filename == crossing_figure:
                    verify_crossings(FIG/deck, plate[0], paper[page])
                if filename in editable_comparisons:
                    numeric,scale=editable_comparisons[filename]
                    rects=[d['rect'].width for d in plate[0].get_drawings() if d['type']=='f']
                    assert all(abs(w-scale*n)<.002 for w,n in zip(rects,sum(numeric,[]),strict=True))
                    chart=etree.fromstring(slides.read('ppt/charts/chart1.xml'))
                    vals=[[int(v.text) for v in r.xpath('.//*[local-name()="val"]//*[local-name()="pt"]/*[local-name()="v"]')] for r in chart.xpath('//*[local-name()="ser"]')]
                    assert vals==numeric
                    book=load_workbook(BytesIO(slides.read(next(n for n in slides.namelist() if n.endswith('.xlsx')))),read_only=True)
                    rows=list(book.active.values)[1:];book.close()
                    assert all(r[j+1]==numeric[j][i] for i,r in enumerate(rows) for j in range(2))
                if filename in (origins['file'], grounded['file']):
                    spec,fig_counts=(origins,counts_origin) if filename==origins['file'] else (grounded,counts_grounded)
                    chart_xml, = [n for n in slides.namelist() if '/charts/' in n and n.endswith('/chart1.xml')]
                    chart=etree.fromstring(slides.read(chart_xml))
                    vals=[[int(v.text) for v in r.xpath('.//*[local-name()="val"]//*[local-name()="pt"]/*[local-name()="v"]')] for r in chart.xpath('//*[local-name()="ser"]')]
                    assert vals==fig_counts
                    workbook=load_workbook(BytesIO(slides.read(next(n for n in slides.namelist() if n.endswith('.xlsx')))),read_only=True)
                    rows=list(workbook.active.values);workbook.close()
                    assert rows[0][1::2]==tuple(spec['series'])
                    assert rows[1:]==[(k,a,k,b) for k,a,b in zip(spec['categories'],*fig_counts,strict=True)]
                if filename==transfer['file']:
                    rects=[d['rect'].width for d in plate[0].get_drawings() if d['type']=='f']
                    assert len(rects)==6 and all(abs(w-300*n/1776)<.002 for w,n in zip(rects,sum(counts,[]),strict=True))
                    chart=etree.fromstring(slides.read('ppt/charts/chart1.xml'))
                    vals=[[int(v.text) for v in r.xpath('.//*[local-name()="val"]//*[local-name()="pt"]/*[local-name()="v"]')] for r in chart.xpath('//*[local-name()="ser"]')]
                    assert vals==counts
                    book=load_workbook(BytesIO(slides.read(next(n for n in slides.namelist() if n.endswith('.xlsx')))),read_only=True)
                    rows=list(book.active.values)[1:];book.close()
                    assert all(r[j+1]==counts[j][i] for i,r in enumerate(rows) for j in range(3))
                if filename=='Book_order_learning':
                    source=read(folder/'prose.json')['scores']
                    series=[[source[arm+'_'+stage]['bits'] for arm in ('baseline','scrambled','intact')] for stage in ('prior','adapted')]
                    assert series==list(charts[0]['series'].values())
                    bars=[d['rect'].width for d in plate[0].get_drawings() if d['type']=='f']
                    assert len(bars)==6 and all(abs(width-67*value)<.002 for width,value in zip(bars,sum(series,[]),strict=True))
                    chart=etree.fromstring(slides.read('ppt/charts/chart1.xml'))
                    values=[[float(n.text) for n in s.xpath('.//*[local-name()="val"]//*[local-name()="pt"]/*[local-name()="v"]')] for s in chart.xpath('//*[local-name()="ser"]')]
                    assert values==series
                    workbook=load_workbook(BytesIO(slides.read(next(n for n in slides.namelist() if n.endswith('.xlsx')))),read_only=True)
                    rows=list(workbook.active.values)[1:];workbook.close()
                    assert all(abs(r[j+1]-series[j][i])<1e-12 for i,r in enumerate(rows) for j in range(2))
                if filename==consecutive['panels'][0]['file']:
                    series = []
                    for arm in ('endpoint','dense','counts'):
                        values = []
                        for j in (1,2,3):
                            key = f'prefix{j}'
                            r = results['combined'][key]
                            num = rich[key]['count_correct'] if arm=='counts' else r['hits'][arm]
                            values.append(1000*num/r['n'])
                        series.append(values)
                    assert list(consecutive['panels'][0]['series'].values()) == series
                    circles = [d['rect'] for d in plate[0].get_drawings() if d['type']=='f']
                    expected_centres = [(x,103-28*np.log10(v)) for r in series for x,v in zip((105,258,411),r,strict=True)]
                    for rect,(x,y) in zip(circles,expected_centres,strict=True):
                        assert abs(rect.width-4.2)<.002 and abs((rect.x0+rect.x1)/2-x)<.002 and abs((rect.y0+rect.y1)/2-y)<.002
                    chart=etree.fromstring(slides.read('ppt/charts/chart1.xml'))
                    vals=[[float(v.text) for v in r.xpath('.//*[local-name()="val"]//*[local-name()="pt"]/*[local-name()="v"]')] for r in chart.xpath('//*[local-name()="ser"]')]
                    assert all(abs(x-y)<1e-12 for r,t in zip(vals,series,strict=True) for x,y in zip(r,t,strict=True))
                    book=load_workbook(BytesIO(slides.read(next(n for n in slides.namelist() if n.endswith('.xlsx')))),read_only=True)
                    data=list(book.active.values)[1:];book.close()
                    assert all(abs(r[k+1]-series[k][j])<1e-12 for j,r in enumerate(data) for k in range(3))
            index.append(dict(page=page+1,file=filename+'.pdf',pdf=hash_file(FIG/(filename+'.pdf')),editable=deck,
                              pptx=hash_file(FIG/deck),original_png_instances=sum(expected.values())))
            if filename == inclusive["file"]:
                index[-1]["typeface_panel"] = dict(file=typeface["file"], hashes=typeface["outputs"],
                                                  original_png_instances=sum(companion.values()))
        assert '66,987' in paper[shift+51].get_text() and '256 pairs' in ' '.join(paper[shift+51].get_text().split())
    result=dict(paper=hash_file(pdf),pages=expected_pages, stream_pages=shift, shuowen_context=quotation["score"], seal_radical=radical["score"], masked_definitions=masked_definition["score"], masked_definition_trace=masked_definition["trace"], definition_count=definitions["score"], definition_count_freeze=definitions["freeze"], printed_head=printed["score"], printed_head_strips=printed["specimens"], headword_analysis=headword["score"], headword_strips=headword["replay"], e79_early_checkpoints=hash_file(crossing_receipt), oracle_account=signs["score"], hyz_topics=topics["score"], seal_gloss=seals["score"], tla_dictionary=dictionary["score"], tla_open_spelling=open_spelling["score"],
                tla_phrases=phrases["score"], tla_phrase_capacity=hash_file(EVIDENCE/"tla_phrase_held_capacity/result.json"),
                tla_phrase_costs=hash_file(EVIDENCE/"tla_phrase_accounting/result.json"),
                tla_glossary=glossary["score"], tla_glossary_image_removal=glossary["supplement"],
                tla_word_reading=tla_words["score"],
                tla_word_information=hash_file(EVIDENCE/"tla_word_reading_information/result.json"),
                tla_translation=tla["score"], tla_exact=tla["exact"],
                tla_routing=hash_file(EVIDENCE/"tla_translation_routing/result.json"),
                tla_all_templates=hash_file(EVIDENCE/"tla_all_templates/result.json"),
                tla_inverse=hash_file(EVIDENCE/"tla_inverse_templates/verification.json"),
                obimd_restoration=obimd["results"], obimd_radical_comparison=hash_file(EVIDENCE/"obimd_radical_assessment/result.json"),
                word_image_translation=word_image["score"], word_image_translation_exact=word_image["exact"],
                word_image_capacity=hash_file(EVIDENCE/"word_image_surface_paths/result.json"),
                word_translation_qwen=hash_file(EVIDENCE/"word_translation_qwen/result.json"),
                ordered_translation=ordered["score"], ordered_translation_exact=ordered["exact"],
                ordered_translation_paths=hash_file(EVIDENCE/"ordered_translation_paths/result.json"),
                ordered_translation_opening=hash_file(EVIDENCE/"ordered_translation_opening/result.json"),
                qwen_fresh_translation=hash_file(EVIDENCE/"qwen_fresh_translation/result.json"),
                sentence_translation=sentence["score"],translation_slot_access=hash_file(EVIDENCE/"visual_translation_slot_access/result.json"),sentence_translation_ranks=sentence["ranks"],qwen_translation=hash_file(EVIDENCE/"qwen_pictured_translation/result.json"),translation_cross_font=hash_file(EVIDENCE/"visual_translation_cross_font/result.json"),dictionary_breadth=breadth["score"],dictionary_compound_recall=breadth["recall"],visual_cue_slot=cue_writer["slot"],visual_cue_shortlist=cue_writer["shortlist"],visual_cue_writer=cue_writer["score"],visual_cue_word_trace=cue_writer["trace"],usage_planner=usage_planner["score"],usage_planner_capacity=usage_planner["capacity"],visual_usage=usage_choice["score"],visual_usage_free_review=usage_free["review"],duan_visible_glyph=visible["score"],duan_passage_review=passage["score"],duan_spatial_ink=spatial_ink,duan_kangxi_source=kangxi_source,duan_program=program["score"],duan_program_reading=program["reading"],duan_writer=duan_writer["score"],duan_reading=duan_writer["reading"],duan_cross_font=duan["serif"]["score"],duan_commentary=duan["score"],edit_utility=edit_value["score"],context_span=pointer_edit["score"],standalone_editor=edits["comparison"],fresh_origins=fresh_origins,terminal_mark=terminal_mark["result"],dictionary_transfer=dictionary_transfer["scoring"],coordination_meaning=meaning_hash,neural_writer_selection=neural["selection"],coordination_endpoint=endpoint["result"],opening_choice_language=opening_choice["language"],history_prompt_face=typeface["result"],history_scope_transfer=fresh_scope,clause_splice_language=splice["language"],clause_splice_support=splice["support"],optical_event_arguments=arguments["result"],learned_subject_route=arguments["route"]["result"],event_specimens=arguments["specimens"],governing_subject_replay=arguments["replay"],finite_subject=finite["result"],finite_reversal=hash_file(EVIDENCE/"finite_subject_writer/probability_replay.json"),reviewed_span_choice=choice["result"],span_choice_companions=choice_companions,visual_span_grammar=span["result"],span_grammar_proof=hash_file(EVIDENCE/"visual_span_grammar/formal.json"),conditional_word_witness=hash_file(EVIDENCE/'conditional_word_witness/result.json'),paired_word_binding=hash_file(EVIDENCE/'paired_word_binding/result.json'),discofuse_reference_coverage=hash_file(EVIDENCE/'discofuse_optical_training/result.json'),attested_openings=opening['assessment'],standalone_confirmation=hash_file(EVIDENCE/'standalone_etymology/result.json'),word_derivation=hash_file(EVIDENCE/'optical_word_derivation/result.json'),grounded_ink_writing=grounded['assessment'],origin_transfer=origins['assessment'],whole_source_boundary=boundary['study'],subject_selection=pointer['research'],clause_splitting=clause['assessment'],contextual_edits=ctx['study'],paired_reasons=paired['result'],natural_reasons=natural['result'],inclusive_history=inclusive['archive'],shared_stage=shared['archive'],pictured_modifiers=modifier['archive'],page_inventory=inventory['archive'],sourced_history=history['archive'],scope_field=scope['archive'],optical_question=question['archive'],origin_prose=prose['archive'],lexical_clause=transfer['archive'],graph_selection=graph['archive'],graph_continuation=free['archive'],dictionary_stream=stream['archive'],figures=index,dictionary_parts=dictionary['archive'],optical_field=optical['source'],sampled_field=optical['samples'],causal_book_streams=results['archive'],causal_book_receipts={n:hash_file(new/(n+'.json')) for n in ('scores','replay','lambada','dense_counts','histories','copa','copa_audit','figures')},passage_words=scored['archive'],page_memory=outcome['archive'],scores={n:hash_file(folder/(n+'.json')) for n in
        ('data','prose','generation','meaning','source_interaction','counts','grammar','distant_context','context_clues','discourse','optical_replay','figures')})
    (ARCHIVES/'visual_output_figure_index.json').write_text(json.dumps(result,indent=2)+'\n')
    print(f'Verified {len(index)} figure panels against original output archives and checked the editable score charts.')


if __name__=='__main__':
    main()
