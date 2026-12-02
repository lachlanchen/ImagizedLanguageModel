"""Build the origin-transfer plate from the public PNG archive and sealed grades.

Run python -m scripts.figure_visual_boundary_origins. The PPTX contains the
editable chart and its workbook. LibreOffice exports that slide to PDF, and the
PNG is a 4x rasterization of the same PDF. Both native and display crops are
included in the excerpt archive; displayed letters come from the archived PNG.
"""
from hashlib import sha256
from io import BytesIO
import json
import os
from pathlib import Path
import shutil
import subprocess
from tempfile import TemporaryDirectory
from zipfile import ZipFile

import fitz
from openpyxl import load_workbook
from PIL import Image

from scripts.evaluate_visual_clause_split import as_png, file_hash, load, read_runs, tokens, write_json
from scripts.figure_natural_reasons import tighten
from scripts.fit_grounded_optical_rewrite import member

ROOT = Path(__file__).resolve().parents[1]
PAPER = ROOT / "publication/ilm-nature"
EV = ROOT / "references/evidence/visual_boundary_origins"
ORIGINAL = PAPER / "evidence/visual_boundary_origins.zip"
STRIPS = PAPER / "evidence/visual_origin_figure_ink.zip"
NAME = "Answering_from_a_dictionary_page"
ARMS = ("reader", "literal", "learned")
CATEGORIES = ["Passage reader", "Literal boundary", "Learned boundary"]
SERIES = {"Grounded explanation": "grounded", "Complete two-sentence answer": "complete"}
SIZE = (656, 560)  # CSS pixels at 96 dpi. Publication page is 492 by 420 pt.

# Coordinates are 32-pixel cells, indexed from zero in the original PNG.
# Each strip is one contiguous row segment. Any equivalent source is checked
# by direct pixel comparison, including the space around the intact word runs.
EXCERPTS = [
    ("origin/000", "Page and reader", "page", 2, 17, 66,
     "It may also come from the alleged Columbus quote,", ("reader", 1, 17, 66)),
    ("origin/000", "First group ends", "learned", 1, 17, 40,
     "It may also come from .", None),
    ("origin/000", "Second group starts", "learned", 3, 0, 27,
     "The alleged Columbus quote,", None),
    ("origin/001", "Dictionary page", "page", 1, 32, 54, "Spanish huevo (“egg”).", None),
    ("origin/001", "Passage reader", "reader", 0, 0, 73,
     "The island is named for the ease of gathering iguana and bird eggs there.", None),
    ("origin/001", "First group ends", "learned", 0, 20, 51, "who is currently a free agent .",
     ("literal", 0, 20, 51)),
    ("origin/001", "Second group starts", "learned", 2, 0, 27, "He most recently played for",
     ("literal", 2, 0, 27)),
]


def require(condition, message):
    if not condition:
        raise ValueError(message)


def hash_bytes(data):
    return sha256(data).hexdigest()


def original_crop(archive, hashes, case, arm, row, begin, end):
    name = f"{case}/{arm}.png"
    data = archive.read(name)
    require(hash_bytes(data) == hashes[name], f"Wrong original PNG at {name}")
    with Image.open(BytesIO(data)) as img:
        box = [begin * 32, row * 32, end * 32, (row + 1) * 32]
        require(img.mode == "L" and box[2] <= img.width and box[3] <= img.height,
                f"Crop outside source at {name}")
        original = img.crop(box)
        record = dict(member=name, sha256=hashes[name], original_size_px=list(img.size), box_xyxy=box)
    return original, record


def excerpts(stage, hashes):
    details = []
    with ZipFile(ORIGINAL) as archive, ZipFile(stage / STRIPS.name, "w") as strips:
        for index, (case, label, arm, row, begin, end, expected, alias) in enumerate(EXCERPTS):
            img, parent = original_crop(archive, hashes, case, arm, row, begin, end)
            require(read_runs(img) == [tokens(expected)], f"Readback mismatch: {case}, {label}")
            equivalents = []
            if alias:
                other, matching = original_crop(archive, hashes, case, *alias)
                require(img.size == other.size and img.tobytes() == other.tobytes(), "Unequal strips")
                equivalents.append(matching)
            raw = as_png(img)
            compact = tighten(raw)  # Retains each glyph's original pixels and intensity.
            native, display = (f"{case}/{index:02d}-{suffix}.png" for suffix in ("native", "display"))
            member(strips, native, raw)
            member(strips, display, compact)
            (stage / f"{index}.png").write_bytes(compact)
            with Image.open(BytesIO(compact)) as actual:
                dims = list(actual.size)
            details.append(dict(case=case, label=label, arm=arm, original=parent, equivalent=equivalents,
                                readback=expected, native=native, native_sha256=hash_bytes(raw),
                                native_size_px=list(img.size), display=display,
                                display_sha256=hash_bytes(compact), display_size_px=dims))
    return details


# Use one slide as the master for PDF, PNG and the editable PowerPoint.
SLIDE = r"""
import fs from 'node:fs/promises';
import path from 'node:path';
import {pathToFileURL} from 'node:url';
import {Presentation, PresentationFile} from '@oai/artifact-tool';

const [dir, skill, python] = process.argv.slice(2);
const {applyPresentationChartFont, finalizePresentation} = await import(
  pathToFileURL(path.join(skill, 'container_tools/artifact_tool_utils.mjs')).href);
const data = JSON.parse(await fs.readFile(path.join(dir, 'layout.json')));
const [width,height] = data.size;
const deck = Presentation.create({slideSize:{width,height}});
const slide = deck.slides.add();
slide.background.fill = '#FFFFFF';
const face = 'Liberation Sans', ink = '#19343B', teal = '#126565';
function text(value,x,y,w,h,size,bold=false,color=ink) {
  const box = slide.shapes.add({geometry:'textbox',position:{left:x,top:y,width:w,height:h},
    fill:'none',line:{fill:'none',width:0}});
  box.text = value;
  box.text.style = {typeface:face,fontSize:size,bold,color,autoFit:'none',wrap:'none',
    insets:{left:0,right:0,top:0,bottom:0}};
}
text('Answering from a dictionary page',12,5,635,30,23,true);
text('a   Honduras',12,45,132,21,17,true);
text('The learned writer breaks the phrase after “from”.',150,47,498,20,14);
text('b   Huevos',12,159,130,21,17,true);
text('Both boundary writers introduce a free agent.',150,161,499,20,14);
const ys = [70,95,120,185,210,235,260];
for (const [i,item] of data.details.entries()) {
  const y = ys[i];
  text(item.label,14,y+3,144,18,13,false,teal);
  const [w,h] = item.display_size_px;
  const scale = Math.min(486/w, 24/h);
  slide.images.add({blob:await fs.readFile(path.join(dir,i+'.png')),contentType:'image/png',
    alt:item.label+' excerpt: '+item.readback,fit:'contain',
    position:{left:157,top:y+(24-h*scale)/2,width:w*scale,height:h*scale}});
}
text('c   Masked model assessment of the first 24 entries',12,304,632,22,17,true);
text('A complete answer gives the source’s explanation in two grammatical sentences.',
  14,330,630,20,13);
const chart = slide.charts.add('bar',{
  position:{left:36,top:355,width:580,height:165},
  categories:data.categories, series:Object.entries(data.series).map(([name,values],i)=>
    ({name,values,fill:['#146D70','#B6653B'][i]})),
  barOptions:{direction:'column',grouping:'clustered',gapWidth:80},
  hasLegend:true,legend:{position:'bottom',textStyle:{fontSize:12}},
  dataLabels:{showValue:true,position:'outEnd',textStyle:{fontSize:13,bold:true}},
  xAxis:{textStyle:{fontSize:13}},yAxis:{min:0,max:24,majorUnit:8,textStyle:{fontSize:11},
    majorGridlines:{fill:'#DCE4E4',width:0.6}}
});
applyPresentationChartFont(chart,{fontFamily:face});
text('Dictionary text by Wiktionary contributors via Wiktextract and Kaikki (CC BY-SA 4.0).',
  14,538,632,16,10,false,'#40595E');
slide.speakerNotes.textFrame.setText(
  'The dictionary pages come from the English Wiktionary extract distributed by Kaikki via Wiktextract '+
  '(https://kaikki.org/dictionary/English/, https://creativecommons.org/licenses/by-sa/4.0/). '+
  'Each displayed strip preserves original ink with white side bearings reduced. Case origin/000 is the '+
  'first grounded learned reply with a failed two-sentence form. Case origin/001 is the first grounded '+
  'reader reply for which the learned edit loses grounding. The literal and learned Huevos PNGs are '+
  'identical. Counts are model-based masked judgments from the first 24 of 48 fresh entries. '+
  '24 cases per arm. Sources: references/evidence/visual_boundary_origins/assessment.json and '+
  'publication/ilm-nature/evidence/visual_boundary_origins.zip.');
await fs.mkdir(path.join(dir,'output'));
const candidate = path.join(dir,'draft.pptx'), final = path.join(dir,'output',data.name+'.pptx');
await (await PresentationFile.exportPptx(deck)).save(candidate);
await finalizePresentation({workspaceDir:dir,candidatePath:candidate,finalPath:final,
  pythonExecutable:python,explicitTotalSlideCount:1,requiredNativeChartOwnerSlides:[1],
  materializeLiteralChartWorkbooks:true,
  integrityValidatorPath:path.join(skill,'container_tools/inspect_presentation_package_integrity.py'),
  layoutValidatorPath:path.join(skill,'container_tools/inspect_presentation_layout_geometry.py'),
  layoutArgs:['--expected-slide-size-emu',width*9525+','+height*9525,'--validate-heading-fit'],
  receiptPath:path.join(dir,'validation.json')});
"""


def render(stage, details, series, *, name=NAME, slide=SLIDE, categories=CATEGORIES,
           title="Answering from a dictionary page", subject="Zero-shot transfer to English etymologies"):
    """Export a single 656×560 native editable chart plate with original ink excerpts."""
    deps = Path(os.getenv("ILM_PRESENTATION_DEPENDENCIES", Path.home() /
                          ".cache/codex-runtimes/codex-primary-runtime/dependencies"))
    if selected := os.getenv("ILM_PRESENTATION_SKILL"):
        skill = Path(selected)
    else:
        skills = Path.home() / ".codex/plugins/cache/openai-primary-runtime/presentations"
        skill = max(skills.glob("*/skills/presentations"), key=lambda p: p.stat().st_mtime)
    (stage / "node_modules").symlink_to(deps / "node/node_modules", target_is_directory=True)
    (stage / "slide.mjs").write_text(slide)
    write_json(stage / "layout.json", dict(size=SIZE, name=name, details=details,
                                           categories=categories, series=series))
    subprocess.run([deps / "node/bin/node", stage / "slide.mjs", stage, skill, deps / "python/bin/python"],
                   cwd=stage, check=True, env={**os.environ, "RUNTIME_NODE_MODULES": str(deps / "node/node_modules")})
    deck = stage / (name + ".pptx")
    (stage / "output" / deck.name).replace(deck)
    with ZipFile(deck) as z:
        books = [k for k in z.namelist() if k.startswith("ppt/embeddings/") and k.endswith(".xlsx")]
        require(len(books) == 1, "Expected a single chart workbook")
        sheet = load_workbook(BytesIO(z.read(books[0])), data_only=True, read_only=True).active
        values = list(sheet.values)
        for index, (label, counts) in enumerate(series.items()):
            offset = 2 * index
            require(values[0][offset + 1] == label and
                    [r[offset:offset + 2] for r in values[1:]] == list(zip(categories, counts, strict=True)),
                    f"Chart workbook data mismatch: {values}")
        media = {hash_bytes(z.read(k)) for k in z.namelist() if k.startswith("ppt/media/")}
        require(all(d["display_sha256"] in media for d in details), "Changed embedded excerpt PNG")
    # Keep the native chart vectors and original evidence bitmaps in this figure-only PDF.
    pdf_options = {k: {"type": "boolean", "value": v} for k, v in
                   (("UseTaggedPDF", "false"), ("UseLosslessCompression", "true"),
                    ("ReduceImageResolution", "false"))}
    pdf_filter = "pdf:impress_pdf_Export:" + json.dumps(pdf_options)
    subprocess.run(["soffice", "-env:UserInstallation=" + (stage / "lo").as_uri(), "--headless",
                    "--convert-to", pdf_filter, "--outdir", stage, deck], cwd=stage, check=True, timeout=90)
    pdf = stage / (name + ".pdf")
    with fitz.open(pdf) as doc:
        target = fitz.Rect(0, 0, 492, 420)
        require(len(doc) == 1 and all(abs(x-y) < 0.1 for x,y in zip(doc[0].rect, target)),
                f"Unexpected PDF page box {doc[0].rect}")
        # Impress rounds page dimensions to hundredths of a millimetre.
        doc[0].set_mediabox(target)
        doc.set_metadata({**{k: v for k, v in doc.metadata.items() if k not in ("format", "encryption")}, "title": title,
                          "author": "", "subject": subject})
        doc.saveIncr()
        bitmap = doc[0].get_pixmap(matrix=fitz.Matrix(4, 4))
        bitmap.set_dpi(288, 288)
        bitmap.save(stage / (name + ".png"))
        return dict(png_px=[bitmap.width, bitmap.height], pdf_pt=[492, 420],
                    pptx_emu=[s * 9525 for s in SIZE], slides=1, png_dpi=288)


def main():
    assessment = load(EV / "assessment.json")
    sources = load(EV / "sources.json")
    emissions = load(EV / "emissions.json")
    for key, filename in (("sources", "sources.json"), ("emissions", "emissions.json"),
                          ("review", "masked_reviews.json")):
        require(file_hash(EV / filename) == assessment[key], f"Changed {filename}")
    require(file_hash(ORIGINAL) == assessment["archive"], "Public archive hash mismatch")
    first = [r["case"] for r in sources["source_roster"][:assessment["panel"]]]
    scores = assessment["cases"]
    require(len(first) == 24 and set(first) == set(scores), "Wrong masked panel")
    good = next(k for k in first if scores[k]["learned"]["grounded"] and not scores[k]["learned"]["grammatical_both"])
    loss = next(k for k in first if scores[k]["reader"]["grounded"] and not scores[k]["learned"]["grounded"])
    names = {r["case"]:r["head"] for r in sources["source_roster"]}
    require([(good,names[good]), (loss,names[loss])] == [("origin/000","Honduras"), ("origin/001","Huevos")],
            "Example order no longer matches assessment")
    series = {label:[assessment["counts"][arm][axis] for arm in ARMS] for label, axis in SERIES.items()}
    for label, axis in SERIES.items():
        require(series[label] == [sum(scores[k][a][axis] for k in first) for a in ARMS], "Bad grade total")
    hashes = dict(emissions["png_sha256"])
    hashes.update({r["member"]:r["page_sha256"] for r in sources["source_roster"]})
    require(hashes[loss+"/literal.png"] == hashes[loss+"/learned.png"], "Huevos outputs differ")
    with TemporaryDirectory(prefix="origin-plate-") as tmp:
        stage = Path(tmp)
        details = excerpts(stage, hashes)
        dims = render(stage, details, series)
        outputs = {NAME+ext:file_hash(stage / (NAME+ext)) for ext in (".pdf",".png",".pptx")}
        record = dict(
            schema_version=1, file=NAME, dimensions=dims, panel=24, arms=ARMS, categories=CATEGORIES,
            series=series, picks=[good,loss], details=details, items=[
                dict(archive=STRIPS.name, member=d["display"], sha256=d["display_sha256"]) for d in details],
            selection=["First grounded learned reply with failed two-sentence form",
                       "First grounded reader reply losing grounding after the learned edit"],
            selection_order="First 24 in frozen source roster order", assessment=file_hash(EV/"assessment.json"),
            archive=assessment["archive"], original_archive=str(ORIGINAL.relative_to(ROOT)),
            strips=file_hash(stage / STRIPS.name), excerpt_archive=str(STRIPS.relative_to(ROOT)),
            attribution=assessment["release"], outputs=outputs, builder_sha256=file_hash(Path(__file__)),
            crop_coordinates="Pixels from top left of original PNG, x0 y0 x1 y1, exclusive upper bounds",
            display_transform="32-pixel cells in reading order; trim white side bearings, place 2 white columns "
                              "between characters and 7 between words. Preserve all ink intensities.")
        write_json(stage / "figure.json", record)
        for name in outputs:
            shutil.copyfile(stage / name, PAPER / "figures" / name)
        shutil.copyfile(stage / STRIPS.name, STRIPS)
        shutil.copyfile(stage / "figure.json", EV / "figure.json")
        print(json.dumps(dict(dimensions=dims, series=series, excerpts=len(details))))


if __name__ == "__main__":
    main()
