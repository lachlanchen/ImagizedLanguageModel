import fs from "node:fs/promises";
import path from "node:path";
import {pathToFileURL} from "node:url";
import {Presentation, PresentationFile} from "@oai/artifact-tool";

const [dir, skill, python] = process.argv.slice(2);
const {applyPresentationChartFont, finalizePresentation} = await import(
  pathToFileURL(path.join(skill, "container_tools/artifact_tool_utils.mjs")).href);
const {size:[width,height], name, details, categories, series} =
  JSON.parse(await fs.readFile(path.join(dir, "layout.json")));
const data = JSON.parse(await fs.readFile(path.join(dir, "comparison.json")));
const pres = Presentation.create({slideSize:{width,height}});
const slide = pres.slides.add();
slide.background.fill = "#FFFFFF";
const ink = "#19343B", gray = "#40595E", face = "Liberation Sans";

function label(value, left, top, width, height, fontSize, bold=false, color=ink) {
  const box = slide.shapes.add({geometry:"textbox", position:{left,top,width,height},
    fill:"none", line:{fill:"none",width:0}});
  box.text = value;
  box.text.style = {typeface:face, fontSize, bold, color, wrap:"none", autoFit:"none",
    insets:{left:0,right:0,top:0,bottom:0}};
}

label("Subjects and finite predicates in pictured replies", 12,5,632,34,24,true);
label("a   Free choices on 32 further Wikipedia passages", 12,45,632,24,17,true);
label("Both readers judged each reply for standalone grammar and preservation of source meaning.",
  14,68,633,20,13,false,gray);
const colors = ["#79979A", "#AF7152", "#126565"];
const chart = slide.charts.add("bar", {
  position:{left:14,top:87,width:628,height:112}, categories,
  series:Object.entries(series).map(([name,values],i)=>({name,values,fill:colors[i]})),
  barOptions:{direction:"column",grouping:"clustered",gapWidth:85},
  hasLegend:true, legend:{position:"bottom",textStyle:{fontSize:12}},
  dataLabels:{showValue:true,position:"outEnd",textStyle:{fontSize:12,bold:true}},
  xAxis:{textStyle:{fontSize:12}}, yAxis:{min:0,max:32,majorUnit:8,textStyle:{fontSize:11},
    majorGridlines:{fill:"#DCE4E4",width:0.55}}
});
applyPresentationChartFont(chart, {fontFamily:face});

label("b   First complete gain over reviewed choice · source "+data.ordinal,12,196,632,22,17,true);
label("c   First complete loss · second sentences from source "+data.loss_ordinal,
  12,data.loss_heading_y,632,22,17,true);
for (const [i,d] of details.entries()) {
  label(d.label,14,d.label_y,628,16,13,true,i === 0 ? "#126565" : gray);
  const [left,top,width,height] = d.box_css;
  const family = i < data.full_images ? data.family : data.loss_family;
  slide.images.add({blob:await fs.readFile(path.join(dir,i+".png")),contentType:"image/png",
    alt:d.label+", family "+family+", member "+d.member,
    fit:"contain",position:{left,top,width,height}});
}
label("Wikipedia contributors · DiscoFuse Wikipedia training release · CC BY-SA 3.0",
  14,537,631,18,11,false,gray);
slide.speakerNotes.textFrame.setText(
  "All four choices rank the same candidate set on each held passage. The two readers must both credit a trait. "+
  "The final category in the legend requires both traits. The pictured example is family "+data.family+
  ", selected in reserved source order, comparing ordered reading with "+data.comparison+
  " under the "+data.criterion+" criterion. Family "+data.loss_family+
  " is the first complete loss against reviewed choice. Only the second sentences are shown in c. "+
  "White spacing is reduced without changing the ink. "+
  "Source files: references/evidence/finite_subject_writer/{result.json,emissions.json,answers.zip}. "+
  "Source and licence: https://github.com/google-research-datasets/discofuse .");
await fs.mkdir(path.join(dir, "output"));
const candidate = path.join(dir, "draft.pptx"), final = path.join(dir, "output", name+".pptx");
await (await PresentationFile.exportPptx(pres)).save(candidate);
await finalizePresentation({workspaceDir:dir,candidatePath:candidate,finalPath:final,
  pythonExecutable:python,explicitTotalSlideCount:1,requiredNativeChartOwnerSlides:[1],
  materializeLiteralChartWorkbooks:true,
  integrityValidatorPath:path.join(skill,"container_tools/inspect_presentation_package_integrity.py"),
  layoutValidatorPath:path.join(skill,"container_tools/inspect_presentation_layout_geometry.py"),
  layoutArgs:["--expected-slide-size-emu",width*9525+","+height*9525,"--validate-heading-fit"],
  receiptPath:path.join(dir,"validation.json")});
