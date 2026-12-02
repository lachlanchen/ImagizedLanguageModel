import fs from "node:fs/promises";
import path from "node:path";
import {pathToFileURL} from "node:url";
import {Presentation, PresentationFile} from "@oai/artifact-tool";

const [dir, skill, python] = process.argv.slice(2);
const {applyPresentationChartFont, finalizePresentation} = await import(
  pathToFileURL(path.join(skill, "container_tools/artifact_tool_utils.mjs")).href);
const {size:[width,height], name, details, categories, series} =
  JSON.parse(await fs.readFile(path.join(dir, "layout.json")));
const {examples, standalone, link} = JSON.parse(await fs.readFile(path.join(dir, "examples.json")));
const pres = Presentation.create({slideSize:{width,height}});
const slide = pres.slides.add();
slide.background.fill = "#FFFFFF";
const ink = "#19343B", teal = "#126565", rust = "#A05B38", gray = "#40595E";
const face = "Liberation Sans";

function label(value,left,top,width,height,fontSize,bold=false,color=ink) {
  const box = slide.shapes.add({geometry:"textbox",position:{left,top,width,height},
    fill:"none",line:{fill:"none",width:0}});
  box.text = value;
  box.text.style = {typeface:face,fontSize,bold,color,wrap:"none",autoFit:"none",
    insets:{left:0,right:0,top:0,bottom:0}};
  return box;
}
label("Writing an attested explanation",12,5,632,33,24,true);
label("a   Grounded origins and complete answers",12,44,632,26,17,true);
label("Earlier free-writing cohort · 16 entries",32,78,292,20,13,true,gray);
label("Clause-opening cohort · 16 fresh entries",337,78,309,20,13,true,gray);
const chart = slide.charts.add("bar", {
  position:{left:14,top:99,width:628,height:141}, categories,
  series:Object.entries(series).map(([name,values],i)=>({name,values,fill:[teal,rust][i]})),
  barOptions:{direction:"column",grouping:"clustered",gapWidth:80},
  hasLegend:true,legend:{position:"bottom",textStyle:{fontSize:12}},
  dataLabels:{showValue:true,position:"outEnd",textStyle:{fontSize:12,bold:true}},
  xAxis:{textStyle:{fontSize:12}},yAxis:{min:0,max:19,majorUnit:4,textStyle:{fontSize:10},
    majorGridlines:{fill:"#DCE4E4",width:0.55}}
});
applyPresentationChartFont(chart,{fontFamily:face});
label("On the earlier cohort, no arm produced two grammatical sentences.",15,241,630,18,12,false,gray);
label(`Exploratory · Self-contained answers on fresh entries — quotation ${standalone[0]}/16, pooled ${standalone[1]}/16, contextual ${standalone[2]}/16.`,
  15,260,637,18,12,false,gray);
for (const [i,ex] of examples.entries()) {
  const title = ["b","c"][i]+"   Contextual edit for "+ex.head+" · "+ex.selection.toLowerCase();
  label(title,12,ex.heading_y,635,24,17,true);
}
for (const [i,d] of details.entries()) {
  const [left,top,w,h] = d.box_css;
  slide.images.add({blob:await fs.readFile(path.join(dir,i+".png")),contentType:"image/png",
    alt:`Original contextual answer for ${d.case}, native pixels ${d.box_xyxy.join(", ")}`,
    fit:"contain",position:{left,top,width:w,height:h}});
}
if (examples.some(ex=>ex.head==="Celsius" && !ex.grounded)) {
  label("The page names astronomer Anders Celsius. The reply gives the origin of his surname.",15,514,632,17,12,false,gray);
}
label("Wiktionary contributors via Wiktextract and Kaikki · CC BY-SA 4.0",15,538,458,16,11,false,gray);
const linkText="Full original answer images";
const ref=label(linkText,488,538,158,17,11,true,teal);
ref.text.get(linkText).link={uri:link,isExternal:true};
slide.speakerNotes.textFrame.setText(
  "The bars count natural entries in two disjoint cohorts. Each contained 16 Wiktionary headwords. "+
  "Complete credit required a grounded explanation in exactly two informative grammatical sentences without an unsupported claim. "+
  "The exploratory measure accepted one or more self-contained grammatical sentences. "+
  "No new complete wording was observed. The context writer’s first revised answer, Manitoba, was grounded but had one sentence. "+
  "It was also the first failure of the complete-answer criterion. The Celsius output was the first to miss the central origin. "+
  "Both displays contain all original answer ink, sliced into shorter rows at word boundaries. "+
  "The primary votes were produced by implementation collaborators on disjoint arm-masked subsets. "+
  "Sources: references/evidence/grounded_ink_eval/assessment.json, references/evidence/attested_openings/result.json and "+
  "references/evidence/attested_openings/figure.json. Original images: "+link);
await fs.mkdir(path.join(dir,"output"));
const candidate=path.join(dir,"draft.pptx"), final=path.join(dir,"output",name+".pptx");
await (await PresentationFile.exportPptx(pres)).save(candidate);
await finalizePresentation({workspaceDir:dir,candidatePath:candidate,finalPath:final,
  pythonExecutable:python,explicitTotalSlideCount:1,requiredNativeChartOwnerSlides:[1],
  materializeLiteralChartWorkbooks:true,
  integrityValidatorPath:path.join(skill,"container_tools/inspect_presentation_package_integrity.py"),
  layoutValidatorPath:path.join(skill,"container_tools/inspect_presentation_layout_geometry.py"),
  layoutArgs:["--expected-slide-size-emu",width*9525+","+height*9525,"--validate-heading-fit"],
  receiptPath:path.join(dir,"validation.json")});
