import fs from "node:fs/promises";
import path from "node:path";
import {pathToFileURL} from "node:url";
import {Presentation, PresentationFile} from "@oai/artifact-tool";

const [dir, skill, python] = process.argv.slice(2);
const {applyPresentationChartFont, finalizePresentation} = await import(
  pathToFileURL(path.join(skill, "container_tools/artifact_tool_utils.mjs")).href);
const {size:[width,height], name, details, categories, series} =
  JSON.parse(await fs.readFile(path.join(dir, "layout.json")));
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

const data = JSON.parse(await fs.readFile(path.join(dir, "comparison.json")));
const {families, changed, ordinal, family, paired} = data;
label("Choosing between pictured sentence splits",12,5,632,33,24,true);
label("a   Replies credited by both readers · "+families+" held sources",12,45,635,24,17,true);
label("Both choices faced the same candidates. The learned choice changed "+changed+" replies.",14,68,627,20,13,false,gray);
const chart=slide.charts.add("bar", {
  position:{left:14,top:87,width:628,height:112},categories,
  series:Object.entries(series).map(([name,values],i)=>({name,values,fill:[teal,rust][i]})),
  barOptions:{direction:"column",grouping:"clustered",gapWidth:90},
  hasLegend:true,legend:{position:"bottom",textStyle:{fontSize:12}},
  dataLabels:{showValue:true,position:"outEnd",textStyle:{fontSize:12,bold:true}},
  xAxis:{textStyle:{fontSize:12}},yAxis:{min:0,max:32,majorUnit:8,textStyle:{fontSize:11},
    majorGridlines:{fill:"#DCE4E4",width:0.55}}
});
applyPresentationChartFont(chart,{fontFamily:face});
label("Complete replies",14,201,124,20,13,true);
label("Both choices "+paired.both+"      Learned only "+paired.gain+"      Rule support only "+paired.loss+"      Neither "+paired.neither,
  142,201,498,20,13,false,gray);
const example = changed ? "First changed reply" : "First common reply";
label("b   "+example+" in held order · source "+ordinal+" of "+families,12,226,635,24,17,true);
for (const [i,d] of details.entries()) {
  label(d.label,15,d.label_y,620,20,13,true,i === 0 ? teal : gray);
  const [left, top, w, h] = d.box_css;
  slide.images.add({blob:await fs.readFile(path.join(dir,i+".png")),contentType:"image/png",
    alt:d.label+", family "+family+", archived member "+d.member,
    fit:"contain",position:{left,top,width:w,height:h}});
}
label("Wikipedia contributors · DiscoFuse Wikipedia training release · CC BY-SA 3.0",14,537,632,18,11,false,gray);
slide.speakerNotes.textFrame.setText(
  "The comparison uses every eligible held source in the registered 32-source panel. "+
  "Both arm-masked model readers must accept both properties for a reply to count as complete. "+
  "Rule support ranks the frozen grammar’s candidates by their original priority. The learned chooser uses assessed revisions. "+
  "The source and answers are complete; white spacing is reduced. Family "+family+
  ". Archive: references/evidence/reviewed_span_choice/answers.zip. Counts: references/evidence/reviewed_span_choice/result.json. "+
  "Sources and licence: https://github.com/google-research-datasets/discofuse .");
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
