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

label("Writing two clauses with pictured spans",12,5,632,33,24,true);
label("a   Both versions of a held sentence family · 256 families",12,45,635,24,17,true);
label("Allowing new span lengths gained 26 exact families and lost four against fixed widths.",14,68,627,20,13,false,gray);
const chart=slide.charts.add("bar", {
  position:{left:14,top:87,width:628,height:112},categories,
  series:Object.entries(series).map(([name,values],i)=>({name,values,fill:[teal,rust][i]})),
  barOptions:{direction:"column",grouping:"clustered",gapWidth:90},
  hasLegend:true,legend:{position:"bottom",textStyle:{fontSize:12}},
  dataLabels:{showValue:true,position:"outEnd",textStyle:{fontSize:12,bold:true}},
  xAxis:{textStyle:{fontSize:12}},yAxis:{min:0,max:256,majorUnit:50,textStyle:{fontSize:11},
    majorGridlines:{fill:"#DCE4E4",width:0.55}}
});
applyPresentationChartFont(chart,{fontFamily:face});
label("b   First exact pair · the reference contains a grammatical error",12,201,635,24,17,true);
label("c   Typewriters · first missed pair",12,354,635,24,17,true);
label("d   Oracle-bone ink in the same two replies",12,451,633,23,17,true);
for (const d of details)
  label(d.label,14,d.center_y-7,124,20,12,true,d.label.includes("source")?teal:gray);
for(const [i,d] of details.entries()){
  const [left,top,w,h]=d.box_css;
  slide.images.add({blob:await fs.readFile(path.join(dir,i+".png")),contentType:"image/png",
    alt:d.member+" — "+d.readback,fit:"contain",position:{left,top,width:w,height:h}});
}
label("Wikipedia contributors, CC BY-SA 3.0 · EVOBC specimens, Guan and colleagues, CC BY-NC-SA 4.0",14,536,633,18,11,false,gray);
slide.speakerNotes.textFrame.setText(
  "Counts require success on both versions of the same family. Clause binding checks the selected words or qualifier. "+
  "Panel b shows both complete sources and both complete flexible replies. They exactly reproduce automatically constructed targets, "+
  "including He was became. Panel c shows the end of the original source, the complete second output clause and the "+
  "beginning of the second reference clause. White side bearings were reduced. All ink is from the archived images. "+
  "Panel d shows complete original-view output clauses after substituting the EVOBC oracle-bone images for two English words. "+
  "Source: references/evidence/visual_span_grammar/outputs.zip and result.json. "+
  "DiscoFuse: https://aclanthology.org/N19-1348/ . Synchronous phrase grammar: https://aclanthology.org/P05-1033/ .");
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
