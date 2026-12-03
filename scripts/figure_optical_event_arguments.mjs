import fs from "node:fs/promises";
import path from "node:path";
import {pathToFileURL} from "node:url";
import {Presentation, PresentationFile} from "@oai/artifact-tool";

const [dir,skill,python] = process.argv.slice(2);
const {applyPresentationChartFont,finalizePresentation} = await import(
  pathToFileURL(path.join(skill,"container_tools/artifact_tool_utils.mjs")).href);
const {size:[width,height],name,series,categories,details} = JSON.parse(await fs.readFile(path.join(dir,"layout.json")));
const {labels} = JSON.parse(await fs.readFile(path.join(dir,"comparison.json")));
const pres = Presentation.create({slideSize:{width,height}});
const slide = pres.slides.add();
slide.background.fill = "#FFFFFF";
const face = "Liberation Sans", dark = "#19343B", teal = "#126565";
function label(text,left,top,w,h,size,bold=false,color=dark) {
  const shape = slide.shapes.add({geometry:"textbox",position:{left,top,width:w,height:h},
    fill:"none",line:{fill:"none",width:0}});
  shape.text = text;
  shape.text.style = {typeface:face,fontSize:size,bold,color,wrap:"none",autoFit:"none",
    insets:{top:0,bottom:0,left:0,right:0}};
}
label("Reading the participants of a marked predicate",12,5,636,34,24,true);
label("a   Both head positions correct",12,45,632,24,17,true);
label("Each reader chose a pictured word or a null for each role. Totals are marked predicates.",14,68,632,19,13);
const chart = slide.charts.add("bar",{position:{left:10,top:87,width:632,height:112},categories,
  series:Object.entries(series).map(([name,values],i)=>({name,values,fill:[teal,"#A67960"][i]})),
  barOptions:{direction:"column",grouping:"clustered",gapWidth:90},hasLegend:true,
  legend:{position:"bottom",textStyle:{fontSize:12}},dataLabels:{showValue:true,position:"outEnd",textStyle:{fontSize:12,bold:true}},
  xAxis:{textStyle:{fontSize:12}},yAxis:{min:0,max:2000,majorUnit:1000,textStyle:{fontSize:11},majorGridlines:{fill:"#DCE4E4",width:0.55}}});
applyPresentationChartFont(chart,{fontFamily:face});
function heading(text,top) {
  label(text,12,top,443,22,17,true);
  label("Actor",461,top+3,82,18,13,true,teal);
  label("Undergoer",553,top+3,95,18,13,true,teal);
}
heading("b   The band at the word “left”",196);
heading("c   First exact pair and miss on Parallel UD",352);
heading("d   Oracle-bone forms in the English sentences",439);
for(const {label:text,top} of labels) label(text,14,top,434,15,12,true,"#40595E");
for(const [i,d] of details.entries()){
  const [left,top,width,height] = d.box_css;
  slide.images.add({blob:await fs.readFile(path.join(dir,i+".png")),contentType:"image/png",
    alt:d.archive+" / "+d.member,fit:"contain",position:{left,top,width,height}});
  if(d.null) label("null",left+width+3,top+(height-15)/2,39,17,13,false,"#40595E");
}
label("DiscoFuse Wikipedia · Universal Dependencies 2.15 · EVOBC, Guan et al. (CC BY-NC-SA 4.0)",14,538,634,17,11,false,"#40595E");
slide.speakerNotes.textFrame.setText(
 "Aligned word bitmaps and the supplied predicate index are inputs. Exact agreement is on both annotated head indices, including null. "+
 "Panels b–d show the optical reader’s archived input and actual output crops. The blank returned image is labelled null. "+
 "Source lines in b retain their original order and line breaks. Panels c and d show contiguous excerpts. Only white spacing is compacted. "+
 "PUD cases are the first optical success and error. The specimen families are selected by exact crops under both assignments; the first assignment is shown. "+
 "Sources: references/evidence/optical_event_arguments/{preparation.json,ink.json,geometry.json,result.json,ink_examples.zip,geometry_examples.zip,specimens.json,specimens.zip}. "+
 "Family 33075 is from DiscoFuse, Wikipedia contributors, CC BY-SA 3.0. Specimen records and licence: references/evidence/visual_span_specimen/README.md.");
await fs.mkdir(path.join(dir,"output"));
const candidate=path.join(dir,"draft.pptx"), final=path.join(dir,"output",name+".pptx");
await (await PresentationFile.exportPptx(pres)).save(candidate);
await finalizePresentation({workspaceDir:dir,candidatePath:candidate,finalPath:final,pythonExecutable:python,
 explicitTotalSlideCount:1,requiredNativeChartOwnerSlides:[1],materializeLiteralChartWorkbooks:true,
 integrityValidatorPath:path.join(skill,"container_tools/inspect_presentation_package_integrity.py"),
 layoutValidatorPath:path.join(skill,"container_tools/inspect_presentation_layout_geometry.py"),
 layoutArgs:["--expected-slide-size-emu",width*9525+","+height*9525,"--validate-heading-fit"],receiptPath:path.join(dir,"validation.json")});
