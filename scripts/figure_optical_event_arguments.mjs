import fs from "node:fs/promises";
import path from "node:path";
import {pathToFileURL} from "node:url";
import {Presentation, PresentationFile} from "@oai/artifact-tool";

const [dir,skill,python] = process.argv.slice(2);
const {applyPresentationChartFont,finalizePresentation} = await import(
  pathToFileURL(path.join(skill,"container_tools/artifact_tool_utils.mjs")).href);
const {size:[width,height],name,series,categories,details} = JSON.parse(await fs.readFile(path.join(dir,"layout.json")));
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
label("Finding the subject shared by two verbs",12,5,636,34,24,true);
label("a   Both head positions correct on shared-subject predicates",12,45,632,24,17,true);
label("Fresh English test predicates. The position-only route matched direct reading on both corpora.",14,68,632,19,13);
const chart = slide.charts.add("bar",{position:{left:10,top:87,width:632,height:112},categories,
  series:Object.entries(series).map(([name,values],i)=>({name,values,fill:["#A67960",teal][i]})),
  barOptions:{direction:"column",grouping:"clustered",gapWidth:90},hasLegend:true,
  legend:{position:"bottom",textStyle:{fontSize:12}},dataLabels:{showValue:true,position:"outEnd",textStyle:{fontSize:12,bold:true}},
  xAxis:{textStyle:{fontSize:12}},yAxis:{min:0,max:80,majorUnit:20,textStyle:{fontSize:11},majorGridlines:{fill:"#DCE4E4",width:0.55}}});
applyPresentationChartFont(chart,{fontFamily:face});
function heading(text,top) {
  label(text,12,top,443,22,17,true);
  label("Actor",461,top+3,82,18,13,true,teal);
  label("Undergoer",553,top+3,95,18,13,true,teal);
}
heading("b   Full source and generated reply at “left”",196);
label("Original coordinated sentence",14,216,437,15,12,true);
label("Two sentences emitted by the writer",14,264,437,15,12,true);
label("c   Where the learned choice changed the answer",12,321,633,22,17,true);
label("GUM  ·  first gain, at “win”",14,344,632,15,12,true);
label("EWT  ·  first loss, at “ask”",14,435,632,15,12,true);
for (const top of [411,505]) {
  label("Direct actor",14,top+4,78,16,13,true);
  label("Routed actor",189,top+4,92,16,13,true,teal);
  label("Undergoer (both)",468,top+4,128,16,13,true);
}
for(const [i,d] of details.entries()){
  const [left,top,width,height] = d.box_css;
  slide.images.add({blob:await fs.readFile(path.join(dir,i+".png")),contentType:"image/png",
    alt:d.archive+" / "+d.member,fit:"contain",position:{left,top,width,height}});
  if(d.null) label("null",left+width+3,top+(height-15)/2,39,17,13,false,"#40595E");
}
label("Wikipedia contributors · DiscoFuse Wikipedia (CC BY-SA 3.0) · Universal Dependencies, EWT and GUM 2.15",14,538,634,17,11,false,"#40595E");
slide.speakerNotes.textFrame.setText(
 "The target predicate is marked. The learned selector either retains both direct predictions or takes one head from a donor word on the same page. The geometry control uses the same frozen ink reader for head predictions. "+
 "The chart counts exact pairs of positions including null, on predicates with inherited subjects in the EWT and GUM test releases. "+
 "Panel b uses the complete source and the writer's actual reply. The direct and routed crops are identical on these pages. Panel c shows the first gain within GUM and the first loss within EWT in release order. "+
 "All source words are shown with original line breaks and reduced white spacing. The separate returned PNGs have their native pixel values and cell spacing; the two identical undergoer outputs are shown once for each source. "+
 "Sources: references/evidence/subject_route/{result.json,ink.json,geometry.json,band_choices.json,ink_events.jsonl.gz,ink_examples.zip}. Examples: GUM/first_gain and EWT/first_loss. "+
 "Family 33075 is from DiscoFuse, Wikipedia contributors, CC BY-SA 3.0. English Web Treebank and GUM: Universal Dependencies v2.15.");
await fs.mkdir(path.join(dir,"output"));
const candidate=path.join(dir,"draft.pptx"), final=path.join(dir,"output",name+".pptx");
await (await PresentationFile.exportPptx(pres)).save(candidate);
await finalizePresentation({workspaceDir:dir,candidatePath:candidate,finalPath:final,pythonExecutable:python,
 explicitTotalSlideCount:1,requiredNativeChartOwnerSlides:[1],materializeLiteralChartWorkbooks:true,
 integrityValidatorPath:path.join(skill,"container_tools/inspect_presentation_package_integrity.py"),
 layoutValidatorPath:path.join(skill,"container_tools/inspect_presentation_layout_geometry.py"),
 layoutArgs:["--expected-slide-size-emu",width*9525+","+height*9525,"--validate-heading-fit"],receiptPath:path.join(dir,"validation.json")});
