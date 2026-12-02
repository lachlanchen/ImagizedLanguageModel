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

label("Can a writer follow a word exchange?",12,5,632,33,24,true);
label("a   Conditional preference and free writing on 26 familiar families",12,45,637,24,17,true);
const chart=slide.charts.add("bar", {
  position:{left:14,top:72,width:628,height:125},categories,
  series:Object.entries(series).map(([name,values],i)=>({name,values,fill:[teal,rust][i]})),
  barOptions:{direction:"column",grouping:"clustered",gapWidth:90},
  hasLegend:true,legend:{position:"bottom",textStyle:{fontSize:12}},
  dataLabels:{showValue:true,position:"outEnd",textStyle:{fontSize:12,bold:true}},
  xAxis:{textStyle:{fontSize:13}},yAxis:{min:0,max:26,majorUnit:5,textStyle:{fontSize:11},
    majorGridlines:{fill:"#DCE4E4",width:0.55}}
});
applyPresentationChartFont(chart,{fontFamily:face});
label("b   Duodenum · first eligible word exchange",12,204,634,25,17,true);
label("Original page",143,235,235,17,13,true,teal);
label("Exchanged page",399,235,242,17,13,true,teal);
for(const [text,y] of [["Source opening",261],["Source near length",290],["Ordinary reply",320],["Supervised reply",351]])
  label(text,14,y,129,17,12,true,gray);
label("c   Grishaverse · complete answer from the whole-page clause editor",12,378,634,24,16,true);
for(const [i,d] of details.entries()){
  const [left,top,w,h]=d.box_css;
  slide.images.add({blob:await fs.readFile(path.join(dir,i+".png")),contentType:"image/png",
    alt:d.member+" — "+d.readback,fit:"contain",position:{left,top,width:w,height:h}});
}
label("On Wikipedia training data, the reference words and markers were reachable in 94,972 of 100,000 pairs.",
  14,524,635,19,12,false,gray);
slide.speakerNotes.textFrame.setText(
  "Panel a counts families meeting a condition on BOTH the original and mechanically exchanged source. "+
  "A preference compares both complete supplied answers on the same page. Free binding requires two nonempty groups, "+
  "each witness present exclusively in its corresponding group, and termination on both pages. "+
  "Panel b uses the first eligible family. It shows two source fragments and the first five words of each freely emitted "+
  "answer from its own page. Each reply hit the 72-step limit. The attached comma travels with the word length. "+
  "Panel c shows the entire previously credited edited answer, from the independent 24-family whole-page confirmation. "+
  "All displayed glyphs come directly from the archived PNGs. White side bearings have been tightened. "+
  "The separate 100,000-pair DiscoFuse training audit supplied both references to the reachability check. "+
  "Wiktionary contributors via Wiktextract and Kaikki (CC BY-SA 4.0). DiscoFuse Wikipedia (CC BY-SA 3.0). "+
  "Sources: references/evidence/paired_word_binding/outputs.zip, references/evidence/paired_word_binding/result.json, "+
  "references/evidence/standalone_etymology/result.json, publication/ilm-nature/evidence/standalone_etymology.zip, "+
  "references/evidence/discofuse_optical_training/result.json.");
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
