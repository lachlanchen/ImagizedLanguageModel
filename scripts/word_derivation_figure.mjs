import fs from "node:fs/promises";
import path from "node:path";
import {pathToFileURL} from "node:url";
import {Presentation, PresentationFile} from "@oai/artifact-tool";

const [dir,skill,python] = process.argv.slice(2);
const {applyPresentationChartFont,finalizePresentation} = await import(
  pathToFileURL(path.join(skill,"container_tools/artifact_tool_utils.mjs")).href);
const {size:[width,height],name,details,categories,series} =
  JSON.parse(await fs.readFile(path.join(dir,"layout.json")));
const pres = Presentation.create({slideSize:{width,height}});
const page = pres.slides.add();
page.background.fill = "#FFFFFF";
const ink="#19343B", teal="#126565", rust="#A05B38", gray="#40595E";
function text(value,x,y,w,h,size,bold=false,color=ink) {
  const box=page.shapes.add({geometry:"textbox",position:{left:x,top:y,width:w,height:h},
    fill:"none",line:{fill:"none",width:0}});
  box.text=value;
  box.text.style={typeface:"Liberation Sans",fontSize:size,bold,color,autoFit:"none",wrap:"none",
    insets:{left:0,right:0,top:0,bottom:0}};
}
text("Writing a related word from its headword",12,6,634,32,23,true);
text("a   Exact answers on held word families",12,48,630,24,17,true);
text("In novel cases, every attested answer differs from the input and from every training answer.",
  14,77,630,19,13);
const chart=page.charts.add("bar",{
  position:{left:16,top:102,width:618,height:186},categories,
  series:Object.entries(series).map(([name,values],i)=>({name,values,fill:[teal,rust][i]})),
  barOptions:{direction:"column",grouping:"clustered",gapWidth:85},
  hasLegend:true,legend:{position:"bottom",textStyle:{fontSize:12}},
  dataLabels:{showValue:true,position:"outEnd",textStyle:{fontSize:12,bold:true}},
  xAxis:{textStyle:{fontSize:13}},yAxis:{min:0,textStyle:{fontSize:11},
    majorGridlines:{fill:"#DCE4E4",width:0.6}}
});
applyPresentationChartFont(chart,{fontFamily:"Liberation Sans"});
text("b   First novel success",137,309,250,24,17,true);
text("c   First error",397,309,240,24,17,true);
const labels=["Pictured request","Input headword","Model output","Attested answer"];
labels.forEach((s,i)=>text(s,14,348+i*43,120,22,14,false,teal));
for (const [i,item] of details.entries()) {
  const [left,top,w,h]=item.box_css;
  page.images.add({blob:await fs.readFile(path.join(dir,i+".png")),contentType:"image/png",
    alt:item.selection+" — "+item.role,fit:"contain",position:{left,top,width:w,height:h}});
}
for (const [i,k] of ["success","failure"].entries()) {
  if (!details.some(d=>d.selection===k)) {
    text("No qualifying public case",i===0?137:397,350,245,20,13,false,gray);
  }
}
text("Examples follow the public Wiktionary roster order. Lexical records by Wiktionary contributors",
  14,522,630,15,11,false,gray);
text("via Wiktextract and Kaikki (CC BY-SA 4.0). The model output row shows the learned edit program’s reply.",14,538,630,15,11,false,gray);
page.speakerNotes.textFrame.setText(
  "Exact agreement with any admissible attested target earns credit. The novel subset excludes cases with an "+
  "attested answer equal to the pictured headword or any fitting answer. Nearest head emits the whole stored "+
  "answer of the closest training head. The learned model applies an optical edit to visible headword ink. "+
  "Panels b and c show original PNGs from the first public novel success and the first public error in "+
  "registered order. Only public Wiktionary cases are illustrated. The counts pool the registered public "+
  "and private sources. The provenance receipt is references/evidence/optical_word_derivation/figure.json. "+
  "https://kaikki.org/dictionary/English/ and https://creativecommons.org/licenses/by-sa/4.0/");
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
