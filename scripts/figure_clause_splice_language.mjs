import fs from "node:fs/promises";
import path from "node:path";
import {pathToFileURL} from "node:url";
import {Presentation, PresentationFile} from "@oai/artifact-tool";
const [dir,skill,python]=process.argv.slice(2);
const {finalizePresentation}=await import(pathToFileURL(path.join(skill,"container_tools/artifact_tool_utils.mjs")).href);
const r=JSON.parse(await fs.readFile(path.join(dir,"data.json")));
const w=656,h=568,face="Liberation Sans",ink="#19343B",teal="#126565";
const pres=Presentation.create({slideSize:{width:w,height:h}}), slide=pres.slides.add();
slide.background.fill="#FFFFFF";
function text(s,x,y,width,height,size,bold=false,color=ink) {
 const b=slide.shapes.add({geometry:"textbox",position:{left:x,top:y,width,height},fill:"none",line:{fill:"none",width:0}});
 b.text=s;b.text.style={typeface:face,fontSize:size,bold,color,autoFit:"none",wrap:"none",insets:{top:0,bottom:0,left:0,right:0}};
}
text("a   Reproducing a reference and writing a complete answer",12,4,634,22,18,true);
text("Exact clauses  ·  256 sources",169,30,220,18,13,true,teal);
text("Both readers’ judgments  ·  32 sources",376,30,266,18,13,true,teal);
const ws=[152,70,70,70,87,87,84];
const table=slide.tables.add({rows:5,columns:7,left:14,top:48,width:620,height:99,columnWidths:ws,values:r.table});
table.styleOptions={headerRow:true,bandedRows:false};
table.borders.assign({style:"solid",fill:"#DBE4E4",width:.5});
for(let i=0;i<5;i++)for(let j=0;j<7;j++){
 const c=table.getCell(i,j);c.fill=i===0?"#E5EEEE":"#FFFFFF";
 c.text.style={typeface:face,fontSize:13,bold:i===0||j===0,color:ink};
}
text("b   Four openings for the band's second sentence",12,175,635,23,17,true);
for(const [i,row] of r.table.slice(1).entries())text(row[0],14+160*i,198,158,16,13,true);
text("c   First complete gain over opening disabled  ·  source 12",12,244,635,22,17,true);
text("d   First complete loss to the ordered writer  ·  source 19",12,357,635,22,17,true);
for(const [i,d] of r.details.entries()){
 const [left,top,width,height]=d.box_css;
 if(i>=4)text(d.label,14,top+(height-16)/2,102,17,12,true,teal);
 slide.images.add({blob:await fs.readFile(path.join(dir,i+".png")),contentType:"image/png",fit:"contain",
  alt:d.case+" / "+d.label+" / "+d.member,position:{left,top,width,height}});
}
text("Wikipedia contributors · WikiSplit (CC BY-SA 4.0) · DiscoFuse Wikipedia (CC BY-SA 3.0)",14,548,633,17,11,false,"#40595E");
slide.speakerNotes.textFrame.setText("Exact counts are read from archived target and output pixels for 256 held WikiSplit sources. Grammar, meaning and their conjunction require agreement by both masked readers on the first 32. The source and free replies are reproduced with only white space reduced. Panel b shows the openings through left; the shared suffix follows in all four answers. Panel c shows the complete source and both second sentences; first sentences have identical word ink. Panel d shows the full source and both complete replies. References: references/evidence/clause_splice/{fit.json,language.json,answers.zip}. WikiSplit: Wikipedia contributors via Botha et al., CC BY-SA 4.0. Band example: Wikipedia contributors via DiscoFuse, CC BY-SA 3.0.");
await fs.mkdir(path.join(dir,"output"));
const candidate=path.join(dir,"draft.pptx"),final=path.join(dir,"output",r.file+".pptx");
await (await PresentationFile.exportPptx(pres)).save(candidate);
await finalizePresentation({workspaceDir:dir,candidatePath:candidate,finalPath:final,pythonExecutable:python,explicitTotalSlideCount:1,
 requiredNativeTableOwnerSlides:[1],integrityValidatorPath:path.join(skill,"container_tools/inspect_presentation_package_integrity.py"),
 layoutValidatorPath:path.join(skill,"container_tools/inspect_presentation_layout_geometry.py"),layoutArgs:["--require-native-table-slide","1","--expected-slide-size-emu",w*9525+","+h*9525,"--validate-heading-fit"],receiptPath:path.join(dir,"validation.json")});
