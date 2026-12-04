import fs from "node:fs/promises";
import path from "node:path";
import {pathToFileURL} from "node:url";
import {Presentation, PresentationFile} from "@oai/artifact-tool";

const [dir, skill, python] = process.argv.slice(2);
const {finalizePresentation, applyPresentationChartFont} = await import(pathToFileURL(path.join(skill, "container_tools/artifact_tool_utils.mjs")).href);
const r = JSON.parse(await fs.readFile(path.join(dir, "data.json")));
const {width, height, labels, table} = r.layout;
const pres = Presentation.create({slideSize: {width, height}});
const slide = pres.slides.add();
slide.background.fill = "#FFFFFF";
const ink = "#19343B", teal = "#126565", face = "Liberation Sans";

if (r.trainingCurve) {
  const plot = slide.charts.add("line", {
    position: {left:4, top:24, width:648, height:118},
    categories:r.trainingCurve.intervals,
    series:[{name:"Definition loss", values:r.trainingCurve.means,
      line:{style:"solid", fill:teal, width:2.5}}],
    lineOptions:{smooth:false}, hasLegend:false,
    xAxis:{textStyle:{fontSize:12}},
    yAxis:{min:1.6, max:3.2, majorUnit:0.4, numberFormatCode:"0.0", textStyle:{fontSize:12},
      majorGridlines:{style:"solid",fill:"#D8E3E3",width:0.7}},
    dataLabels:{showValue:false}
  });
  applyPresentationChartFont(plot, {fontFamily:face});
}
for (const [value, x, y, w, h, size, style, font = face] of labels) {
  const box = slide.shapes.add({geometry:"textbox", position:{left:x, top:y, width:w, height:h},
    fill:"none", line:{fill:"none", width:0}});
  box.text = value;
  box.text.style = {typeface:font, fontSize:size, bold:style !== "note", color:style === "axis" ? teal : ink,
    autoFit:"none", wrap:"none", insets:{top:0, bottom:0, left:0, right:0}};
}
const native = slide.tables.add({rows:r.table.length, columns:table.columns.length, left:table.x, top:table.y,
  width:table.columns.reduce((sum,w) => sum+w, 0), height:table.height, columnWidths:table.columns, values:r.table});
native.styleOptions = {headerRow:true, bandedRows:false};
native.borders.assign({style:"solid", fill:"#DBE4E4", width:.5});
for (let i=0; i<r.table.length; i++) {
  for (const [j, value] of r.table[i].entries()) {
    const c=native.getCell(i,j);
    c.fill = i===0 ? "#E5EEEE" : "#FFFFFF";
    c.text.style = {typeface:face,fontSize:table.size,bold:i===0 || !/^\d+$/.test(value),color:ink};
  }
}
for (const [i, d] of r.details.entries()) {
  const [left, top, width, height] = d.box_css;
  slide.images.add({blob:await fs.readFile(path.join(dir,i+".png")),contentType:d.content_type ?? "image/png",fit:"contain",
    alt:d.case+" / "+d.label+" / "+d.member,position:{left,top,width,height}});
}
slide.speakerNotes.textFrame.setText(r.notes);
const draft=path.join(dir,"draft.pptx"), output=path.join(dir,"output");
await fs.mkdir(output);
await (await PresentationFile.exportPptx(pres)).save(draft);
await finalizePresentation({workspaceDir:dir,candidatePath:draft,finalPath:path.join(output,r.file+".pptx"),
  pythonExecutable:python,explicitTotalSlideCount:1,
  ...(r.trainingCurve ? {requiredNativeChartOwnerSlides:[1],materializeLiteralChartWorkbooks:true} : {}),
  requiredNativeTableOwnerSlides:[1],
  integrityValidatorPath:path.join(skill,"container_tools/inspect_presentation_package_integrity.py"),
  layoutValidatorPath:path.join(skill,"container_tools/inspect_presentation_layout_geometry.py"),
  layoutArgs:["--require-native-table-slide","1","--expected-slide-size-emu",width*9525+","+height*9525,"--validate-heading-fit"],
  receiptPath:path.join(dir,"validation.json")});
