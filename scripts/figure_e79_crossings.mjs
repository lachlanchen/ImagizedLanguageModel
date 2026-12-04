/** Build the editable curves from the registered early checkpoint measurements. */
import fs from "node:fs/promises";
import path from "node:path";
import {pathToFileURL} from "node:url";
import {Presentation, PresentationFile} from "@oai/artifact-tool";

const [source, workdir, skillDir, python] = process.argv.slice(2);
const {finalizePresentation} = await import(pathToFileURL(path.join(skillDir, "container_tools/artifact_tool_utils.mjs")));
const evidence = JSON.parse(await fs.readFile(source, "utf8"));
const width = 740, height = 404;
const deck = Presentation.create({slideSize: {width, height}});
const slide = deck.slides.add();
slide.background.fill = "#FFFFFF";
const dark = "#19343B", green = "#00766B", rust = "#A04424", grey = "#586575";
const face = "Liberation Sans";

function label(text, left, top, w, size, color = dark, bold = false) {
  const shape = slide.shapes.add({geometry:"textbox", position:{left, top, width:w, height:size*1.5},
    fill:"none", line:{fill:"none", width:0}});
  shape.text = text;
  shape.text.style = {typeface:face, fontSize:size, bold, color, wrap:"none", autoFit:"none",
    insets:{left:0, right:0, top:0, bottom:0}};
}

function horizontal(name, target, times, color) {
  return {name, xValues:times, values:times.map(()=>Number(target.toPrecision(15))), line:{fill:color,width:1.6},
    marker:{symbol:"none"}};
}

for (const [k, title, left] of [
  ["A", "a   First 50 million training tokens", 3],
  ["B", "b   All 339.4 million training tokens", 379],
]) {
  const setting = evidence[k];
  const points = setting.qualified_checkpoints;
  const times = points.map(point => point.trained_seconds);
  const count = setting.counting_learner;
  const series = [{name:"Transformer", xValues:times, values:points.map(point => Number(point.test_bpc.toPrecision(15))),
    line:{fill:green,width:2.2}, fill:green, marker:{symbol:"circle", size:4}},
    horizontal("Count learner",count.target_bpc,times,rust)];
  if (setting.frozen_memory) series.push(horizontal("31-view memory",setting.frozen_memory.target_bpc,times,grey));
  label(title,left,0,358,18,dark,true);
  label("Test loss (bits per character)",left,29,355,14);
  const axisText = {typeface:face,fontSize:14,fill:dark};
  slide.charts.add("scatter", {position:{left,top:48,width:352,height:190}, series,
    scatterOptions:{style:"lineWithMarkers"}, hasLegend:false, chartFill:"#FFFFFF",
    xAxis:{min:0,max:310,majorUnit:60,textStyle:axisText,majorGridlines:null,numberFormatCode:"0"},
    yAxis:{min:2,max:10,majorUnit:2,textStyle:axisText,majorGridlines:{fill:"#DEE5E4",width:0.6}}
  });
  label("GPU training time (seconds)",left+70,241,280,14);
  label("Transformer",left,271,90,14,green,true);
  label("Count learner",left+99,271,103,14,rust,true);
  if (setting.frozen_memory) label("31-view memory",left+211,271,140,14,grey,true);
  const [before, after] = count.checkpoints;
  label("Count loss "+count.target_bpc.toFixed(3)+" bits/character",left,301,355,15,rust,true);
  label(before.trained_seconds.toFixed(1)+"–"+after.trained_seconds.toFixed(1)+" s    "+
    count.network_to_learner_operations.map(v=>v.toFixed(1)).join("–")+"× operations",left,326,355,15);
  if (setting.frozen_memory) {
    const memory = setting.frozen_memory;
    label("31-view memory  "+memory.target_bpc.toFixed(3)+" bits/character",left,357,365,14,grey,true);
    label(memory.checkpoints.map(point=>point.trained_seconds.toFixed(1)).join("–")+" s    "+
      memory.network_to_learner_operations.map(v=>Math.round(v).toLocaleString("en-US")).join("–")+"× operations",left,381,360,14,grey);
  }
}
slide.speakerNotes.textFrame.setText("Each panel plots all 21 calibrated checkpoints, including initialization. The horizontal lines are frozen test loss. Times exclude evaluation. The 31-view memory is a separate comparison on the prefix. Original numerical records: https://github.com/lachlanchen/ImagizedLanguageModel/blob/main/references/evidence/e79_learner_over_like_text/qualified_early_crossings.json");
const candidate = path.join(workdir,"draft.pptx");
const finalPath = path.join(workdir,"output","Training_arithmetic_at_matched_prediction_loss.pptx");
await fs.mkdir(path.dirname(finalPath),{recursive:true});
await (await PresentationFile.exportPptx(deck)).save(candidate);
await finalizePresentation({workspaceDir:workdir,candidatePath:candidate,finalPath,pythonExecutable:python,
  explicitTotalSlideCount:1,requiredNativeChartOwnerSlides:[1],materializeLiteralChartWorkbooks:true,
  integrityValidatorPath:path.join(skillDir,"container_tools/inspect_presentation_package_integrity.py"),
  layoutValidatorPath:path.join(skillDir,"container_tools/inspect_presentation_layout_geometry.py"),
  layoutArgs:["--expected-slide-size-emu",width*9525+","+height*9525],
  receiptPath:path.join(workdir,"validation.json")});
