import fs from 'node:fs/promises';
import path from 'node:path';
import {pathToFileURL} from 'node:url';
import {Presentation, PresentationFile} from '@oai/artifact-tool';

const [dir, skill, python] = process.argv.slice(2);
const {applyPresentationChartFont, finalizePresentation} = await import(
  pathToFileURL(path.join(skill, 'container_tools/artifact_tool_utils.mjs')).href);
const {name, size, details, categories, series} = JSON.parse(await fs.readFile(path.join(dir, 'layout.json')));
const [width, height] = size;
const deck = Presentation.create({slideSize:{width, height}});
const page = deck.slides.add();
page.background.fill = '#FFFFFF';
function text(value,x,y,w,h,size,bold=false,color='#19343B') {
  const t = page.shapes.add({geometry:'textbox',position:{left:x,top:y,width:w,height:h},
    fill:'none',line:{fill:'none',width:0}});
  t.text=value;
  t.text.style={typeface:'Liberation Sans',fontSize:size,bold,color,autoFit:'none',wrap:'none',
    insets:{left:0,right:0,top:0,bottom:0}};
}
text('Learning to choose words from pictured evidence',12,7,638,35,22,true);
text('a   The same dictionary entry with one qualifying word changed',12,49,633,24,16,true);
text('b   Opening of the freely emitted replies',12,146,630,24,16,true);
const ys=[80,108,179,206,233,260];
for (const [i,r] of details.entries()) {
  const y=ys[i];
  text(r.label,14,y+2,172,20,13,false,'#235F69');
  const scale=Math.min(455/r.width,22/r.height);
  page.images.add({blob:await fs.readFile(path.join(dir,i+'.png')),contentType:'image/png',
    alt:r.label,fit:'contain',position:{left:182,top:y+(22-r.height*scale)/2,width:r.width*scale,height:r.height*scale}});
}
text('c   Free answers on 16 new dictionary entries',12,308,630,24,16,true);
text('Complete answers require two grounded, grammatical sentences and a stop.',14,335,628,18,13);
const chart=page.charts.add('bar',{
  position:{left:24,top:358,width:603,height:166},categories,
  series:Object.entries(series).map(([name,values],i)=>({name,values,fill:['#176C71','#A35C39'][i]})),
  barOptions:{direction:'column',grouping:'clustered',gapWidth:85},
  hasLegend:true,legend:{position:'bottom',textStyle:{fontSize:12}},
  dataLabels:{showValue:true,position:'outEnd',textStyle:{fontSize:13,bold:true}},
  xAxis:{textStyle:{fontSize:13}},yAxis:{min:0,max:16,majorUnit:4,textStyle:{fontSize:11},
    majorGridlines:{fill:'#DCE4E4',width:0.6}}
});
applyPresentationChartFont(chart,{fontFamily:'Liberation Sans'});
text('Original dictionary text by Wiktionary contributors via Kaikki and Wiktextract (CC BY-SA 4.0).',
     14,536,632,18,10,false,'#40595E');
page.speakerNotes.textFrame.setText('First source and its prospective edit. Reply excerpts use the archived output pixels. The top two samples show the same clause in the original and explicitly hypothetical page. The labels distinguish model role and source version. Grades come from the masked review in references/evidence/grounded_ink_eval. Dictionary text is by English Wiktionary contributors via Kaikki and Wiktextract, CC BY-SA 4.0 (https://kaikki.org/dictionary/English/).');
await fs.mkdir(path.join(dir,'output'));
const candidate=path.join(dir,'draft.pptx'),final=path.join(dir,'output',name+'.pptx');
await (await PresentationFile.exportPptx(deck)).save(candidate);
await finalizePresentation({workspaceDir:dir,candidatePath:candidate,finalPath:final,
  pythonExecutable:python,explicitTotalSlideCount:1,requiredNativeChartOwnerSlides:[1],
  materializeLiteralChartWorkbooks:true,
  integrityValidatorPath:path.join(skill,'container_tools/inspect_presentation_package_integrity.py'),
  layoutValidatorPath:path.join(skill,'container_tools/inspect_presentation_layout_geometry.py'),
  layoutArgs:['--expected-slide-size-emu',width*9525+','+height*9525,'--validate-heading-fit'],
  receiptPath:path.join(dir,'validation.json')});
