"""Plot all four question-reading conditions and show the first pass and miss on the same page."""
from hashlib import sha256
from io import BytesIO
import json
from zipfile import ZipFile, ZIP_DEFLATED
from PIL import Image
from pptx.chart.data import CategoryChartData
from pptx.dml.color import RGBColor
from pptx.enum.chart import XL_CHART_TYPE, XL_LABEL_POSITION, XL_TICK_LABEL_POSITION
from pptx.util import Pt
from reportlab.lib.colors import HexColor
from reportlab.lib.utils import ImageReader
from scripts.figure_book_order_prior import PAPER, Plate
from scripts.train_optical_question import OUT, WORK
from scripts.etym.dictionary_parts import sha
from scripts.train_dictionary_parts import write_json


def main():
    result = json.loads((OUT / "result.json").read_text())
    p = Plate("Reading_the_question", 268)
    p.text(0, 0, "a   Faithful answers from the same writer", 12, True)
    p.text(0, 18, "1,152 requests per question language", 9)
    p.text(282, 18, "English", 9, True, "245C70")
    p.text(353, 18, "Traditional Chinese", 9, True, "9A5A3E")
    data = CategoryChartData()
    labels = ["Direct writer", "Regional averages", "Local convolutions", "Correct cue supplied"]
    arms = ["direct", "quarters", "ordered", "oracle"]
    data.categories = labels
    scores = {}
    for j,(lang,color) in enumerate((("en","245C70"),("zh","9A5A3E"))):
        nums = [sum(result["cases"][f"{a}/{lang}/{k}"]["hit"] for k in ("origin","term","language","gloss")) for a in arms]
        data.add_series(lang,nums)
        scores[lang]=nums
        for i,(label,n) in enumerate(zip(labels,nums)):
            y=39+21*i+7*j
            if not j:
                p.text(0,y,label,8.5)
            w=302*n/1152
            p.pdf.setFillColor(HexColor("#"+color))
            p.pdf.rect(114,p.height-y-4,w,4,stroke=0,fill=1)
            p.pdf.setFont("Helvetica",7.5)
            p.pdf.drawString(118+w,p.height-y-5,str(n))
    chart=p.slide.shapes.add_chart(XL_CHART_TYPE.BAR_CLUSTERED,Pt(105),Pt(34),Pt(349),Pt(84),data).chart
    chart.has_legend=False
    chart.category_axis.reverse_order=True
    chart.category_axis.tick_label_position=XL_TICK_LABEL_POSITION.NONE
    chart.value_axis.tick_label_position=XL_TICK_LABEL_POSITION.NONE
    chart.value_axis.minimum_scale=0
    chart.value_axis.maximum_scale=1260
    chart.value_axis.has_major_gridlines=False
    plot=chart.plots[0]
    plot.has_data_labels=True
    plot.data_labels.position=XL_LABEL_POSITION.OUTSIDE_END
    plot.data_labels.font.size=Pt(7)
    for s,c in zip(chart.series,("245C70","9A5A3E")):
        s.format.fill.solid()
        s.format.fill.fore_color.rgb=RGBColor.from_string(c)
    p.text(0,130,"b   Two requests for the origin of McKeever",12,True)
    p.text(0,149,"Source entry gives Irish and the earlier form Mac Íomhair.",9)
    archive=PAPER/"evidence/optical_question_outputs.zip"
    assert sha(WORK/"raw.zip")==result["raw_sha256"]
    with ZipFile(WORK/"raw.zip") as raw, ZipFile(archive,"w",ZIP_DEFLATED) as sub:
        for name,y,lines in [
            ("en-pass",169,["Write a short etymology that includes the older spelling, its language","and any definition printed here."]),
            ("en-miss",220,["Can you put together the history of this entry, naming its predecessor,","the language it belonged to, and its sense if known?"])
        ]:
            row=result["examples"][name]
            assert " ".join(lines)==row["query"]
            p.text(0,y,"Request",8,True)
            for i,line in enumerate(lines):
                p.text(69,y+10*i,line,8.5)
            p.text(0,y+24,"Raw answer",8,True)
            member=row["member"]
            blob=raw.read(member)
            sub.writestr(member,blob)
            with Image.open(BytesIO(blob)) as im:
                w,h=im.size
            scale=min(.63,360/w)
            p.pdf.drawImage(ImageReader(BytesIO(blob)),69,p.height-y-23-h*scale,w*scale,h*scale)
            p.slide.shapes.add_picture(BytesIO(blob),Pt(69),Pt(y+23),Pt(w*scale),Pt(h*scale))
            p.sources.append(dict(archive=archive.name,member=member,sha256=sha256(blob).hexdigest()))
    p.finish()
    write_json(OUT/"figure.json",dict(file=p.name,series=scores,items=p.sources,archive=sha(archive)))

if __name__=="__main__":
    main()
