from pathlib import Path
from xml.sax.saxutils import escape

from reportlab.lib import colors
from reportlab.lib.enums import TA_LEFT
from reportlab.lib.pagesizes import A5
from reportlab.lib.styles import ParagraphStyle
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import PageBreak, Paragraph, SimpleDocTemplate, Spacer
import os

root = Path(__file__).resolve().parents[1]
src = root / "assets" / "kolobok"
fonts = Path(os.environ["WINDIR"]) / "Fonts"
pdfmetrics.registerFont(TTFont("StoryBody", str(fonts / "segoeui.ttf")))
pdfmetrics.registerFont(TTFont("StoryTitle", str(fonts / "segoeuib.ttf")))
ink = colors.HexColor("#142840")
muted = colors.HexColor("#536174")

heading = ParagraphStyle(
    "Heading", fontName="StoryTitle", fontSize=24, leading=29, textColor=ink
)
tag = ParagraphStyle(
    "Tag", fontName="StoryTitle", fontSize=10.4, leading=15, textColor=muted
)
body = ParagraphStyle(
    "Story",
    fontName="StoryBody",
    fontSize=12.4,
    leading=18.3,
    textColor=ink,
    alignment=TA_LEFT,
)

text = (src / "Story.txt").read_text(encoding="utf-8").strip()
blocks = text.split("\n\n")
story = []
for number in range(0, len(blocks), 2):
    if story:
        story.append(PageBreak())
    title, paragraph = blocks[number].split("\n", 1)
    story.extend(
        [
            Paragraph("КОЛОБОК  /  УЧЕБНАЯ АДАПТАЦИЯ", tag),
            Spacer(1, 21),
            Paragraph(escape(title), heading),
            Spacer(1, 18),
            Paragraph(escape(paragraph), body),
            Spacer(1, 13),
            Paragraph(escape(blocks[number + 1]), body),
        ]
    )


def footer(canvas, doc):
    canvas.setStrokeColor(colors.HexColor("#d2dbe5"))
    canvas.line(37, 44, A5[0] - 37, 44)
    canvas.setFont("StoryBody", 9.5)
    canvas.setFillColor(muted)
    canvas.drawString(37, 28, "Оригинальная учебная версия для AdaptML")
    canvas.drawRightString(A5[0] - 37, 28, str(doc.page))


pdf = SimpleDocTemplate(
    str(src / "Kolobok.pdf"),
    pagesize=A5,
    leftMargin=37,
    rightMargin=37,
    topMargin=46,
    bottomMargin=60,
    title="Колобок. Учебная адаптация",
    author="AdaptML",
)
pdf.build(story, onFirstPage=footer, onLaterPages=footer)
