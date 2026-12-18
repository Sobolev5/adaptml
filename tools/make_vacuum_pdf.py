from pathlib import Path
import os

from reportlab.lib.colors import HexColor
from reportlab.lib.pagesizes import A5
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfgen import canvas

OUTPUT = Path(__file__).resolve().parents[1] / "assets" / "vacuum" / "AeroMini.pdf"
FONTS = Path(os.environ["WINDIR"]) / "Fonts"
pdfmetrics.registerFont(TTFont("UI", FONTS / "segoeui.ttf"))
pdfmetrics.registerFont(TTFont("UIBold", FONTS / "segoeuib.ttf"))

pages = [
    (
        "Индикаторы и сигналы",
        [
            ("F2. Засор воздушного канала", "Код F2 означает засор воздушного канала."),
            ("F3. Контейнер", "Код F3 означает, что контейнер не установлен."),
            ("Два коротких сигнала", "Два коротких сигнала сообщают о полном заряде."),
            ("Синяя лампа", "Мигающая синяя лампа означает поиск станции."),
            ("Белая лампа", "Постоянная белая лампа означает готовность к уборке."),
            ("Жёлтая лампа", "Жёлтая лампа сообщает о паузе."),
        ],
    ),
    (
        "Расходники и уход",
        [
            ("Фильтр", "У AeroMini фильтр называется AM-F7."),
            ("Щётка", "Для AeroMini подходит щётка AM-B4."),
            ("Контейнер", "Объём контейнера для пыли составляет 350 мл."),
            ("Запасная салфетка", "Запасная салфетка имеет маркировку AM-C2."),
            ("Станция", "Штатная станция имеет маркировку AM-D6."),
            ("Защёлка", "Защёлка контейнера окрашена в серый цвет."),
        ],
    ),
    (
        "Режимы и параметры",
        [
            ("Тихий режим", "Тихий режим работает 40 минут."),
            ("Режим Turbo", "Время работы в режиме Turbo составляет 18 минут."),
            ("Точечная уборка", "Точечная уборка длится 3 минуты."),
            ("Ширина корпуса", "Ширина корпуса составляет 31 см."),
            ("Полная зарядка", "Полная зарядка от станции занимает 90 минут."),
            ("Режим ковра", "Режим ковра обозначен значком волны."),
        ],
    ),
]

OUTPUT.parent.mkdir(parents=True, exist_ok=True)
doc = canvas.Canvas(str(OUTPUT), pagesize=A5, invariant=1)
doc.setTitle("AeroMini. Краткая инструкция")
doc.setAuthor("AdaptML")
width, height = A5
for page, (title, items) in enumerate(pages, start=1):
    doc.setFillColor(HexColor("#EEF4FF"))
    doc.roundRect(29, height - 122, width - 58, 88, 8, fill=1, stroke=0)
    doc.setFillColor(HexColor("#245493"))
    doc.setFont("UIBold", 10)
    doc.drawString(44, height - 58, "AEROMINI / КРАТКАЯ ИНСТРУКЦИЯ")
    doc.setFillColor(HexColor("#152744"))
    doc.setFont("UIBold", 23)
    doc.drawString(44, height - 95, title)
    for i, (heading, sentence) in enumerate(items):
        y = height - 155 - 59 * i
        doc.setFillColor(HexColor("#152744"))
        doc.setFont("UIBold", 12)
        doc.drawString(44, y, heading)
        doc.setFont("UI", 11)
        doc.drawString(44, y - 19, sentence)
    doc.setStrokeColor(HexColor("#D2DCEB"))
    doc.line(44, 49, width - 44, 49)
    doc.setFillColor(HexColor("#536174"))
    doc.setFont("UI", 9)
    doc.drawString(44, 33, "Вымышленная модель для примера AdaptML")
    doc.drawRightString(width - 44, 33, str(page))
    doc.showPage()
doc.save()
