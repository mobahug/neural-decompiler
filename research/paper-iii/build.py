"""Build the GitHub figures and a deterministic, linked PDF from paper.md."""

import argparse
from html import escape
import io
from pathlib import Path
import re

import reportlab
from reportlab.lib import colors
from reportlab.lib.enums import TA_LEFT, TA_RIGHT
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfgen.canvas import Canvas
from reportlab.platypus import Paragraph

from audit import HERE, EVIDENCE
from figures import COOL, FIGURES, GRID, INK, PALE, PAPER, SLATE, WIDTH, export

GITHUB = "https://github.com/mobahug/neural-decompiler"
BRANCH = "research/single-prefix"
PDF = HERE / "output" / "pdf" / "number-transfer.pdf"
SOURCE = HERE / "paper.md"
W, H = A4
M = (W-WIDTH)/2
TOP = 65
BOTTOM = 61
TEXT = "#202D3B"
BODY = "Times-Roman"
BOLD = "Times-Bold"
TITLE = "How subject number reaches the next token"
RUNNING = ["Overview", "Background", "Data", "Forecast", "Interventions", "Final trial",
           "Causal tests", "Baselines", "Transfer", "Discussion", "Reproduction", "References"]
COLUMNS = {
    # Absolute column widths. Every table is intentionally flush with the body.
    1: (120, 55, 107, 218),
    2: (96, 404),
    3: (108, 173, 219),
    4: (87, 118, 94, 98, 103),
    5: (80, 60, 127, 125, 108),
    6: (74, 129, 165, 132),
    7: (64, 69, 89, 90, 92, 96),
    8: (104, 57, 98, 95, 82, 64),
    9: (132, 83, 106, 88, 91),
    10: (54, 220, 226),
}
TABLE_PAGE = {3: 1, 4: 2, 5: 3, 6: 4, 7: 6, 8: 7, 9: 8, 11: 9}


def fonts():
    root = Path(reportlab.__file__).resolve().parent / "fonts"
    for name, file in (("Vera", "Vera"), ("VeraBold", "VeraBd"),
                       ("VeraItalic", "VeraIt"), ("VeraBoldItalic", "VeraBI")):
        pdfmetrics.registerFont(TTFont(name, str(root / (file+".ttf"))))
    pdfmetrics.registerFontFamily("Vera", normal="Vera", bold="VeraBold", italic="VeraItalic",
                                  boldItalic="VeraBoldItalic")


def address(link):
    if link.startswith("https://"):
        return link
    rel = (HERE / link).resolve().relative_to(HERE.parents[1]).as_posix()
    revision = BRANCH if rel.startswith("research/paper-iii/") else EVIDENCE
    return f"{GITHUB}/blob/{revision}/{rel}"


def inline(s):
    # The manuscript uses only emphasis and ordinary Markdown links.
    tags = re.compile(r"\[([^\]]+)\]\(([^)]+)\)|\*\*(.+?)\*\*|\*([^*]+)\*")
    result, start = "", 0
    for hit in tags.finditer(s):
        result += escape(s[start:hit.start()], quote=False)
        label, link, bold, italic = hit.groups()
        if link:
            result += f'<link href="{escape(address(link))}" color="{COOL}">{escape(label, quote=False)}</link>'
        elif bold:
            result += "<b>"+escape(bold, quote=False)+"</b>"
        else:
            result += "<i>"+escape(italic, quote=False)+"</i>"
        start = hit.end()
    return result+escape(s[start:], quote=False)


def paragraph(s, font, size, leading, color=TEXT, align=TA_LEFT, markup=True):
    return Paragraph(inline(s) if markup else s, ParagraphStyle(
        "text", fontName=font, fontSize=size, leading=leading, textColor=colors.HexColor(color),
        alignment=align, splitLongWords=False, allowWidows=0, allowOrphans=0, spaceAfter=0, spaceBefore=0))


class Layout:
    """Typeset a complete page, with a measuring pass and a strict bottom limit."""

    def __init__(self, pdf, number, size, leading, space):
        self.c, self.no = pdf, number
        self.size, self.leading, self.space = size, leading, space
        self.y = H-TOP
        self.table_number = TABLE_PAGE.get(number, 0)
        self.previous = None

    def text(self, x, y, s, font, size, color, right=False):
        if not self.c:
            return
        self.c.setFont(font, size)
        self.c.setFillColor(color)
        fn = self.c.drawRightString if right else self.c.drawString
        fn(x, y, s)

    def line(self, x1, y1, x2, y2, color, width):
        if self.c:
            self.c.setLineWidth(width)
            self.c.setStrokeColor(color)
            self.c.line(x1, y1, x2, y2)

    def rect(self, x, y, w, h, color):
        if self.c:
            self.c.setFillColor(color)
            self.c.rect(x, y, w, h, stroke=0, fill=1)

    def furniture(self):
        self.text(M, H-35, "NEURAL DECOMPILER", "VeraBold", 8.4, INK)
        self.text(W-M, H-35, "RESEARCH REPORT    /    III", "Vera", 8.1, SLATE, True)
        self.line(M, H-45, W-M, H-45, GRID, .72)
        self.line(M, H-45, M+42, H-45, COOL, 1.65)
        self.line(M, 46, W-M, 46, GRID, .7)
        self.text(M, 29, "23 DEC 2026     /     "+RUNNING[self.no-1].upper(), "Vera", 8.05, SLATE)
        self.text(W-M, 29, f"{self.no:02d}    /    {len(RUNNING)}", "VeraBold", 8.15, INK, True)

    def block(self, p, left=0, right=0):
        width = WIDTH-left-right
        _, height = p.wrap(width, 1200)
        self.y -= height
        if self.c:
            if p.minWidth() > width+.1:
                raise ValueError(f"Oversize word on page {self.no}")
            p.drawOn(self.c, M+left, self.y)

    def title(self, line):
        if line.startswith("# "):
            assert line[2:] == TITLE
            self.text(M, self.y-32, "How subject number reaches", BOLD, 34.6, INK)
            self.text(M, self.y-68, "the next token", BOLD, 34.6, INK)
            self.y -= 79
        else:
            s = line[3:]
            size = 23.8
            while pdfmetrics.stringWidth(s, BOLD, size) > WIDTH:
                size -= .2
            self.block(paragraph(s, BOLD, size, size+5.2, INK))
            self.y -= 7*self.space


    def table(self, text):
        rows = [[s.strip() for s in r.strip("|").split("|")] for r in text.splitlines()]
        rules = rows.pop(1)
        widths = COLUMNS[self.table_number]
        assert sum(widths) == WIDTH
        self.table_number += 1
        self.y -= 2*self.space
        for ri, row in enumerate(rows):
            assert len(row) == len(widths)
            cells = []
            for j, (s, width) in enumerate(zip(row, widths)):
                align = TA_RIGHT if rules[j].endswith(":") else TA_LEFT
                font = "VeraBold" if ri == 0 else "Vera"
                size = 8.4 if ri == 0 else 8.85
                pad = 5
                if ri == 0 and len(widths) > 4:
                    size = 8.05
                if self.table_number in (6, 11) and ri:
                    size = 8.5
                p = paragraph(s, font, size, size+2.35, PAPER if ri == 0 else TEXT, align)
                _, h = p.wrap(width-2*pad, 180)
                if p.minWidth() > width-2*pad+.3:
                    raise ValueError(f"Oversize table cell {s!r} in table {self.table_number-1}")
                cells.append((p, h))
            vert = 3.8*self.space+1.12
            height = max(t[1] for t in cells)+2*vert
            self.y -= height
            self.rect(M, self.y, WIDTH, height, INK if ri == 0 else ("#F0F5F6" if ri % 2 else PAPER))
            x = M
            for (p, h), width in zip(cells, widths):
                if self.c:
                    p.drawOn(self.c, x+pad, self.y+(height-h)/2)
                x += width
        self.line(M, self.y, M+WIDTH, self.y, GRID, .75)

    def program(self, body):
        lines = body.splitlines()[1:-1]
        height = 12.2*len(lines)+15
        self.rect(M, self.y-height, WIDTH, height, PALE)
        self.rect(M, self.y-height, 2.4, height, COOL)
        for i, line in enumerate(lines):
            if pdfmetrics.stringWidth(line, "Vera", 9.5) > WIDTH-24:
                raise ValueError(line)
            self.text(M+12, self.y-16.5-i*12.2, line, "Vera", 9.5, INK)
        self.y -= height

    def draw(self, group):
        if self.previous:
            self.y -= (3.7 if self.previous in ("figure", "table") else 8.6)*self.space
        kind = "body"
        if group.startswith(("## ", "# ")):
            self.title(group)
        elif group.startswith("### "):
            self.y -= 3*self.space
            self.block(paragraph(group[4:], "VeraBold", 11.2, 14.3, COOL))
            self.y += 3*self.space
        elif group.startswith("|"):
            self.table(group)
            kind = "table"
        elif group.startswith(chr(96)*3):
            self.program(group)
        elif group.startswith("!["):
            name = Path(re.search(r"\(([^)]+)\)$", group).group(1)).stem
            f = FIGURES[name]
            self.y -= f().height
            if self.c:
                self.c.saveState()
                self.c.translate(M, self.y)
                f(self.c)
                self.c.restoreState()
            kind = "figure"
        elif group.startswith(("*Table ", "*Figure ")):
            n, caption = group[1:-1].split(". ", 1)
            label = '<font color="'+COOL+'"><b>'+n+'.</b></font> '
            self.block(paragraph(label+inline(caption), "Vera", 8.7, 11.65, SLATE, markup=False))
        elif self.no == 1 and group.startswith("*Forecasting"):
            self.block(paragraph(group[1:-1], "Times-Italic", 15.5, 19, COOL))
        elif self.no == 1 and group.startswith("**Neural"):
            self.block(paragraph(group, "Vera", 9.3, 13, SLATE))
            self.y -= 10
            self.line(M, self.y, W-M, self.y, GRID, .8)
        elif self.no == 12 and group.startswith("["):
            number, ref = group.split("] ", 1)
            self.text(M, self.y-10, number+"]", "VeraBold", 8.7, COOL)
            self.block(paragraph(ref, BODY, 11.2, 14.7, TEXT), 26)
        else:
            self.block(paragraph(group, BODY, self.size, self.leading, TEXT))
        self.previous = kind

    def run(self, groups):
        if self.c:
            self.furniture()
            title = groups[0].lstrip("# ")
            self.c.bookmarkPage(f"p{self.no}")
            self.c.addOutlineEntry(title, f"p{self.no}")
        for group in groups:
            self.draw(group)
        return self.y-BOTTOM


def pages():
    parts = re.split(r"<!-- page \d+ -->", SOURCE.read_text(encoding="utf-8"))
    assert len(parts) == len(RUNNING)
    return [text.strip().split("\n\n") for text in parts]


def style(number, groups):
    for settings in ((11.9, 16.4, 1.17), (11.8, 16, 1.08), (11.6, 15.55, 1),
                     (11.5, 15.2, .93), (11.35, 14.8, .89), (11.2, 14.4, .79),
                     (11, 14.1, .73), (10.9, 13.95, .65), (10.75, 13.75, .58)):
        room = Layout(None, number, *settings).run(groups)
        if room >= 0:
            return settings
    raise ValueError(f"Page {number} is too long by {-room:.1f} pt")


def build(verbose=True):
    fonts()
    stream = io.BytesIO()
    c = Canvas(stream, pagesize=A4, invariant=1, pageCompression=1)
    c.setTitle(TITLE)
    c.setAuthor("Neural Decompiler project")
    c.setCreator("Neural Decompiler project / Paper III")
    c.setDateFormatter(lambda *args: "D:20261223")
    c.setSubject("Technical report III. Forecasting number transfer in English subject-verb agreement.")
    c.setKeywords("mechanistic interpretability, agreement, Pythia, GPT-2, causal interventions")
    for number, groups in enumerate(pages(), 1):
        chosen = style(number, groups)
        room = Layout(c, number, *chosen).run(groups)
        if room < 0:
            raise ValueError(f"Page {number} overflow")
        if verbose:
            print(f"{number:2}  {chosen[0]:5.2f} pt   {room:5.1f} pt free  {groups[0]}")
        c.showPage()
    c.save()
    return stream.getvalue()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="Compare rebuilt figures and PDF with the released files")
    args = parser.parse_args()
    export(args.check)
    data = build()
    if args.check:
        assert PDF.read_bytes() == data, "PDF differs from a fresh build"
    else:
        PDF.parent.mkdir(exist_ok=True, parents=True)
        PDF.write_bytes(data)
    print(PDF.name, len(data), "bytes")
