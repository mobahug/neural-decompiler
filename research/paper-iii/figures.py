"""Static SVG and PDF drawings for Paper III, rendered from the same primitives."""
from html import escape
import math

from audit import BUDGETS, HERE, LABEL, MODELS, read, table

INK = "#18293D"
COOL = "#006D6B"
WARM = "#A64620"
SLATE = "#455C71"
GRID = "#CFDADD"
PAPER = "#FFFFFF"
PALE = "#EFF6F5"
WIDTH = 500


class Figure:
    """A small shared vector surface. Coordinates increase downwards in points."""

    def __init__(self, height, desc, pdf=None):
        self.height = height
        self.pdf = pdf
        self.markup = [
            '<svg xmlns="http://www.w3.org/2000/svg" width="1000" height="%i" '
            'viewBox="0 0 500 %i" role="img">' % (height*2, height),
            f"<title>{escape(desc)}</title>",
            '<rect width="500" height="%i" fill="#ffffff"/>' % height,
        ]

    def svg(self):
        return "\n".join(self.markup+["</svg>", ""])

    def text(self, x, y, label, size=9, fill=INK, bold=False, align="start"):
        weight = "bold" if bold else "normal"
        self.markup.append(
            f'<text x="{x:.2f}" y="{y:.2f}" text-anchor="{align}" fill="{fill}" '
            f'font-family="DejaVu Sans, Verdana, Arial, sans-serif" font-weight="{weight}" '
            f'font-size="{size}">{escape(str(label))}</text>')
        if self.pdf:
            font = "VeraBold" if bold else "Vera"
            self.pdf.setFont(font, size)
            self.pdf.setFillColor(fill)
            fn = {"start": self.pdf.drawString, "middle": self.pdf.drawCentredString,
                  "end": self.pdf.drawRightString}[align]
            fn(x, self.height-y, str(label))

    def line(self, x1, y1, x2, y2, color=GRID, width=.7, dash=False):
        pattern = ' stroke-dasharray="3,3"' if dash else ""
        self.markup.append(f'<line x1="{x1:.2f}" x2="{x2:.2f}" y1="{y1:.2f}" y2="{y2:.2f}" '
                           f'stroke="{color}" stroke-width="{width}"{pattern}/>')
        if self.pdf:
            self.pdf.setDash([3, 3] if dash else [])
            self.pdf.setStrokeColor(color)
            self.pdf.setLineWidth(width)
            self.pdf.line(x1, self.height-y1, x2, self.height-y2)
            self.pdf.setDash([])

    def rect(self, x, y, width, height, color):
        self.markup.append(f'<rect x="{x:.2f}" y="{y:.2f}" width="{width:.2f}" height="{height:.2f}" '
                           f'fill="{color}"/>')
        if self.pdf:
            self.pdf.setFillColor(color)
            self.pdf.rect(x, self.height-y-height, width, height, fill=1, stroke=0)

    def dot(self, x, y, color, square=False, radius=2.7):
        if square:
            self.rect(x-radius, y-radius, 2*radius, 2*radius, color)
            return
        self.markup.append(f'<circle cx="{x:.2f}" cy="{y:.2f}" r="{radius}" fill="{color}"/>')
        if self.pdf:
            self.pdf.setFillColor(color)
            self.pdf.circle(x, self.height-y, radius, stroke=0, fill=1)

    def arrow(self, x, y, end, color=COOL):
        self.line(x, y, end, y, color, 1.8)
        self.line(end-5, y-3.5, end, y, color, 1.8)
        self.line(end-5, y+3.5, end, y, color, 1.8)


def route(pdf=None):
    f = Figure(166, "Only the change from the successor reaches the last token in the isolated test.", pdf)
    f.line(0, 1, 500, 1, GRID)
    f.text(0, 18, "Original prefix", 9, SLATE, True)
    for x, word, color in [(103, "our", SLATE), (137, "pilot", COOL), (185, "near", COOL),
                           (230, "the", SLATE), (267, "cars", INK)]:
        f.text(x, 19, word, 12, color, True)
    f.text(495, 18, "Next verb     is  /  are", 10, INK, True, "end")
    f.line(0, 31, 500, 31, GRID)
    for x, letter, role, word in [(0, "S", "Subject", "pilot"), (195, "J", "Successor", "near"),
                                  (390, "T", "Final token", "cars")]:
        fg = INK if letter == "T" else COOL
        f.rect(x, 54, 110, 53, PALE)
        f.rect(x, 54, 110, 2.4, fg)
        f.text(x+55, 72, letter+"   "+role, 9.5, fg, True, "middle")
        f.text(x+55, 94, word, 14, INK, True, "middle")
    for x, desc in ((112, "Gated read"), (307, "Live read")):
        f.text(x+40, 73, desc, 8.1, COOL, True, "middle")
        f.arrow(x+4, 82, x+75)
    f.text(152, 97, "16 of 384", 8.2, SLATE, False, "middle")
    f.text(347, 97, "J only", 8.2, SLATE, False, "middle")
    f.line(55, 107, 55, 134, SLATE, 1, True)
    f.line(55, 134, 117, 134, SLATE, 1, True)
    f.line(383, 134, 445, 134, SLATE, 1, True)
    f.line(445, 134, 445, 107, SLATE, 1, True)
    f.text(250, 137, "Direct S input at T held at its original value", 9.2, SLATE, True, "middle")
    f.line(0, 158, 500, 158, GRID)
    return f


def budgets(pdf=None):
    f = Figure(188, "Absolute successor effect by number of retained or blocked connections.", pdf)
    f.text(0, 10, "Absolute effect relative to all connections", 9.2, INK, True)
    for x, label, color, square in [(280, "Keep selected", COOL, False), (383, "Block selected", WARM, True)]:
        f.dot(x, 7, color, square)
        f.text(x+8, 10, label, 8.6, color, True)
    values = {(r["model"], r["intervention"], int(r["connections"])): r
              for r in table("blind-budgets") if r["mode"] == "actual"}
    for index, m in enumerate(MODELS):
        x0 = (34, 291)[index]
        f.text(x0, 31, LABEL[m], 10.3, INK, True)

        def xm(i):
            return x0+9+math.log2(BUDGETS[i])*185/6

        def ym(value):
            return 148-95*value

        f.rect(xm(3)-11, ym(1.13), 22, 107.35, PALE)
        for t in (0, 25, 50, 75, 100):
            y = ym(t/100)
            f.line(x0, y, x0+203, y, GRID if t != 100 else SLATE, .6, t == 100)
            f.text(x0-5, y+2.6, f"{t}%", 7.7, SLATE, False, "end")
        for i, count in enumerate(BUDGETS):
            f.text(xm(i), 161, count, 8.7, COOL if count == 16 else INK, count == 16, "middle")
        for arm, color, square in (("keep", COOL, False), ("remove", WARM, True)):
            last = None
            for i, count in enumerate(BUDGETS):
                d = values[m, arm, count]
                center, lower, upper = [ym(float(d[k])) for k in ("share", "lower", "upper")]
                x = xm(i)
                if last is not None:
                    f.line(*last, x, center, color, 1.25, square)
                last = x, center
                f.line(x, lower, x, upper, color, .9)
                for yy in (lower, upper):
                    f.line(x-3.5, yy, x+3.5, yy, color, .9)
                f.dot(x, center, color, square, 2.15)
    f.text(250, 181, "Number of ranked connections in the intervention (log scale)", 8.6, SLATE, False, "middle")
    return f


def comparisons(pdf=None):
    f = Figure(179, "Paired MAE reductions against the strongest comparator for each task.", pdf)
    f.text(0, 11, "Reduction in mean absolute error", 9.4, INK, True)
    for i, m in enumerate(MODELS):
        x = 340+i*85
        color = (COOL, WARM)[i]
        f.dot(x, 8, color, i == 1)
        f.text(x+9, 11, LABEL[m], 8.7, color, True)
    def x(v):
        return 157+(v+20)*2.87
    f.rect(0, 27, 499, 31, PALE)
    f.rect(0, 91, 499, 31, PALE)
    for t in (-20, 0, 10, 30, 50, 70):
        color = SLATE if t in (0, 10) else GRID
        f.line(x(t), 24, x(t), 154, color, .85 if t == 0 else .6, t == 10)
        f.text(x(t), 167, f"{t}%", 8.1, SLATE, t in (0, 10), "middle")
    results = read("blind-score")["results"]
    comparisons = (("Integrated ranking", "Successor forecast"),
                   ("Integrated ranking", "Real noun change"),
                   ("Responsive updates", "Pair forecast"),
                   ("Unrestricted shift", "Whole forecast"))
    for j, (name, target) in enumerate(comparisons):
        mid = 42+j*32
        f.text(4, mid-1, name, 8.8, INK, True)
        f.text(4, mid+10, target, 8.1, SLATE)
        for i, m in enumerate(MODELS):
            r = results[m]
            result = (r["successor"]["blind"]["advantage"], r["successor"]["actual"]["advantage"],
                      r["pair"]["advantage"], r["full"]["vs_live"])[j]
            y = mid+(-6 if i == 0 else 6)
            color = (COOL, WARM)[i]
            lo, hi = [x(100*v) for v in result["reduction_ci"]]
            f.line(lo, y, hi, y, color, 1.5)
            for xx in (lo, hi):
                f.line(xx, y-2.6, xx, y+2.6, color, 1)
            f.dot(x(100*result["reduction"]), y, color, i == 1, 2.8)
            f.text(494, y+2.9, f'{result["reduction"]:+.1%}', 8.7, color, True, "end")
    return f


FIGURES = {"route": route, "budgets": budgets, "comparisons": comparisons}


def export(check=False):
    for name, factory in FIGURES.items():
        path = HERE / "figures" / (name+".svg")
        data = factory().svg().encode("utf-8")
        if check:
            assert path.read_bytes() == data, path
        else:
            path.parent.mkdir(exist_ok=True)
            path.write_bytes(data)


if __name__ == "__main__":
    export()
