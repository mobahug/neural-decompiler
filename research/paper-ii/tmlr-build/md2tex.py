"""Convert a paper II draft (Markdown) into LaTeX for the TMLR template, as an anonymous build.

Adapted from the first paper's converter (research/paper/tmlr-build/md2tex.py). The internal header and every hidden
trace are dropped; the statement on AI tools becomes an unmarked footnote headed "Use of AI tools.", and the draft's
working note in its bold lead is dropped; the fenced pseudo-code is set in an alltt block; Appendix A (the
repository's paths and commits) and the other mentions of the repository or of the authors' earlier paper are
replaced by anonymous text (anonymous.json); and the output is refused if it still contains a name, a path or a
commit-like string (LEAKS). The output is plain ASCII LaTeX.
Usage: md2tex.py draft.md main.tex
"""
import json
import re
import sys
from pathlib import Path

SRC, OUT = Path(sys.argv[1]), Path(sys.argv[2])
MARKER = re.compile(r"^(\s*)([-*]|\d+\.)\s+")


def special(line):
    return (not line.strip()) or line.startswith(("|", "#", "![", "```"))


def unwrap(lines):
    """Join each paragraph, list item and blockquote onto one line, so that hidden traces can be removed whole.
    A fenced block is kept line for line, with its blank lines marked so that the block split keeps it whole."""
    out, i = [], 0
    while i < len(lines):
        line = lines[i]
        if line.startswith("```"):
            j = next(k for k in range(i + 1, len(lines)) if lines[k].startswith("```"))
            out.extend([lines[i]] + [x if x.strip() else "\x02" for x in lines[i + 1:j]] + [lines[j]])
            i = j + 1; continue
        if special(line):
            out.append(line); i += 1; continue
        if line.startswith(">"):
            j = i
            while j < len(lines) and lines[j].startswith(">"):
                j += 1
            out.append("> " + " ".join(x[1:].strip() for x in lines[i:j])); i = j; continue
        m = MARKER.match(line)
        prefix = m.group(0) if m else re.match(r"^\s*", line).group(0)
        j = i + 1
        while j < len(lines) and not special(lines[j]) and not MARKER.match(lines[j]) and not lines[j].startswith(">"):
            j += 1
        body = " ".join(x.strip() for x in lines[i:j])
        body = body[len(prefix.strip()):].strip() if m else body.strip()
        out.append(prefix + body); i = j
    return out


text = "\n".join(unwrap(SRC.read_text(encoding="utf-8").split("\n")))
text = re.sub(r"<!--.*?-->", "", text, flags=re.S)
# Mentions of the repository and of the authors' earlier paper, replaced in the anonymous build. Each must occur, so
# that a change in the draft is noticed here.
IN_TEXT = json.loads((Path(__file__).parent / "anonymous.json").read_text(encoding="utf-8"))
for old, new in IN_TEXT["in_text"].items():
    if old not in text:
        raise SystemExit(f"anonymous.json: not in the draft: {old[:70]}")
    text = text.replace(old, new)

UNI = {
    "–": "--", "—": "---", "§": r"\S{}", "²": r"\textsuperscript{2}", "“": "``", "”": "''", "‘": "`", "’": "'",
    "Δ": r"$\Delta$", "κ": r"$\kappa$", "−": r"$-$", "á": r"\'{a}", "é": r"\'{e}", "à": r"\`{a}", "…": r"\ldots{}",
    "γ": r"$\gamma$", "≤": r"$\leq$", "Π": r"$\Pi$", "∥": r"$\parallel$", "⊙": r"$\odot$", "≥": r"$\geq$",
    "τ": r"$\tau$", "ć": r"\'{c}", "ρ": r"$\rho$",
    "→": r"$\rightarrow$", "×": r"$\times$", "≈": r"$\approx$", "∪": r"$\cup$", "½": r"$\frac{1}{2}$",
    "∞": r"$\infty$", "·": r"$\cdot$", "α": r"$\alpha$", "‖": r"$\|$", "è": r"\`{e}", "ü": r"\"{u}", "±": r"$\pm$",
}
SUP = str.maketrans("⁻⁰¹²³⁴⁵⁶⁷⁸⁹", "-0123456789")
SUB = str.maketrans("₀₁₂₃₄₅₆₇₈₉", "0123456789")
SPECIAL = {"\\": r"\textbackslash{}", "&": r"\&", "%": r"\%", "$": r"\$", "#": r"\#", "_": r"\_", "{": r"\{",
           "}": r"\}", "~": r"\textasciitilde{}", "^": r"\textasciicircum{}", "<": r"\textless{}",
           ">": r"\textgreater{}"}


def plain(t):
    """Escape plain text and map its non-ASCII characters."""
    t = re.sub(r"(.)̂", lambda m: "\x00HAT" + m.group(1) + "\x00", t)
    t = re.sub(r"[₀-₉]+", lambda m: "\x00SUB" + m.group(0).translate(SUB) + "\x00", t)
    t = re.sub(r"[⁻⁰¹²³⁴⁵⁶⁷⁸⁹]+", lambda m: "\x00SUP" + m.group(0).translate(SUP) + "\x00", t)
    out = []
    for part in re.split(r"(\x00[^\x00]*\x00)", t):
        if part.startswith("\x00HAT"):
            out.append(r"$\hat{" + part[4:-1] + "}$")
        elif part.startswith("\x00SUB"):
            out.append("$_{" + part[4:-1] + "}$")
        elif part.startswith("\x00SUP"):
            out.append("$^{" + part[4:-1] + "}$")
        else:
            for ch in part:
                if ch == "\x01":  # an empty group, set by quotes() between a single and a double closing quote
                    out.append("{}")
                elif ch in SPECIAL:
                    out.append(SPECIAL[ch])
                elif ord(ch) > 127:
                    if ch not in UNI:
                        raise SystemExit(f"unmapped character {ch!r} (U+{ord(ch):04X})")
                    out.append(UNI[ch])
                else:
                    out.append(ch)
    return "".join(out)


def quotes(t):
    """Straight double quotes inside a curly quotation become single quotes; other pairs become TeX quotes."""
    t = re.sub("\u201c([^\u201d]*)\u201d",
               lambda m: "\u201c" + re.sub(r'"([^"]*)"', "`\\1'\x01", m.group(1)) + "\u201d", t)
    return re.sub(r'"([^"]*)"', r"``\1''", t)


CITEKEYS = json.loads((Path(__file__).parent / "citekeys.json").read_text(encoding="utf-8"))
CITE_AUTHORS = sorted({k.rsplit(", ", 1)[0] for k in CITEKEYS}, key=len, reverse=True)
CITE = re.compile(r"(?<![\w-])(" + "|".join(re.escape(a) for a in CITE_AUTHORS)
                  + r"), ((?:19|20)\d\d[a-c]?(?:, (?:19|20)\d\d[a-c]?)*)")
NARRATIVE = re.compile(r"(?<![\w-])(" + "|".join(re.escape(a) for a in CITE_AUTHORS) + r") \(((?:19|20)\d\d[a-c]?)\)")
USED = set()


def cite(t):
    """'Geiger et al., 2021, 2024' -> \\citealp{...}, the surrounding parentheses staying in the text; and the narrative
    'Shi et al. (2024)' -> \\citet{...}."""
    if NARRATIVE.search(t):
        out, last = [], 0
        for m in NARRATIVE.finditer(t):
            k = CITEKEYS.get(f"{m.group(1)}, {m.group(2)}")
            if k is None:
                raise SystemExit(f"no BibTeX key for {m.group(1)}, {m.group(2)}")
            USED.add(k)
            out.append(cite(t[last:m.start()]))
            out.append(r"\citet{" + k + "}")
            last = m.end()
        out.append(cite(t[last:]))
        return "".join(out)
    out, last = [], 0
    for m in CITE.finditer(t):
        keys = []
        for year in m.group(2).split(", "):
            k = CITEKEYS.get(f"{m.group(1)}, {year}")
            if k is None:
                raise SystemExit(f"no BibTeX key for {m.group(1)}, {year}")
            keys.append(k)
        USED.update(keys)
        out.append(plain(quotes(t[last:m.start()])))
        out.append(r"\citealp{" + ",".join(keys) + "}")
        last = m.end()
    out.append(plain(quotes(t[last:])))
    return "".join(out)


def inline(t):
    out, i, buf = [], 0, []

    def flush():
        if buf:
            out.append(cite("".join(buf)))
            buf.clear()

    while i < len(t):
        if t[i] == "\\" and i + 1 < len(t) and t[i + 1] in "*_[]()#`":
            buf.append(t[i + 1]); i += 2; continue
        if t[i] == "`":
            j = t.index("`", i + 1)
            code = plain(t[i + 1:j])
            if re.fullmatch(r"[0-9a-f]{20,}", code):  # a long hash may break every eight characters
                code = r"\allowbreak{}".join(code[k:k + 8] for k in range(0, len(code), 8))
            flush(); out.append(r"\texttt{" + code + "}"); i = j + 1; continue
        if t.startswith("**", i):
            j = t.index("**", i + 2)
            flush(); out.append(r"\textbf{" + inline(t[i + 2:j]) + "}"); i = j + 2; continue
        if t[i] == "*" and i + 1 < len(t) and t[i + 1] != " ":
            j = i + 1
            while True:
                j = t.index("*", j)
                if t[j - 1] != "\\":
                    break
                j += 1
            flush(); out.append(r"\emph{" + inline(t[i + 1:j]) + "}"); i = j + 1; continue
        m = re.match(r"\[([^\]]+)\]\(([^)]+)\)", t[i:])
        if m:
            flush()
            label, url = m.group(1), m.group(2)
            if url.startswith("http") and "github.com/mobahug" not in url:
                out.append(r"\href{" + url.replace("%", r"\%").replace("#", r"\#") + "}{" + inline(label) + "}")
            elif "github.com/mobahug" in url:
                out.append("[repository link removed for anonymity]")
            else:
                out.append(inline(label))
            i += m.end(); continue
        buf.append(t[i]); i += 1
    flush()
    return "".join(out)


lines = text.split("\n")
blocks, cur = [], []
for line in lines:
    if line.strip():
        cur.append(line)
    elif cur:
        blocks.append(cur); cur = []
if cur:
    blocks.append(cur)

body, title, abstract, ai_note = [], "", "", ""
state = {"appendix": False, "refs": False, "pin": False}


LINE_PT = 469.75  # the template's 6.5 in text width


def min_fraction(column, header):
    """The widest unbreakable word of a column, in \\footnotesize, as a fraction of the line (with column padding).
    Code words wider than 0.3 of the line may break after their underscores."""
    best = 0.0
    for index, cell in enumerate([header] + column):
        for code in re.findall(r"`([^`]*)`", cell):
            for word in code.split():
                width = len(word) * 4.2
                if width > 0.3 * LINE_PT:
                    width = max(len(part) + 1 for part in re.split(r"[_|]", word)) * 4.2
                best = max(best, width)
        for token in re.split(r"[\s\u2013]+", re.sub(r"`[^`]*`|\*", " ", cell)):
            # TeX breaks after hyphens, but a short hyphenated label such as "(MD-1)," is kept whole
            for word in ([token] if len(token) <= 8 else re.split(r"-", token)):
                best = max(best, len(word) * (4.6 if index == 0 else 4.1))
    return (best + 8) / LINE_PT


def column_fractions(head, data):
    n = len(head)
    lens = [max(6, sum(len(r[k]) for r in [head] + data) / (len(data) + 1)) for k in range(n)]
    weights = [l ** 0.8 for l in lens]
    avail = 1.0 - 0.02 * n
    mins = [min_fraction([r[k] for r in data], head[k]) for k in range(n)]
    fixed = {}
    while True:  # columns below their minimum get it; the rest share what is left in proportion
        free = [k for k in range(n) if k not in fixed]
        rest = avail - sum(fixed.values())
        if not free:
            return [fixed[k] * avail / sum(fixed.values()) for k in range(n)]
        tot = sum(weights[k] for k in free)
        new = {k: mins[k] for k in free if rest * weights[k] / tot < mins[k]}
        if not new:
            return [fixed.get(k, rest * weights[k] / tot) for k in range(n)]
        fixed.update(new)


def table(rows, caption, label):
    cells = [[c.strip().replace("\\|", "|") for c in re.split(r"(?<!\\)\|", r.strip()[1:-1])] for r in rows]
    head, data = cells[0], cells[2:]
    spec = "".join(r">{\raggedright\arraybackslash}p{%.3f\linewidth}" % f for f in column_fractions(head, data))
    long_table = len(data) > 20
    hdr = " & ".join(r"\textbf{" + inline(h) + "}" for h in head) + r" \\ \hline"
    rows_tex = "\n".join(" & ".join(inline(c).replace(r"\_", r"\_\allowbreak{}") for c in r) + r" \\" for r in data)
    if long_table:
        return (r"{\footnotesize\setlength{\tabcolsep}{3pt}" "\n" r"\begin{longtable}{" + spec + "}\n"
                + r"\caption{" + caption + "}" + label + r"\\ \hline" + "\n" + hdr + "\n\\endfirsthead\n\\hline\n"
                + hdr + "\n\\endhead\n" + rows_tex + "\n\\hline\n\\end{longtable}}\n")
    place = "tbp" if state["appendix"] else "!tb"  # body floats never take a page of their own
    return (r"\begin{table}[" + place + "]\n" r"\caption{" + caption + "}" + label + "\n" r"\vspace{3pt}" "\n"
            r"{\footnotesize\setlength{\tabcolsep}{3pt}" "\n" r"\begin{tabular}{" + spec + "}\n\\hline\n" + hdr
            + "\n" + rows_tex + "\n\\hline\n\\end{tabular}}\n\\end{table}\n")


def alltt(line):
    """One line of the fenced pseudo-code in alltt: braces and backslashes escaped, symbols as inline math."""
    out = []
    for ch in line:
        if ch in "\\{}":
            out.append({"\\": r"\textbackslash{}", "{": r"\{", "}": r"\}"}[ch])
        elif ord(ch) > 127:
            math = {"Δ": r"\Delta", "≤": r"\leq", "≥": r"\geq", "−": "-", "…": r"\ldots", "·": r"\cdot"}.get(ch)
            if math is None:
                raise SystemExit(f"unmapped character in code {ch!r}")
            out.append(r"\(" + math + r"\)")
        else:
            out.append(ch)
    return "".join(out)


def inline_table(rows):
    cells = [[c.strip().replace("\\|", "|") for c in re.split(r"(?<!\\)\|", r.strip()[1:-1])] for r in rows]
    head, data = cells[0], cells[2:]
    spec = "".join(r">{\raggedright\arraybackslash}p{%.3f\linewidth}" % f for f in column_fractions(head, data))
    hdr = " & ".join(r"\textbf{" + inline(h) + "}" for h in head) + r" \\ \hline"
    rows_tex = "\n".join(" & ".join(inline(c).replace(r"\_", r"\_\allowbreak{}") for c in r) + r" \\" for r in data)
    return ("\\begin{center}{\\footnotesize\\setlength{\\tabcolsep}{3pt}\n\\begin{tabular}{" + spec + "}\n\\hline\n"
            + hdr + "\n" + rows_tex + "\n\\hline\n\\end{tabular}}\\end{center}")


WIDTHS = {"F1-read-across-sets.png": 0.85, "F3-members.png": 0.85}
APPENDIX_START = [r"\clearpage", r"\appendix", r"\renewcommand{\thefigure}{\thesection\arabic{figure}}",
                  r"\renewcommand{\thetable}{\thesection\arabic{table}}",
                  r"\renewcommand{\theHfigure}{\thesection.\arabic{figure}}",
                  r"\renewcommand{\theHtable}{\thesection.\arabic{table}}"]
# Strings that must not reach the anonymous build: the first paper's identifying names (its supplement.py), paths and
# repository words, and commit-like hex strings.
LEAKS = re.compile(r"gaborhorvath|ulenius|mobahug|gaborulenius|\bgabor\b|/Users/|research/|experiments/|docs/superpowers"
                   r"|\.md\b|c004|github\.com/(?!TransformerLensOrg)|(?=[0-9a-f]*[a-f])(?=[0-9a-f]*\d)\b[0-9a-f]{7,40}\b", re.I)


def split_caption(block_text, kind):
    """'**Table 3. Title.** rest' -> ('\\textbf{Title.} rest', number)."""
    m = re.match(r"\*\*" + kind + r" ([A-Z]?\d+)\. (.*?)\*\*(.*)$", block_text, flags=re.S)
    if not m:
        m = re.match(r"\*\*" + kind + r" ([A-Z]?\d+)\. (.*?),\*\*(.*)$", block_text, flags=re.S)
        if not m:
            raise SystemExit(f"caption not parsed: {block_text[:80]}")
        return r"\textbf{" + inline(m.group(2)) + ",}" + inline(m.group(3)), m.group(1)
    return r"\textbf{" + inline(m.group(2)) + "}" + inline(m.group(3)), m.group(1)


def item_lines(block):
    """A list block, one item per line after unwrapping, possibly nested by indentation."""
    out, stack = [], []
    for line in block:
        m = re.match(r"^(\s*)([-*]|\d+\.)\s+(.*)$", line)
        depth = len(m.group(1)) // 3
        env = "enumerate" if m.group(2)[0].isdigit() else "itemize"
        while len(stack) > depth + 1 or (len(stack) == depth + 1 and stack[-1] != env):
            out.append(r"\end{" + stack.pop() + "}")
        if len(stack) < depth + 1:
            out.append(r"\begin{" + env + "}"); stack.append(env)
        text = inline(m.group(3))
        out.append((r"\item{} " if text.startswith("[") else r"\item ") + text)  # "[status]:" is not a label
    while stack:
        out.append(r"\end{" + stack.pop() + "}")
    return "\n".join(out)


i = 0
while i < len(blocks):
    b = blocks[i]
    first = b[0]
    joined = " ".join(x.strip() for x in b)
    if first.startswith("# "):
        title = inline(first[2:].strip()); i += 1; continue
    if re.match(r"\*\*Draft v\d", first):
        i += 1; continue
    if first.startswith("```"):
        code = [x.replace("\x02", "") for x in b[1:-1]]
        body.append("\\noindent\\begin{minipage}{\\linewidth}{\\footnotesize\n\\begin{alltt}\n" + "\n".join(alltt(x) for x in code)
                    + "\n\\end{alltt}}\\end{minipage}")
        i += 1; continue
    if first.startswith("## "):
        name = first[3:].strip()
        if name == "Abstract":
            abstract = inline(" ".join(x.strip() for x in blocks[i + 1])); i += 2; continue
        if name == "References":
            state["refs"] = True
            body.append("\n".join([r"\FloatBarrier",
                                   r"\renewcommand{\bibsection}{\section*{References}\label{refsstart}}",
                                   r"\bibliography{references}", r"\bibliographystyle{tmlr}"]))
            i += 1; continue
        m = re.match(r"Appendix ([A-Z]): (.*)$", name)
        if m and m.group(2) in IN_TEXT["sections"]:  # an appendix that names the repository: anonymous text instead
            if not state["appendix"]:
                body.append("\n".join(APPENDIX_START))
                state["appendix"] = True
            body.append(r"\section{" + inline(m.group(2)[:1].upper() + m.group(2)[1:]) + "}" "\n"
                        r"\setcounter{figure}{0}\setcounter{table}{0}" "\n" + inline(IN_TEXT["sections"][m.group(2)]))
            i += 1
            while i < len(blocks) and not blocks[i][0].startswith("## "):
                i += 1
            continue
        if m:
            if not state["appendix"]:
                body.append("\n".join(APPENDIX_START))
                state["appendix"] = True
            starts_with_figure = i + 1 < len(blocks) and blocks[i + 1][0].startswith("![")
            state["pin"] = starts_with_figure  # its first figure is set here, on the heading's page
            body.append(r"\FloatBarrier" "\n" + (r"\clearpage" "\n" if starts_with_figure else "")
                        + r"\section{" + inline(m.group(2)[:1].upper() + m.group(2)[1:]) + "}" "\n" r"\setcounter{figure}{0}\setcounter{table}{0}")
            state["refs"] = False
            i += 1; continue
        body.append(r"\section{" + inline(re.sub(r"^\d+\.\s*", "", name)) + "}"); i += 1; continue
    if first.startswith("### "):
        body.append(r"\subsection{" + inline(re.sub(r"^\d+\.\d+\s*", "", first[4:].strip())) + "}"); i += 1; continue
    if first.startswith("**Use of AI tools"):
        note = re.sub(r"^\*\*Use of AI tools.*?\.\*\*\s*", "", joined, flags=re.S)  # the bold lead, to its ".**"
        ai_note = r"\textbf{Use of AI tools.} " + inline(note); i += 1; continue
    if state["refs"]:  # the Markdown list is the readable copy; the build uses references.bib
        i += 1; continue
    if first.startswith("!["):
        m = re.match(r"!\[[^\]]*\]\(figures/([^)]+)\)", first)
        cap, num = split_caption(" ".join(x.strip() for x in blocks[i + 1]), "Figure")
        width = WIDTHS.get(m.group(1), 1.0)
        place = "H" if state["pin"] else "tbp" if state["appendix"] else "!tb"
        state["pin"] = False
        parts = [m.group(1)[:-4] + ".pdf"]  # the vector PDF drawn beside each PNG
        body.append(r"\begin{figure}[" + place + "]\n" r"\centering" "\n"
                    + r"\includegraphics[width=%.2f\linewidth]{figures/%s}" % (width, parts[0]) + "\n"
                    + r"\caption{" + cap + "}\\label{fig:" + num + "}\n\\end{figure}")
        i += 2; continue
    if first.startswith("**Table ") and i + 1 < len(blocks) and blocks[i + 1][0].startswith("|"):
        cap, num = split_caption(joined, "Table")
        step = 2
        source = " ".join(x.strip() for x in blocks[i + 2]) if i + 2 < len(blocks) else ""
        if source.startswith("The table's values are from"):  # the source sentence goes with its floating table
            cap += " " + inline(source)
            step = 3
        body.append(table(blocks[i + 1], cap, r"\label{tab:" + num + "}"))
        i += step; continue
    if first.startswith("|"):  # an uncaptioned table stays in the text, unnumbered
        body.append(inline_table(b))
        i += 1; continue
    if first.startswith(">"):
        inner = " ".join(x.lstrip(">").strip() for x in b)
        body.append(r"\begin{center}\fbox{\begin{minipage}{\dimexpr\linewidth-2\fboxsep-2\fboxrule\relax}\small"
                    "\n" + inline(inner) + "\n" r"\end{minipage}}\end{center}")
        i += 1; continue
    if re.match(r"^\s*([-*]|\d+\.)\s", first):
        # A lead-in paragraph may sit on the list's first line only when the block starts with text.
        body.append(item_lines(b)); i += 1; continue
    # A paragraph, possibly followed by list lines in the same block (e.g. "Contributions." then items).
    para, rest = [], []
    for x in b:
        (rest if (rest or re.match(r"^\s*([-*]|\d+\.)\s", x)) else para).append(x)
    text = " ".join(p.strip() for p in para)
    body.append(inline(text))
    if rest:
        body.append(item_lines(rest))
    i += 1

doc = r"""\documentclass[10pt]{article}
\usepackage{tmlr}
\input{math_commands.tex}
\usepackage{float}
\usepackage{hyperref}
\usepackage{url}
\usepackage{graphicx}
\usepackage{array}
\usepackage{longtable}
\usepackage{placeins}
\usepackage{alltt}
\ifdefined\pdfinfoomitdate \pdfinfoomitdate=1 \fi
\ifdefined\pdftrailerid \pdftrailerid{} \fi
\setlength{\LTcapwidth}{\textwidth}

\title{%s}
\author{Anonymous authors}

\begin{document}
\maketitle
\begin{abstract}
%s
\end{abstract}
{\renewcommand{\thefootnote}{}\footnotetext{%s}}

%s

\FloatBarrier
\label{docend}
\end{document}
""" % (title, abstract, ai_note, "\n\n".join(body))
unused = set(CITEKEYS.values()) - USED
if unused:
    raise SystemExit(f"BibTeX keys never cited: {sorted(unused)}")
leak = LEAKS.search(doc)
if leak:
    raise SystemExit(f"identifying text in the anonymous build: {doc[max(0, leak.start() - 60):leak.end() + 20]!r}")
OUT.write_text(doc, encoding="ascii")
print("wrote", OUT, len(doc), "chars")
