"""Emit the IEEE report as Markdown, LaTeX (IEEEtran) and Word from report_content.py.
Outputs (folder CSE437_REPORT_DIR, default D:/CV/work/report/):
  CSE437_P5_IEEE_Report.md / .tex / .docx          full report (figures with dataset images are private)
  public/CSE437_P5_IEEE_Report_public.tex / .docx  same report, private figures replaced by a note
The PDFs are compiled from the .tex files with pdflatex and IEEEtran.cls (see README, "Report").
Needs python-docx:  python build_report.py
"""
import os
import re
import sys
from pathlib import Path

from docx import Document
from docx.enum.section import WD_SECTION
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_BREAK
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Inches, Pt, RGBColor

sys.path.insert(0, str(Path(__file__).parent))
import report_content as C  # noqa: E402

REP = Path(os.environ.get("CSE437_REPORT_DIR", r"D:\CV\work\report"))
FIG, PRIV = REP / "figures", REP / "figures_private"
STEM = "CSE437_P5_IEEE_Report"
ROMAN = ["I", "II", "III", "IV", "V", "VI", "VII", "VIII", "IX", "X"]
INLINE = re.compile(r"(\*\*.+?\*\*|`.+?`|\*.+?\*)")


def segments(text):
    for part in INLINE.split(text):
        if not part:
            continue
        if part.startswith("**"):
            yield part[2:-2], "b"
        elif part.startswith("`"):
            yield part[1:-1], "c"
        elif part.startswith("*") and len(part) > 2:
            yield part[1:-1], "i"
        else:
            yield part, ""


def fig_path(name, private):
    return (PRIV if private else FIG) / name


# =============================================================== Markdown
def build_md():
    out = [f"# {C.TITLE}", "", "  \n".join(f"**{a}**, {d}, {u}" for a, d, u in C.AUTHORS), "",
           f"***Abstract*** — {C.ABSTRACT}", "", f"***Index Terms*** — {C.KEYWORDS}", ""]
    h1 = h2 = tab = fig = 0
    for b in C.BODY:
        if b[0] == "h1":
            h1 += 1; h2 = 0; out += [f"## {ROMAN[h1 - 1]}. {b[1]}", ""]
        elif b[0] == "h2":
            h2 += 1; out += [f"### {chr(64 + h2)}. {b[1]}", ""]
        elif b[0] == "p":
            out += [b[1].replace("\\*", "\\*"), ""]
        elif b[0] == "eq":
            out += [f"$$ {b[2]} $$", ""]
        elif b[0] == "table":
            tab += 1
            _, cap, head, rows, _w, _l = b
            out += [f"**TABLE {ROMAN[tab - 1]}. {cap}**", "", "| " + " | ".join(head) + " |",
                    "|" + "---|" * len(head)] + ["| " + " | ".join(r) + " |" for r in rows] + [""]
        elif b[0] == "fig":
            fig += 1
            name, cap, private = b[1], b[2], b[5]
            rel = ("figures_private/" if private else "figures/") + name
            out += [f"![Fig. {fig}]({rel})", "", f"*Fig. {fig}. {cap}*", ""]
        elif b[0] == "appendix":
            out += [f"## Appendix A: {b[1]}", ""]
    out += ["## References", ""] + [f"[{i}] {r}" for i, r in enumerate(C.REFERENCES, 1)]
    (REP / f"{STEM}.md").write_text("\n".join(out) + "\n", encoding="utf-8")


# =============================================================== LaTeX
def tex_escape(t):
    t = t.replace("\\*", "\x00")
    for a, b in [("\\", r"\textbackslash{}"), ("&", r"\&"), ("%", r"\%"), ("$", r"\$"), ("#", r"\#"), ("_", r"\_"),
                 ("{", r"\{"), ("}", r"\}"), ("~", r"\textasciitilde{}"), ("^", r"\textasciicircum{}")]:
        t = t.replace(a, b)
    t = t.replace(">=", r"$\geq$").replace("<=", r"$\leq$").replace("\x00", "*")
    return t.replace("\"", "''") if False else t


def tex_inline(text):
    parts = []
    for seg, kind in segments(text):
        e = tex_escape(seg)
        if kind == "c":
            e = r"\texttt{" + e.replace(r"\textbackslash{}", r"\textbackslash ") + "}"
        parts.append({"b": r"\textbf{%s}", "i": r"\emph{%s}", "c": "%s", "": "%s"}[kind] % e)
    s = "".join(parts)
    s = re.sub(r"\[(\d+)\]", lambda m: r"\cite{ref%s}" % m.group(1), s)
    s = re.sub(r'"(.+?)"', r"``\1''", s)                      # LaTeX quotes
    return s.replace('"', "''")


def build_tex(public: bool = False):
    L = [r"\documentclass[conference]{IEEEtran}", r"\usepackage{graphicx}", r"\usepackage{amsmath}",
         r"\usepackage[hidelinks]{hyperref}", r"\usepackage{booktabs}", r"\usepackage{array}",
         (r"\graphicspath{{figures/}{../figures/}}" if public else r"\graphicspath{{figures/}{figures_private/}}"),
         r"\begin{document}",
         r"\title{" + C.TITLE + "}", r"\author{"]
    L.append(r" \and ".join(r"\IEEEauthorblockN{%s}\IEEEauthorblockA{%s\\%s}" % (tex_escape(a), d, u)
                             for a, d, u in C.AUTHORS) + "}")
    fig = 0
    L += [r"\maketitle", r"\begin{abstract}", tex_inline(C.ABSTRACT), r"\end{abstract}",
          r"\begin{IEEEkeywords}", tex_escape(C.KEYWORDS), r"\end{IEEEkeywords}", ""]
    for b in C.BODY:
        if b[0] == "h1":
            L += [r"\section{%s}" % b[1]]
        elif b[0] == "h2":
            L += [r"\subsection{%s}" % tex_escape(b[1])]
        elif b[0] == "p":
            L += [tex_inline(b[1]), ""]
        elif b[0] == "eq":
            L += [r"\begin{equation}", b[2], r"\end{equation}"]
        elif b[0] == "table":
            _, cap, head, rows, widths, label = b
            spec = "".join(r">{\raggedright\arraybackslash}p{\dimexpr %.3f\columnwidth-2\tabcolsep\relax}" % w
                           for w in widths)
            L += [r"\begin{table}[!t]", r"\centering", r"\caption{%s}" % tex_escape(cap), r"\label{%s}" % label,
                  r"\footnotesize", r"\begin{tabular}{%s}" % spec, r"\toprule",
                  " & ".join(r"\textbf{%s}" % tex_escape(h) for h in head) + r" \\", r"\midrule"]
            L += [" & ".join(tex_escape(c) for c in r) + r" \\" for r in rows]
            L += [r"\bottomrule", r"\end{tabular}", r"\end{table}", ""]
        elif b[0] == "fig":
            fig += 1
            name, cap, width, wide, private = b[1:6]
            env = "figure*" if wide else "figure"
            w = (r"%.3f\textwidth" % min(1.0, width / 7.16)) if wide else r"\columnwidth"   # IEEEtran text: 7.16 in
            if private and public:
                note = (b[6] if len(b) > 6 else "Fig. {n} is omitted from this public copy.").format(n=fig)
                L += [r"\begin{%s}[!t]" % env, r"\centering", r"\fbox{\parbox{0.9%s}{\footnotesize\emph{%s}}}"
                      % (r"\textwidth" if wide else r"\columnwidth", tex_inline(note)),
                      r"\caption{%s}" % tex_inline(cap), r"\end{%s}" % env, ""]
            else:
                L += [r"\begin{%s}[!t]" % env, r"\centering", r"\includegraphics[width=%s]{%s}" % (w, name),
                      r"\caption{%s}" % tex_inline(cap), r"\end{%s}" % env, ""]
        elif b[0] == "appendix":
            L += [r"\appendices", r"\section{%s}" % tex_escape(b[1])]
    L += [r"\begin{thebibliography}{99}"]
    for i, r in enumerate(C.REFERENCES, 1):
        r2 = tex_inline(r)
        r2 = re.sub(r"(https?://\S+)", lambda m: r"\url{" + m.group(1).replace(r"\_", "_") + "}", r2)
        L += [r"\bibitem{ref%d} %s" % (i, r2)]
    L += [r"\end{thebibliography}", r"\end{document}"]
    out = (REP / "public" / f"{STEM}_public.tex") if public else (REP / f"{STEM}.tex")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(L) + "\n", encoding="utf-8")
    return out


# =============================================================== Word
FONT = "Times New Roman"


def set_cols(section, n, space_in=0.25):
    cols = section._sectPr.find(qn("w:cols"))
    if cols is None:
        cols = OxmlElement("w:cols"); section._sectPr.append(cols)
    cols.set(qn("w:num"), str(n)); cols.set(qn("w:space"), str(int(space_in * 1440)))


def run(p, text, kind="", size=10, color=None):
    r = p.add_run(text)
    r.font.name = FONT if kind != "c" else "Courier New"
    r._element.rPr.rFonts.set(qn("w:eastAsia"), r.font.name)
    r.font.size = Pt(size - (1 if kind == "c" else 0))
    r.bold, r.italic = kind == "b", kind == "i"
    if color:
        r.font.color.rgb = RGBColor.from_string(color)
    return r


def para(doc, text, size=10, align=WD_ALIGN_PARAGRAPH.JUSTIFY, first_indent=0.14, after=2, prefix=None):
    p = doc.add_paragraph()
    pf = p.paragraph_format
    pf.alignment, pf.space_after, pf.space_before, pf.line_spacing = align, Pt(after), Pt(0), 1.0
    if first_indent:
        pf.first_line_indent = Inches(first_indent)
    if prefix:
        run(p, prefix[0], prefix[1], size)
    for seg, kind in segments(text):
        run(p, seg.replace("\\*", "*"), kind, size)
    return p


def shade(cell, hex_fill):
    tcPr = cell._element.get_or_add_tcPr()
    sh = OxmlElement("w:shd"); sh.set(qn("w:val"), "clear"); sh.set(qn("w:color"), "auto"); sh.set(qn("w:fill"), hex_fill)
    tcPr.append(sh)


def borders(table):
    tblPr = table._element.tblPr
    b = OxmlElement("w:tblBorders")
    for edge in ("top", "bottom", "insideH"):
        e = OxmlElement(f"w:{edge}"); e.set(qn("w:val"), "single"); e.set(qn("w:sz"), "4"); e.set(qn("w:color"), "000000")
        b.append(e)
    for edge in ("left", "right", "insideV"):
        e = OxmlElement(f"w:{edge}"); e.set(qn("w:val"), "nil"); b.append(e)
    tblPr.append(b)


def build_docx(public: bool):
    doc = Document()
    st = doc.styles["Normal"]; st.font.name = FONT; st.font.size = Pt(10)
    st.element.rPr.rFonts.set(qn("w:eastAsia"), FONT)
    sec = doc.sections[0]
    sec.page_width, sec.page_height = Inches(8.5), Inches(11)
    sec.left_margin = sec.right_margin = Inches(0.625)
    sec.top_margin, sec.bottom_margin = Inches(0.75), Inches(1.0)
    col_w = (8.5 - 1.25 - 0.25) / 2

    p = para(doc, "", 24, WD_ALIGN_PARAGRAPH.CENTER, 0, 8); run(p, C.TITLE, "", 22)
    t = doc.add_table(rows=1, cols=len(C.AUTHORS)); t.alignment = WD_TABLE_ALIGNMENT.CENTER
    for cell, (a, d, u) in zip(t.rows[0].cells, C.AUTHORS):
        cp = cell.paragraphs[0]; cp.alignment = WD_ALIGN_PARAGRAPH.CENTER
        run(cp, a, "", 11); cp.add_run().add_break(); run(cp, d, "i", 9); cp.add_run().add_break(); run(cp, u, "i", 9)
    para(doc, "", 6, after=4)
    new = doc.add_section(WD_SECTION.CONTINUOUS); set_cols(new, 2)

    para(doc, C.ABSTRACT, 9, first_indent=0.14, after=4, prefix=("Abstract—", "b"))
    para(doc, C.KEYWORDS, 9, first_indent=0.14, after=6, prefix=("Index Terms—", "b"))
    h1 = h2 = tab = fig = 0
    for b in C.BODY:
        kind = b[0]
        if kind == "h1":
            h1 += 1; h2 = 0
            p = para(doc, "", 10, WD_ALIGN_PARAGRAPH.CENTER, 0, 3); p.paragraph_format.space_before = Pt(6)
            p.paragraph_format.keep_with_next = True
            r = run(p, f"{ROMAN[h1 - 1]}. {b[1].upper()}", "", 10); r.font.small_caps = True
        elif kind == "h2":
            h2 += 1
            p = para(doc, "", 10, WD_ALIGN_PARAGRAPH.LEFT, 0, 2); p.paragraph_format.space_before = Pt(3)
            p.paragraph_format.keep_with_next = True
            run(p, f"{chr(64 + h2)}. {b[1]}", "i", 10)
        elif kind == "p":
            para(doc, b[1])
        elif kind == "eq":
            p = para(doc, "", 10, WD_ALIGN_PARAGRAPH.CENTER, 0, 3)
            run(p, b[1], "i", 10); run(p, "\t(1)", "", 10)
        elif kind == "table":
            tab += 1
            _, cap, head, rows, widths, _l = b
            p = para(doc, "", 8, WD_ALIGN_PARAGRAPH.CENTER, 0, 1); p.paragraph_format.space_before = Pt(4)
            p.paragraph_format.keep_with_next = True
            r = run(p, f"TABLE {ROMAN[tab - 1]}", "", 8); r.font.small_caps = True
            p.add_run().add_break(); r = run(p, cap.upper(), "", 7); r.font.small_caps = True
            table = doc.add_table(rows=1 + len(rows), cols=len(head)); table.alignment = WD_TABLE_ALIGNMENT.CENTER
            table.autofit = False; borders(table)
            for j, wj in enumerate(widths):                # grid widths too, so LibreOffice / Google Docs agree with Word
                table.columns[j].width = Inches(col_w * wj)
            for i, row in enumerate([head] + rows):
                for j, val in enumerate(row):
                    cell = table.cell(i, j); cell.width = Inches(col_w * widths[j])
                    cp = cell.paragraphs[0]; cp.paragraph_format.space_after = Pt(0)
                    cp.alignment = WD_ALIGN_PARAGRAPH.LEFT if j == 0 else WD_ALIGN_PARAGRAPH.CENTER
                    rr = run(cp, val, "b" if i == 0 else "", 7.5)
                    if i == 0:
                        shade(cell, "F0EFEC")
                    if val in ("MISS", "not measured on T4"):
                        rr.bold = True
            para(doc, "", 4, after=2)
        elif kind == "appendix":
            p = para(doc, "", 10, WD_ALIGN_PARAGRAPH.CENTER, 0, 3); p.paragraph_format.space_before = Pt(6)
            p.paragraph_format.keep_with_next = True
            r = run(p, f"APPENDIX A. {b[1].upper()}", "", 10); r.font.small_caps = True
        elif kind == "fig":
            fig += 1
            name, cap, width, wide, private = b[1:6]
            if wide:
                s1 = doc.add_section(WD_SECTION.CONTINUOUS); set_cols(s1, 1)
            p = para(doc, "", 10, WD_ALIGN_PARAGRAPH.CENTER, 0, 1); p.paragraph_format.keep_with_next = True
            if private and public:
                note = (b[6] if len(b) > 6 else "Fig. {n} is omitted from this public copy.").format(n=fig)
                run(p, f"[{note}]", "i", 8.5)
            else:
                p.add_run().add_picture(str(fig_path(name, private)), width=Inches(width if wide else col_w))
            cp = para(doc, "", 8, WD_ALIGN_PARAGRAPH.JUSTIFY if wide else WD_ALIGN_PARAGRAPH.LEFT, 0, 5)
            run(cp, f"Fig. {fig}. ", "", 8); run(cp, cap, "", 8)
            if wide:
                s2 = doc.add_section(WD_SECTION.CONTINUOUS); set_cols(s2, 2)
    p = para(doc, "", 10, WD_ALIGN_PARAGRAPH.CENTER, 0, 3); p.paragraph_format.space_before = Pt(6)
    r = run(p, "REFERENCES", "", 10); r.font.small_caps = True
    for i, ref in enumerate(C.REFERENCES, 1):
        rp = para(doc, ref, 8, WD_ALIGN_PARAGRAPH.LEFT, 0, 1, prefix=(f"[{i}] ", ""))
        rp.paragraph_format.left_indent = Inches(0.25); rp.paragraph_format.first_line_indent = Inches(-0.25)
    out = (REP / "public" / f"{STEM}_public.docx") if public else (REP / f"{STEM}.docx")
    out.parent.mkdir(parents=True, exist_ok=True)
    doc.save(out)
    return out


if __name__ == "__main__":
    build_md()
    print(build_tex(False)); print(build_tex(True))
    print(build_docx(False)); print(build_docx(True))
    print(REP / f"{STEM}.md")
