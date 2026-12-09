#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Build a paper-style preview PDF for docs/115 from its Markdown.
No LaTeX on this machine, so: Markdown -> styled HTML -> headless Chrome print-to-pdf.
This is a *preview for layout checking* only; main.tex is the arXiv source of record."""
import re, html, sys, os
from pathlib import Path
from urllib.parse import quote

ROOT = Path(r"D:\Pi")
MD   = ROOT / "docs" / "115_论文定稿_v4_arXiv.md"
OUT_HTML = ROOT / "docs" / "arxiv" / "_preview.html"
OUT_PDF  = ROOT / "docs" / "arxiv" / "Pi_paper_v4_preview.pdf"

def resolve_img(src: str) -> str:
    # md paths are relative to docs/ (115 lives there)
    if src.startswith("http"):
        return src
    p = (ROOT / "docs" / src).resolve()
    return "file:///" + quote(str(p).replace("\\", "/"))

def inline(txt: str) -> str:
    # protect inline code
    codes = []
    def _code(m):
        codes.append("<code>" + html.escape(m.group(1)) + "</code>")
        return f"\x00{len(codes)-1}\x00"
    txt = re.sub(r"`([^`]+)`", _code, txt)
    # links [t](u)
    def _link(m):
        return f'<a href="{html.escape(m.group(2))}">{inline(m.group(1))}</a>'
    txt = re.sub(r"\[([^\]]+)\]\(([^)]+)\)", _link, txt)
    # bold, italic
    txt = re.sub(r"\*\*([^*]+)\*\*", r"<strong>\1</strong>", txt)
    txt = re.sub(r"(?<!\*)\*([^*]+)\*(?!\*)", r"<em>\1</em>", txt)
    # restore code
    txt = re.sub(r"\x00(\d+)\x00", lambda m: codes[int(m.group(1))], txt)
    return txt

def convert(md: str) -> str:
    lines = md.split("\n")
    out, i, n = [], 0, len(lines)
    while i < n:
        ln = lines[i]
        # fenced code
        if ln.strip().startswith("```"):
            i += 1; buf = []
            while i < n and not lines[i].strip().startswith("```"):
                buf.append(html.escape(lines[i])); i += 1
            i += 1
            out.append("<pre><code>" + "\n".join(buf) + "</code></pre>")
            continue
        # headings
        m = re.match(r"^(#{1,6})\s+(.*)$", ln)
        if m:
            lvl = len(m.group(1)); out.append(f"<h{lvl}>{inline(m.group(2))}</h{lvl}>"); i += 1; continue
        # hr
        if re.match(r"^\s*---+\s*$", ln):
            out.append("<hr/>"); i += 1; continue
        # blockquote
        if ln.strip().startswith(">"):
            buf = []
            while i < n and lines[i].strip().startswith(">"):
                buf.append(inline(lines[i].strip().lstrip(">").strip())); i += 1
            out.append("<blockquote>" + "<br/>".join(buf) + "</blockquote>"); continue
        # image-only line
        m = re.match(r"^\s*!\[([^\]]*)\]\(([^)]+)\)\s*$", ln)
        if m:
            out.append(f'<figure><img src="{resolve_img(m.group(2))}"/><figcaption>{inline(m.group(1))}</figcaption></figure>')
            i += 1; continue
        # table
        if ln.strip().startswith("|") and i+1 < n and re.match(r"^\s*\|[\s:\-|]+\|\s*$", lines[i+1]):
            header = [c.strip() for c in ln.strip().strip("|").split("|")]
            i += 2; rows = []
            while i < n and lines[i].strip().startswith("|"):
                rows.append([c.strip() for c in lines[i].strip().strip("|").split("|")]); i += 1
            th = "".join(f"<th>{inline(c)}</th>" for c in header)
            body = "".join("<tr>" + "".join(f"<td>{inline(c)}</td>" for c in r) + "</tr>" for r in rows)
            out.append(f"<table><thead><tr>{th}</tr></thead><tbody>{body}</tbody></table>")
            continue
        # unordered list
        if re.match(r"^\s*[-*]\s+", ln):
            items = []
            while i < n and re.match(r"^\s*[-*]\s+", lines[i]):
                items.append(inline(re.sub(r"^\s*[-*]\s+", "", lines[i]))); i += 1
            out.append("<ul>" + "".join(f"<li>{x}</li>" for x in items) + "</ul>"); continue
        # ordered list
        if re.match(r"^\s*\d+\.\s+", ln):
            items = []
            while i < n and re.match(r"^\s*\d+\.\s+", lines[i]):
                items.append(inline(re.sub(r"^\s*\d+\.\s+", "", lines[i]))); i += 1
            out.append("<ol>" + "".join(f"<li>{x}</li>" for x in items) + "</ol>"); continue
        # blank
        if ln.strip() == "":
            i += 1; continue
        # paragraph (gather consecutive non-special lines)
        buf = [ln]
        i += 1
        while i < n and lines[i].strip() != "" and not re.match(r"^(#{1,6}\s|\s*[-*]\s|\s*\d+\.\s|>|\||```|---)", lines[i]):
            buf.append(lines[i]); i += 1
        out.append("<p>" + inline(" ".join(x.strip() for x in buf)) + "</p>")
    return "\n".join(out)

CSS = """
@page { size: A4; margin: 18mm 16mm 18mm 16mm; }
body { font-family: 'Times New Roman', 'Georgia', serif; font-size: 10.6pt; line-height: 1.5; color:#111; }
h1 { font-size: 18pt; text-align:center; margin:0.2em 0 0.1em; border-bottom:2px solid #333; padding-bottom:8px;}
h2 { font-size: 13pt; margin-top:1.3em; border-bottom:1px solid #bbb; padding-bottom:3px;}
h3 { font-size: 11.3pt; margin-top:1.0em; }
h4,h5,h6 { font-size: 10.8pt; }
p { text-align: justify; margin: 0.45em 0; }
table { border-collapse: collapse; width: 100%; margin: 0.7em 0; font-size: 9pt; page-break-inside: avoid;}
th, td { border: 1px solid #999; padding: 3px 6px; text-align: left; }
th { background:#eee; }
figure { text-align:center; margin: 1em 0; page-break-inside: avoid;}
figure img { max-width: 92%; max-height: 130mm; height:auto; }
figcaption { font-size: 9pt; color:#333; margin-top:4px; text-align:left;}
blockquote { border-left:3px solid #888; margin:0.6em 0; padding:0.3em 1em; background:#f7f7f7; color:#333; font-size:9.6pt;}
code { font-family: 'Consolas', monospace; background:#f0f0f0; padding:1px 3px; font-size:9pt;}
pre { background:#f4f4f4; padding:8px; overflow-x:auto; font-size:8.6pt; border:1px solid #ddd;}
pre code { background:none; }
hr { border:none; border-top:1px solid #ccc; margin:1em 0;}
ul,ol { margin:0.4em 0 0.4em 1.2em;}
li { margin:0.15em 0;}
a { color:#1557b0; text-decoration:none;}
"""

def main():
    md = MD.read_text(encoding="utf-8")
    # Strip the internal Chinese delivery note (everything before the paper) and the
    # literal "# Title" marker, so the preview reads like a real preprint.
    idx = md.find("\n# Title\n")
    if idx != -1:
        md = md[idx:]
    md = md.replace("# Title\n", "")
    md = md.replace(
        "**What Makes an Image Representation Compositional? A Controlled Study with Honest Negatives, a Resolution-to-Factorization Story, and a Real-Domain Floor Probe**",
        "# What Makes an Image Representation Compositional?\n\n### A Controlled Study with Honest Negatives, a Resolution-to-Factorization Story, and a Real-Domain Floor Probe",
    )
    body = convert(md)
    doc = f"<!doctype html><html><head><meta charset='utf-8'><style>{CSS}</style></head><body>{body}</body></html>"
    OUT_HTML.write_text(doc, encoding="utf-8")
    print("HTML written:", OUT_HTML)

if __name__ == "__main__":
    main()
