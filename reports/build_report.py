"""Combine the report sections and render an APA 7-style PDF.

Usage (from the repository root):

    pip install markdown
    python reports/build_report.py

Writes reports/final_report.md (all sections in one file) and
reports/final_report.pdf (rendered with headless Google Chrome).
"""

import re
import subprocess
import sys
import tempfile
from pathlib import Path

import markdown

REPORTS = Path(__file__).resolve().parent
DRAFT = REPORTS / "final"  # trimmed sections; full drafts are in draft/
ROOT = REPORTS.parent
CHROME = "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"

# Section files in report order. The appendix follows the references.
SECTIONS = [
    "00_title_abstract.md",
    "01_introduction.md",
    "02_related_work.md",
    "03_data.md",
    "04_methods.md",
    "05_results.md",
    "06_discussion.md",
    "07_conclusion.md",
    "08_references.md",
    "09_appendix_contributions.md",
]

# Sections that start on a new page (APA 7).
NEW_PAGE = {"01_introduction.md", "08_references.md",
            "09_appendix_contributions.md"}

CSS = """
@page {
  size: letter;
  margin: 1in;
  @top-left { content: "LOW-COST HUMAN ACTIVITY RECOGNITION";
              font: 12pt "Times New Roman"; }
  @top-right { content: counter(page); font: 12pt "Times New Roman"; }
}
body { font: 12pt/2 "Times New Roman", Times, serif; color: #000; }
p { margin: 0; text-indent: 0.5in; }
h1, h2, h3 { font-size: 12pt; margin: 0; line-height: 2; }
h1 { text-align: center; font-weight: bold; }
h2 { text-align: left; font-weight: bold; }
h3 { text-align: left; font-weight: bold; font-style: italic; }
ul, ol { margin: 0; padding-left: 0.5in; }
li p { text-indent: 0; }
.page-break { break-before: page; }
.title-page { text-align: center; padding-top: 2in; }
.title-page p { text-indent: 0; }
.title-page h1 { margin-bottom: 1em; }
.abstract p, .appendix p { text-indent: 0; }
.appendix p { break-after: avoid; }
.abstract h2 { text-align: center; }
.no-indent, .caption p { text-indent: 0; }
.caption { break-after: avoid; }
p.figure { text-indent: 0; text-align: center; break-inside: avoid; }
img { max-width: 100%; max-height: 2.8in; }
table { border-collapse: collapse; width: 100%; font-size: 11pt;
        line-height: 1.3; margin: 0.5em 0; break-inside: avoid; }
thead th { border-top: 1px solid #000; border-bottom: 1px solid #000; }
tbody tr:last-child td { border-bottom: 1px solid #000; }
th, td { padding: 4px 6px; text-align: left; vertical-align: top; }
code { font-family: "Times New Roman", serif; }
.references p { padding-left: 0.5in; text-indent: -0.5in; }
"""


def strip_comments(text):
    return re.sub(r"<!--.*?-->\s*", "", text, flags=re.S)


def fix_figure_paths(text, prefix):
    return text.replace("../../figures/", prefix)


def title_of(md_text):
    match = re.search(r"^# (.+)$", md_text, flags=re.M)
    return match.group(1).strip()


def combined_markdown():
    """All sections in one Markdown file, figure paths relative to reports/."""
    parts = []
    for name in SECTIONS:
        text = strip_comments((DRAFT / name).read_text())
        parts.append(fix_figure_paths(text, "../figures/").strip())
    return "\n\n".join(parts) + "\n"


def to_html(text):
    return markdown.markdown(text, extensions=["tables"])


def mark_captions(html):
    """Keep 'Table N'/'Figure N' labels with their titles, no indent."""
    html = re.sub(r"<p><strong>(Table|Figure) (\d+)</strong></p>",
                  r'<p class="no-indent caption"><strong>\1 \2</strong></p>',
                  html)
    html = re.sub(r"(<p class=\"no-indent caption\">.*?</p>\s*)<p><em>",
                  r'\1<p class="no-indent caption"><em>', html)
    html = re.sub(r"<p>(<img [^>]*>)</p>", r'<p class="figure">\1</p>',
                  html)
    return html.replace("<p><em>Note.</em>",
                        '<p class="no-indent"><em>Note.</em>')


def build_html():
    figures = (ROOT / "figures").as_uri() + "/"
    body = []
    paper_title = None
    for name in SECTIONS:
        text = fix_figure_paths(strip_comments((DRAFT / name).read_text()),
                                figures)
        if name == "00_title_abstract.md":
            paper_title = title_of(text)
            title_md, abstract_md = text.split("## Abstract", 1)
            body.append('<div class="title-page">' + to_html(title_md)
                        + "</div>")
            body.append('<div class="page-break abstract">'
                        + to_html("## Abstract" + abstract_md) + "</div>")
            continue
        if name == "01_introduction.md":
            # APA 7: the introduction is headed by the paper title.
            text = text.replace("# Introduction", "# " + paper_title, 1)
        html = mark_captions(to_html(text))
        classes = []
        if name in NEW_PAGE:
            classes.append("page-break")
        if name == "08_references.md":
            classes.append("references")
        if name == "09_appendix_contributions.md":
            classes.append("appendix")
        body.append(f'<div class="{" ".join(classes)}">{html}</div>')
    return ("<!DOCTYPE html><html><head><meta charset='utf-8'>"
            f"<title>{paper_title}</title><style>{CSS}</style></head>"
            f"<body>{''.join(body)}</body></html>")


def main():
    (REPORTS / "final_report.md").write_text(combined_markdown())
    with tempfile.TemporaryDirectory() as tmp:
        html_path = Path(tmp) / "final_report.html"
        html_path.write_text(build_html())
        pdf_path = REPORTS / "final_report.pdf"
        subprocess.run(
            [CHROME, "--headless", "--disable-gpu", "--no-pdf-header-footer",
             "--allow-file-access-from-files",
             f"--print-to-pdf={pdf_path}", html_path.as_uri()],
            check=True, capture_output=True)
    print("Wrote", REPORTS / "final_report.md")
    print("Wrote", pdf_path)


if __name__ == "__main__":
    sys.exit(main())
