"""Build docs/SkySentinel_Report.pdf from docs/REPORT.md.

    pip install -r requirements-dev.txt
    python scripts/build_report_pdf.py

Handles only the markdown the report uses: headings, paragraphs, lists, tables,
images and block quotes.
"""
import re
from pathlib import Path

from fpdf import FPDF
from fpdf.fonts import FontFace
from PIL import Image

DOCS = Path(__file__).resolve().parent.parent / "docs"
OUTPUT = DOCS / "SkySentinel_Report.pdf"
# the built-in PDF fonts only cover Latin-1
SUBSTITUTES = {"≥": ">=", "≤": "<=", "→": "->", "…": "...", "–": "-", "—": "-",
               "“": '"', "”": '"', "‘": "'", "’": "'"}
INK, BLUE, MUTED, WARN = (15, 23, 42), (3, 105, 161), (100, 116, 139), (154, 52, 18)
LINE = 5.0


class Report(FPDF):
    def footer(self) -> None:
        self.set_y(-12)
        self.set_font("Helvetica", size=8)
        self.set_text_color(*MUTED)
        self.cell(0, 8, f"SkySentinel project report  ·  page {self.page_no()}", align="C")


def inline(text: str) -> str:
    """Markdown inline syntax -> fpdf2's (italics are __x__; code ticks are dropped)."""
    text = text.replace("`", "")
    return re.sub(r"(?<![*\w])\*(?!\*)(.+?)(?<!\*)\*(?![*\w])", r"__\1__", text)


def write(pdf: Report, text: str, size: float = 10, color=INK, style: str = "",
          height: float = LINE, indent: float = 0) -> None:
    pdf.set_font("Helvetica", style, size)
    pdf.set_text_color(*color)
    pdf.set_x(pdf.l_margin + indent)
    pdf.multi_cell(pdf.epw - indent, height, inline(text), markdown=True,
                   new_x="LMARGIN", new_y="NEXT")


def room_for(pdf: Report, millimetres: float) -> None:
    if pdf.get_y() + millimetres > pdf.page_break_trigger:
        pdf.add_page()


def table(pdf: Report, lines: list[str]) -> None:
    rows = [[cell.strip() for cell in line.strip().strip("|").split("|")]
            for line in lines if not re.fullmatch(r"[|\-: ]+", line.strip())]
    widths = [min(max(max(len(row[i]) for row in rows), 12), 55) for i in range(len(rows[0]))]
    pdf.set_font("Helvetica", size=8.8)
    pdf.set_text_color(*INK)
    pdf.set_draw_color(203, 213, 225)
    with pdf.table(col_widths=tuple(widths), text_align="LEFT", markdown=True, line_height=4.4,
                   padding=1.3, borders_layout="HORIZONTAL_LINES",
                   headings_style=FontFace(emphasis="BOLD", fill_color=(241, 245, 249))) as out:
        for row in rows:
            cells = out.row()
            for cell in row:
                cells.cell(inline(cell))
    pdf.ln(3)


def picture(pdf: Report, caption: str, source: str) -> None:
    path = DOCS / source
    width = pdf.epw if path.suffix == ".png" else pdf.epw * .72  # diagram full, screenshots inset
    with Image.open(path) as image:
        height = width * image.height / image.width
    room_for(pdf, height + 8)
    pdf.image(str(path), x=pdf.l_margin + (pdf.epw - width) / 2, w=width)
    pdf.set_font("Helvetica", "I", 8)
    pdf.set_text_color(*MUTED)
    pdf.cell(0, 6, caption, align="C", new_x="LMARGIN", new_y="NEXT")
    pdf.ln(2)


def build() -> Path:
    text = (DOCS / "REPORT.md").read_text(encoding="utf-8")
    for original, substitute in SUBSTITUTES.items():
        text = text.replace(original, substitute)
    text = text.encode("latin-1", "replace").decode("latin-1")

    pdf = Report(format="A4")
    pdf.set_margins(17, 15, 17)
    pdf.set_auto_page_break(True, margin=17)
    pdf.add_page()
    for block in re.split(r"\n\s*\n", text.strip()):
        lines = block.split("\n")
        joined = " ".join(line.strip() for line in lines)
        if block.startswith("# "):
            write(pdf, joined[2:], 18, style="B", height=8)
            pdf.ln(1)
        elif block.startswith("## "):
            room_for(pdf, 35)
            pdf.ln(3)
            write(pdf, joined[3:], 13, BLUE, "B", 7)
            pdf.ln(1)
        elif block.startswith("### "):
            room_for(pdf, 30)
            pdf.ln(1)
            write(pdf, joined[4:], 10.5, style="B", height=6)
        elif image := re.fullmatch(r"!\[(.*?)\]\((.*?)\)", joined):
            picture(pdf, image[1], image[2])
        elif block.startswith("|"):
            table(pdf, lines)
        elif block.startswith(">"):
            write(pdf, " ".join(line.lstrip("> ") for line in lines), color=WARN, indent=4)
            pdf.ln(2)
        elif re.match(r"(- |\d+\. )", block):
            for item in re.split(r"\n(?=- |\d+\. )", block):
                marker, body = item.split(" ", 1)
                pdf.set_font("Helvetica", "B", 10)
                pdf.set_text_color(*BLUE)
                room_for(pdf, LINE * 2)
                pdf.set_x(pdf.l_margin + 1)
                pdf.cell(6, LINE, "·" if marker == "-" else marker)
                write(pdf, " ".join(part.strip() for part in body.split("\n")), indent=7)
                pdf.ln(.6)
            pdf.ln(1.5)
        else:
            if joined.startswith("**") and joined.endswith(("**", ":**")):
                room_for(pdf, 28)  # keep a lead-in with what follows it
            write(pdf, joined)
            pdf.ln(2.2)
    pdf.output(str(OUTPUT))
    return OUTPUT


if __name__ == "__main__":
    print(f"Wrote {build()}")
