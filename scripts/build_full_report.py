#!/usr/bin/env python3
"""Build the polished Word deliverable for the experimentation portfolio project."""

from __future__ import annotations

import csv
import json
import math
import textwrap
from collections.abc import Iterable, Sequence
from datetime import date
from pathlib import Path
from typing import Any

from docx import Document
from docx.enum.table import WD_CELL_VERTICAL_ALIGNMENT, WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Inches, Pt, RGBColor
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
DASHBOARD_DIR = ROOT / "data" / "dashboard"
ASSET_DIR = ROOT / "reports" / "generated" / "report_assets"
OUTPUT_PATH = ROOT / "reports" / "Ecommerce_Experimentation_Full_Report.docx"

def first_existing_path(*candidates: str) -> Path:
    for candidate in candidates:
        path = Path(candidate)
        if path.exists():
            return path
    raise FileNotFoundError(f"None of the required fonts were found: {candidates}")


FONT_REGULAR = first_existing_path(
    "/System/Library/Fonts/Supplemental/Arial.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
)
FONT_BOLD = first_existing_path(
    "/System/Library/Fonts/Supplemental/Arial Bold.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
)

NAVY = "203748"
BLUE = "2E74B5"
DARK_BLUE = "1F4D78"
TEAL = "138C8C"
TEAL_LIGHT = "E6F3F2"
INK = "1F2937"
MUTED = "5F6B7A"
LIGHT_GRAY = "F2F4F7"
GRID = "D8DEE7"
GOLD = "A56B00"
GOLD_LIGHT = "FFF4D6"
RED = "A52A2A"
RED_LIGHT = "FBEAEA"
WHITE = "FFFFFF"

PAGE_WIDTH_DXA = 9360
TABLE_INDENT_DXA = 120
CELL_TOP_BOTTOM_DXA = 80
CELL_LEFT_RIGHT_DXA = 120


def read_csv(name: str) -> list[dict[str, str]]:
    with (DASHBOARD_DIR / name).open(newline="", encoding="utf-8") as file:
        return list(csv.DictReader(file))


def read_json(name: str) -> dict[str, Any]:
    with (DASHBOARD_DIR / name).open(encoding="utf-8") as file:
        return json.load(file)


def as_float(row: dict[str, str], key: str) -> float:
    value = row.get(key, "")
    return float(value) if value not in ("", None) else math.nan


def find_row(rows: Iterable[dict[str, str]], **filters: str) -> dict[str, str]:
    for row in rows:
        if all(row.get(key) == value for key, value in filters.items()):
            return row
    raise KeyError(f"No row matched {filters}")


def pct(value: float, digits: int = 2, signed: bool = False) -> str:
    prefix = "+" if signed and value > 0 else ""
    return f"{prefix}{value * 100:.{digits}f}%"


def pp(value: float, digits: int = 2, signed: bool = False) -> str:
    prefix = "+" if signed and value > 0 else ""
    return f"{prefix}{value * 100:.{digits}f} pp"


def num(value: float, digits: int = 2, signed: bool = False) -> str:
    prefix = "+" if signed and value > 0 else ""
    return f"{prefix}{value:,.{digits}f}"


def p_value(value: float) -> str:
    if value < 0.001:
        return "<0.001"
    return f"{value:.3f}"


def hex_rgb(value: str) -> RGBColor:
    return RGBColor.from_string(value)


def set_run_font(
    run: Any,
    *,
    name: str = "Calibri",
    size: float | None = None,
    color: str | None = None,
    bold: bool | None = None,
    italic: bool | None = None,
) -> None:
    run.font.name = name
    run._element.get_or_add_rPr().rFonts.set(qn("w:ascii"), name)
    run._element.get_or_add_rPr().rFonts.set(qn("w:hAnsi"), name)
    if size is not None:
        run.font.size = Pt(size)
    if color is not None:
        run.font.color.rgb = hex_rgb(color)
    if bold is not None:
        run.bold = bold
    if italic is not None:
        run.italic = italic


def set_cell_shading(cell: Any, fill: str) -> None:
    tc_pr = cell._tc.get_or_add_tcPr()
    shd = tc_pr.find(qn("w:shd"))
    if shd is None:
        shd = OxmlElement("w:shd")
        tc_pr.append(shd)
    shd.set(qn("w:fill"), fill)


def set_cell_margins(cell: Any) -> None:
    tc_pr = cell._tc.get_or_add_tcPr()
    tc_mar = tc_pr.first_child_found_in("w:tcMar")
    if tc_mar is None:
        tc_mar = OxmlElement("w:tcMar")
        tc_pr.append(tc_mar)
    for side, value in (
        ("top", CELL_TOP_BOTTOM_DXA),
        ("bottom", CELL_TOP_BOTTOM_DXA),
        ("start", CELL_LEFT_RIGHT_DXA),
        ("end", CELL_LEFT_RIGHT_DXA),
    ):
        tag = tc_mar.find(qn(f"w:{side}"))
        if tag is None:
            tag = OxmlElement(f"w:{side}")
            tc_mar.append(tag)
        tag.set(qn("w:w"), str(value))
        tag.set(qn("w:type"), "dxa")


def set_cell_width(cell: Any, width: int) -> None:
    tc_pr = cell._tc.get_or_add_tcPr()
    tc_w = tc_pr.find(qn("w:tcW"))
    if tc_w is None:
        tc_w = OxmlElement("w:tcW")
        tc_pr.append(tc_w)
    tc_w.set(qn("w:w"), str(width))
    tc_w.set(qn("w:type"), "dxa")


def set_table_borders(table: Any, color: str = GRID, size: int = 6) -> None:
    tbl_pr = table._tbl.tblPr
    borders = tbl_pr.find(qn("w:tblBorders"))
    if borders is None:
        borders = OxmlElement("w:tblBorders")
        tbl_pr.append(borders)
    for edge in ("top", "left", "bottom", "right", "insideH", "insideV"):
        element = borders.find(qn(f"w:{edge}"))
        if element is None:
            element = OxmlElement(f"w:{edge}")
            borders.append(element)
        element.set(qn("w:val"), "single")
        element.set(qn("w:sz"), str(size))
        element.set(qn("w:space"), "0")
        element.set(qn("w:color"), color)


def set_table_geometry(table: Any, widths: Sequence[int]) -> None:
    if sum(widths) != PAGE_WIDTH_DXA:
        raise ValueError(f"Table widths must sum to {PAGE_WIDTH_DXA}, got {sum(widths)}")
    table.autofit = False
    table.alignment = WD_TABLE_ALIGNMENT.LEFT
    tbl_pr = table._tbl.tblPr

    tbl_w = tbl_pr.find(qn("w:tblW"))
    if tbl_w is None:
        tbl_w = OxmlElement("w:tblW")
        tbl_pr.append(tbl_w)
    tbl_w.set(qn("w:w"), str(PAGE_WIDTH_DXA))
    tbl_w.set(qn("w:type"), "dxa")

    tbl_ind = tbl_pr.find(qn("w:tblInd"))
    if tbl_ind is None:
        tbl_ind = OxmlElement("w:tblInd")
        tbl_pr.append(tbl_ind)
    tbl_ind.set(qn("w:w"), str(TABLE_INDENT_DXA))
    tbl_ind.set(qn("w:type"), "dxa")

    layout = tbl_pr.find(qn("w:tblLayout"))
    if layout is None:
        layout = OxmlElement("w:tblLayout")
        tbl_pr.append(layout)
    layout.set(qn("w:type"), "fixed")

    grid = table._tbl.tblGrid
    for child in list(grid):
        grid.remove(child)
    for width in widths:
        col = OxmlElement("w:gridCol")
        col.set(qn("w:w"), str(width))
        grid.append(col)

    for row in table.rows:
        for cell, width in zip(row.cells, widths, strict=True):
            set_cell_width(cell, width)
            set_cell_margins(cell)
            cell.vertical_alignment = WD_CELL_VERTICAL_ALIGNMENT.CENTER


def repeat_table_header(row: Any) -> None:
    tr_pr = row._tr.get_or_add_trPr()
    header = OxmlElement("w:tblHeader")
    header.set(qn("w:val"), "true")
    tr_pr.append(header)


def prevent_row_split(row: Any) -> None:
    tr_pr = row._tr.get_or_add_trPr()
    cant_split = OxmlElement("w:cantSplit")
    cant_split.set(qn("w:val"), "true")
    tr_pr.append(cant_split)


def set_keep_with_next(paragraph: Any) -> None:
    paragraph.paragraph_format.keep_with_next = True


def set_keep_together(paragraph: Any) -> None:
    paragraph.paragraph_format.keep_together = True


def add_numbering_definition(doc: Document, *, numbered: bool) -> int:
    numbering = doc.part.numbering_part.element
    abstract_ids = [
        int(item.get(qn("w:abstractNumId")))
        for item in numbering.findall(qn("w:abstractNum"))
    ]
    num_ids = [int(item.get(qn("w:numId"))) for item in numbering.findall(qn("w:num"))]
    abstract_id = max(abstract_ids, default=0) + 1
    num_id = max(num_ids, default=0) + 1

    abstract = OxmlElement("w:abstractNum")
    abstract.set(qn("w:abstractNumId"), str(abstract_id))
    multi = OxmlElement("w:multiLevelType")
    multi.set(qn("w:val"), "singleLevel")
    abstract.append(multi)
    level = OxmlElement("w:lvl")
    level.set(qn("w:ilvl"), "0")
    start = OxmlElement("w:start")
    start.set(qn("w:val"), "1")
    level.append(start)
    num_fmt = OxmlElement("w:numFmt")
    num_fmt.set(qn("w:val"), "decimal" if numbered else "bullet")
    level.append(num_fmt)
    level_text = OxmlElement("w:lvlText")
    level_text.set(qn("w:val"), "%1." if numbered else "•")
    level.append(level_text)
    level_jc = OxmlElement("w:lvlJc")
    level_jc.set(qn("w:val"), "left")
    level.append(level_jc)
    p_pr = OxmlElement("w:pPr")
    tabs = OxmlElement("w:tabs")
    tab = OxmlElement("w:tab")
    tab.set(qn("w:val"), "num")
    tab.set(qn("w:pos"), "720")
    tabs.append(tab)
    p_pr.append(tabs)
    indent = OxmlElement("w:ind")
    indent.set(qn("w:left"), "720")
    indent.set(qn("w:hanging"), "360")
    p_pr.append(indent)
    spacing = OxmlElement("w:spacing")
    spacing.set(qn("w:after"), "160")
    spacing.set(qn("w:line"), "280")
    spacing.set(qn("w:lineRule"), "auto")
    p_pr.append(spacing)
    level.append(p_pr)
    abstract.append(level)
    numbering.append(abstract)

    num_el = OxmlElement("w:num")
    num_el.set(qn("w:numId"), str(num_id))
    abstract_ref = OxmlElement("w:abstractNumId")
    abstract_ref.set(qn("w:val"), str(abstract_id))
    num_el.append(abstract_ref)
    numbering.append(num_el)
    return num_id


def apply_numbering(paragraph: Any, num_id: int) -> None:
    p_pr = paragraph._p.get_or_add_pPr()
    num_pr = p_pr.find(qn("w:numPr"))
    if num_pr is None:
        num_pr = OxmlElement("w:numPr")
        p_pr.append(num_pr)
    ilvl = OxmlElement("w:ilvl")
    ilvl.set(qn("w:val"), "0")
    num_id_el = OxmlElement("w:numId")
    num_id_el.set(qn("w:val"), str(num_id))
    num_pr.append(ilvl)
    num_pr.append(num_id_el)


def add_bullet(doc: Document, bullet_num_id: int, lead: str, text: str) -> Any:
    paragraph = doc.add_paragraph()
    apply_numbering(paragraph, bullet_num_id)
    lead_run = paragraph.add_run(lead)
    set_run_font(lead_run, bold=True, color=INK)
    body_run = paragraph.add_run(text)
    set_run_font(body_run, color=INK)
    return paragraph


def add_numbered(doc: Document, decimal_num_id: int, lead: str, text: str) -> Any:
    paragraph = doc.add_paragraph()
    apply_numbering(paragraph, decimal_num_id)
    lead_run = paragraph.add_run(lead)
    set_run_font(lead_run, bold=True, color=INK)
    body_run = paragraph.add_run(text)
    set_run_font(body_run, color=INK)
    return paragraph


def add_callout(
    doc: Document,
    label: str,
    text: str,
    *,
    fill: str = TEAL_LIGHT,
    accent: str = TEAL,
) -> Any:
    paragraph = doc.add_paragraph()
    paragraph.paragraph_format.left_indent = Pt(9)
    paragraph.paragraph_format.right_indent = Pt(9)
    paragraph.paragraph_format.space_before = Pt(6)
    paragraph.paragraph_format.space_after = Pt(10)
    paragraph.paragraph_format.line_spacing = 1.1
    p_pr = paragraph._p.get_or_add_pPr()
    shd = OxmlElement("w:shd")
    shd.set(qn("w:fill"), fill)
    p_pr.append(shd)
    borders = OxmlElement("w:pBdr")
    left = OxmlElement("w:left")
    left.set(qn("w:val"), "single")
    left.set(qn("w:sz"), "18")
    left.set(qn("w:space"), "8")
    left.set(qn("w:color"), accent)
    borders.append(left)
    p_pr.append(borders)
    label_run = paragraph.add_run(f"{label}  ")
    set_run_font(label_run, bold=True, color=accent)
    text_run = paragraph.add_run(text)
    set_run_font(text_run, color=INK)
    set_keep_together(paragraph)
    return paragraph


def add_caption(doc: Document, text: str) -> Any:
    paragraph = doc.add_paragraph()
    paragraph.paragraph_format.space_before = Pt(2)
    paragraph.paragraph_format.space_after = Pt(9)
    paragraph.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = paragraph.add_run(text)
    set_run_font(run, size=9, color=MUTED, italic=True)
    set_keep_with_next(paragraph)
    return paragraph


def add_figure_caption(doc: Document, text: str) -> Any:
    paragraph = doc.add_paragraph()
    paragraph.paragraph_format.space_before = Pt(2)
    paragraph.paragraph_format.space_after = Pt(9)
    paragraph.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = paragraph.add_run(text)
    set_run_font(run, size=9, color=MUTED, italic=True)
    set_keep_together(paragraph)
    return paragraph


def add_source_note(doc: Document, text: str) -> Any:
    paragraph = doc.add_paragraph()
    paragraph.paragraph_format.space_before = Pt(4)
    paragraph.paragraph_format.space_after = Pt(4)
    run = paragraph.add_run(text)
    set_run_font(run, size=8.5, color=MUTED, italic=True)
    return paragraph


def add_table(
    doc: Document,
    headers: Sequence[str],
    rows: Sequence[Sequence[str]],
    widths: Sequence[int],
    *,
    numeric_columns: set[int] | None = None,
    status_column: int | None = None,
) -> Any:
    numeric_columns = numeric_columns or set()
    table = doc.add_table(rows=1, cols=len(headers))
    table.style = "Table Grid"
    table.alignment = WD_TABLE_ALIGNMENT.LEFT
    header_row = table.rows[0]
    for index, header in enumerate(headers):
        cell = header_row.cells[index]
        cell.text = ""
        set_cell_shading(cell, LIGHT_GRAY)
        paragraph = cell.paragraphs[0]
        paragraph.paragraph_format.space_after = Pt(0)
        paragraph.alignment = (
            WD_ALIGN_PARAGRAPH.RIGHT if index in numeric_columns else WD_ALIGN_PARAGRAPH.LEFT
        )
        run = paragraph.add_run(header)
        set_run_font(run, size=9, color=INK, bold=True)
    repeat_table_header(header_row)
    prevent_row_split(header_row)

    for row_values in rows:
        row = table.add_row()
        prevent_row_split(row)
        for index, value in enumerate(row_values):
            cell = row.cells[index]
            cell.text = ""
            paragraph = cell.paragraphs[0]
            paragraph.paragraph_format.space_after = Pt(0)
            paragraph.paragraph_format.line_spacing = 1.05
            paragraph.alignment = (
                WD_ALIGN_PARAGRAPH.RIGHT if index in numeric_columns else WD_ALIGN_PARAGRAPH.LEFT
            )
            run = paragraph.add_run(str(value))
            color = INK
            bold = False
            if status_column == index:
                upper = str(value).upper()
                if "PASS" in upper or "LIMITED" in upper:
                    color = TEAL if "PASS" in upper else GOLD
                    bold = True
                elif "DO NOT" in upper or "FAIL" in upper:
                    color = RED
                    bold = True
            set_run_font(run, size=9, color=color, bold=bold)
    set_table_geometry(table, widths)
    set_table_borders(table)
    return table


def add_picture(doc: Document, path: Path, width_inches: float, alt_text: str) -> Any:
    paragraph = doc.add_paragraph()
    paragraph.alignment = WD_ALIGN_PARAGRAPH.CENTER
    paragraph.paragraph_format.space_before = Pt(2)
    paragraph.paragraph_format.space_after = Pt(2)
    run = paragraph.add_run()
    shape = run.add_picture(str(path), width=Inches(width_inches))
    shape._inline.docPr.set("descr", alt_text)
    set_keep_together(paragraph)
    set_keep_with_next(paragraph)
    return paragraph


def set_document_styles(doc: Document) -> None:
    section = doc.sections[0]
    section.page_width = Inches(8.5)
    section.page_height = Inches(11)
    section.top_margin = Inches(1)
    section.right_margin = Inches(1)
    section.bottom_margin = Inches(1)
    section.left_margin = Inches(1)
    section.header_distance = Inches(0.492)
    section.footer_distance = Inches(0.492)

    normal = doc.styles["Normal"]
    normal.font.name = "Calibri"
    normal._element.rPr.rFonts.set(qn("w:ascii"), "Calibri")
    normal._element.rPr.rFonts.set(qn("w:hAnsi"), "Calibri")
    normal.font.size = Pt(11)
    normal.font.color.rgb = hex_rgb(INK)
    normal.paragraph_format.space_before = Pt(0)
    normal.paragraph_format.space_after = Pt(6)
    normal.paragraph_format.line_spacing = 1.1

    heading_tokens = {
        "Heading 1": (16, BLUE, 16, 8),
        "Heading 2": (13, BLUE, 12, 6),
        "Heading 3": (12, DARK_BLUE, 8, 4),
    }
    for style_name, (size, color, before, after) in heading_tokens.items():
        style = doc.styles[style_name]
        style.font.name = "Calibri"
        style._element.rPr.rFonts.set(qn("w:ascii"), "Calibri")
        style._element.rPr.rFonts.set(qn("w:hAnsi"), "Calibri")
        style.font.size = Pt(size)
        style.font.bold = True
        style.font.color.rgb = hex_rgb(color)
        style.paragraph_format.space_before = Pt(before)
        style.paragraph_format.space_after = Pt(after)
        style.paragraph_format.keep_with_next = True
        style.paragraph_format.keep_together = True


def add_page_field(paragraph: Any) -> None:
    run = paragraph.add_run()
    begin = OxmlElement("w:fldChar")
    begin.set(qn("w:fldCharType"), "begin")
    instruction = OxmlElement("w:instrText")
    instruction.set(qn("xml:space"), "preserve")
    instruction.text = " PAGE "
    end = OxmlElement("w:fldChar")
    end.set(qn("w:fldCharType"), "end")
    run._r.extend([begin, instruction, end])
    set_run_font(run, size=9, color=MUTED)


def set_header_footer(doc: Document) -> None:
    section = doc.sections[0]
    header = section.header
    paragraph = header.paragraphs[0]
    paragraph.alignment = WD_ALIGN_PARAGRAPH.LEFT
    paragraph.paragraph_format.space_after = Pt(0)
    run = paragraph.add_run("E-COMMERCE EXPERIMENTATION | PORTFOLIO CASE STUDY")
    set_run_font(run, name="Arial", size=8.5, color=MUTED, bold=True)

    footer = section.footer
    footer_paragraph = footer.paragraphs[0]
    footer_paragraph.alignment = WD_ALIGN_PARAGRAPH.RIGHT
    footer_paragraph.paragraph_format.space_before = Pt(0)
    label = footer_paragraph.add_run("Experiment Analysis Report  |  ")
    set_run_font(label, name="Arial", size=8.5, color=MUTED)
    add_page_field(footer_paragraph)


def image_font(size: int, *, bold: bool = False) -> ImageFont.FreeTypeFont:
    return ImageFont.truetype(str(FONT_BOLD if bold else FONT_REGULAR), size=size)


def draw_centered_text(
    draw: ImageDraw.ImageDraw,
    xy: tuple[float, float],
    text: str,
    font: ImageFont.FreeTypeFont,
    fill: str,
) -> None:
    box = draw.textbbox((0, 0), text, font=font)
    width = box[2] - box[0]
    draw.text((xy[0] - width / 2, xy[1]), text, font=font, fill=fill)


def make_effect_chart(inference: list[dict[str, str]], path: Path) -> None:
    rows = []
    for scenario in ("personalized_coupon", "aggressive_discount"):
        for metric, label in (
            ("cvr", "CVR"),
            ("net_rpu", "Net RPU"),
            ("net_aov", "Net order-proxy value"),
        ):
            row = find_row(inference, scenario=scenario, test=metric)
            rows.append((scenario, label, as_float(row, "relative_uplift") * 100))

    width, height = 1700, 920
    image = Image.new("RGB", (width, height), f"#{WHITE}")
    draw = ImageDraw.Draw(image)
    title_font = image_font(42, bold=True)
    label_font = image_font(28)
    value_font = image_font(27, bold=True)
    group_font = image_font(28, bold=True)
    axis_font = image_font(22)
    draw.text((80, 45), "Relative effect by scenario", font=title_font, fill=f"#{NAVY}")
    draw.text(
        (80, 100),
        "Positive values favor treatment; commercial guardrails can move opposite to conversion.",
        font=image_font(23),
        fill=f"#{MUTED}",
    )

    x_min, x_max = -30.0, 25.0
    plot_left, plot_right = 520, 1600
    plot_top, row_gap = 220, 102

    def x_coord(value: float) -> float:
        return plot_left + (value - x_min) / (x_max - x_min) * (plot_right - plot_left)

    for tick in (-30, -20, -10, 0, 10, 20):
        x = x_coord(tick)
        color = f"#{NAVY}" if tick == 0 else f"#{GRID}"
        draw.line((x, plot_top - 18, x, plot_top + row_gap * 6 - 25), fill=color, width=3)
        draw_centered_text(draw, (x, 810), f"{tick}%", axis_font, f"#{MUTED}")

    for index, (scenario, label, value) in enumerate(rows):
        y = plot_top + index * row_gap
        if index in (0, 3):
            group_label = "Personalized coupon" if index == 0 else "Aggressive discount"
            draw.text((80, y - 30), group_label, font=group_font, fill=f"#{NAVY}")
        draw.text((270, y + 18), label, font=label_font, fill=f"#{INK}")
        x_zero = x_coord(0)
        x_value = x_coord(value)
        x1, x2 = sorted((x_zero, x_value))
        color = TEAL if value >= 0 else RED
        if scenario == "personalized_coupon" and label == "Net order-proxy value":
            color = GOLD
        draw.rounded_rectangle((x1, y + 16, x2, y + 58), radius=10, fill=f"#{color}")
        value_text = f"{value:+.1f}%"
        if value >= 0:
            draw.text((min(x_value + 16, plot_right - 90), y + 18), value_text, font=value_font, fill=f"#{color}")
        elif abs(value) >= 8:
            draw_centered_text(
                draw,
                ((x_zero + x_value) / 2, y + 18),
                value_text,
                value_font,
                f"#{WHITE}",
            )
        else:
            box = draw.textbbox((0, 0), value_text, font=value_font)
            draw.text((max(x_value - (box[2] - box[0]) - 16, plot_left), y + 18), value_text, font=value_font, fill=f"#{color}")
    image.save(path, format="PNG", optimize=True)


def make_cuped_chart(cuped: list[dict[str, str]], path: Path) -> None:
    labels = ["Personalized coupon", "Aggressive discount"]
    values = [
        as_float(find_row(cuped, scenario="personalized_coupon"), "variance_reduction") * 100,
        as_float(find_row(cuped, scenario="aggressive_discount"), "variance_reduction") * 100,
    ]
    width, height = 1500, 720
    image = Image.new("RGB", (width, height), f"#{WHITE}")
    draw = ImageDraw.Draw(image)
    draw.text((70, 45), "CUPED variance reduction", font=image_font(40, bold=True), fill=f"#{NAVY}")
    draw.text(
        (70, 98),
        "Pre-period revenue removes roughly one-fifth of outcome variance.",
        font=image_font(23),
        fill=f"#{MUTED}",
    )
    plot_left, plot_right = 410, 1400
    for tick in range(0, 26, 5):
        x = plot_left + tick / 25 * (plot_right - plot_left)
        draw.line((x, 180, x, 600), fill=f"#{GRID}", width=2)
        draw_centered_text(draw, (x, 620), f"{tick}%", image_font(21), f"#{MUTED}")
    for index, (label, value) in enumerate(zip(labels, values, strict=True)):
        y = 250 + index * 190
        draw.text((70, y + 20), label, font=image_font(27, bold=True), fill=f"#{INK}")
        end = plot_left + value / 25 * (plot_right - plot_left)
        draw.rounded_rectangle((plot_left, y, end, y + 78), radius=12, fill=f"#{TEAL}")
        draw.text((end + 18, y + 19), f"{value:.1f}%", font=image_font(29, bold=True), fill=f"#{TEAL}")
    image.save(path, format="PNG", optimize=True)


def make_segment_chart(segments: list[dict[str, str]], path: Path) -> None:
    subset = {
        row["segment"]: row
        for row in segments
        if row["scenario"] == "personalized_coupon" and row["segment_type"] == "customer_type"
    }
    series = [
        ("CVR", [as_float(subset[name], "relative_uplift") * 100 for name in ("new", "existing")]),
        (
            "Net RPU",
            [as_float(subset[name], "net_rpu_relative_uplift") * 100 for name in ("new", "existing")],
        ),
        (
            "Net order-proxy value",
            [as_float(subset[name], "net_aov_relative_uplift") * 100 for name in ("new", "existing")],
        ),
    ]
    width, height = 1600, 820
    image = Image.new("RGB", (width, height), f"#{WHITE}")
    draw = ImageDraw.Draw(image)
    draw.text((70, 40), "Personalized coupon: pre-specified customer segments", font=image_font(39, bold=True), fill=f"#{NAVY}")
    draw.text((70, 94), "Point estimates are exploratory; adjusted p-values are reported in the appendix.", font=image_font(22), fill=f"#{MUTED}")

    plot_left, plot_right, plot_top, plot_bottom = 250, 1500, 190, 680
    y_min, y_max = -6.0, 18.0

    def y_coord(value: float) -> float:
        return plot_bottom - (value - y_min) / (y_max - y_min) * (plot_bottom - plot_top)

    for tick in (-5, 0, 5, 10, 15):
        y = y_coord(tick)
        draw.line((plot_left, y, plot_right, y), fill=f"#{NAVY if tick == 0 else GRID}", width=3 if tick == 0 else 2)
        draw.text((160, y - 14), f"{tick}%", font=image_font(21), fill=f"#{MUTED}")

    group_width = 320
    bar_width = 92
    colors = [TEAL, BLUE]
    for group_index, (metric, values) in enumerate(series):
        center = 430 + group_index * group_width
        for segment_index, value in enumerate(values):
            x1 = center + (segment_index - 1) * 110
            y0 = y_coord(0)
            yv = y_coord(value)
            top, bottom = sorted((y0, yv))
            draw.rounded_rectangle((x1, top, x1 + bar_width, bottom), radius=8, fill=f"#{colors[segment_index]}")
            label_y = yv - 35 if value >= 0 else yv + 8
            draw_centered_text(draw, (x1 + bar_width / 2, label_y), f"{value:+.1f}%", image_font(22, bold=True), f"#{colors[segment_index]}")
        wrapped = textwrap.wrap(metric, width=17)
        for line_index, line in enumerate(wrapped):
            draw_centered_text(draw, (center - 10, 710 + 26 * line_index), line, image_font(22, bold=True), f"#{INK}")

    draw.rounded_rectangle((1120, 192, 1152, 224), radius=5, fill=f"#{TEAL}")
    draw.text((1170, 193), "New users", font=image_font(22), fill=f"#{INK}")
    draw.rounded_rectangle((1320, 192, 1352, 224), radius=5, fill=f"#{BLUE}")
    draw.text((1370, 193), "Existing", font=image_font(22), fill=f"#{INK}")
    image.save(path, format="PNG", optimize=True)


def make_monitoring_chart(monitoring: list[dict[str, str]], path: Path) -> None:
    rows = [row for row in monitoring if row["metric"] == "cart_rate"]
    dates = [row["date"][5:] for row in rows]
    actual = [as_float(row, "actual_value") * 100 for row in rows]
    expected = [as_float(row, "expected_value") * 100 for row in rows]
    width, height = 1600, 800
    image = Image.new("RGB", (width, height), f"#{WHITE}")
    draw = ImageDraw.Draw(image)
    draw.text((70, 40), "Daily cart-rate monitor", font=image_font(40, bold=True), fill=f"#{NAVY}")
    draw.text((70, 94), "The 28 October drop breaches the configured |z| ≥ 3 alert threshold.", font=image_font(22), fill=f"#{MUTED}")
    plot_left, plot_right, plot_top, plot_bottom = 150, 1490, 190, 650
    y_min, y_max = 3.5, 10.0

    def x_coord(index: int) -> float:
        return plot_left + index / (len(rows) - 1) * (plot_right - plot_left)

    def y_coord(value: float) -> float:
        return plot_bottom - (value - y_min) / (y_max - y_min) * (plot_bottom - plot_top)

    for tick in (4, 5, 6, 7, 8, 9, 10):
        y = y_coord(tick)
        draw.line((plot_left, y, plot_right, y), fill=f"#{GRID}", width=2)
        draw.text((78, y - 13), f"{tick}%", font=image_font(20), fill=f"#{MUTED}")
    for index, label in enumerate(dates):
        x = x_coord(index)
        draw_centered_text(draw, (x, 678), label, image_font(18), f"#{MUTED}")

    actual_points = [(x_coord(i), y_coord(value)) for i, value in enumerate(actual)]
    draw.line(actual_points, fill=f"#{TEAL}", width=7, joint="curve")
    for x, y in actual_points:
        draw.ellipse((x - 8, y - 8, x + 8, y + 8), fill=f"#{TEAL}")
    expected_points = [
        (x_coord(i), y_coord(value)) for i, value in enumerate(expected) if not math.isnan(value)
    ]
    if expected_points:
        draw.line(expected_points, fill=f"#{BLUE}", width=5, joint="curve")
        for x, y in expected_points:
            draw.ellipse((x - 6, y - 6, x + 6, y + 6), fill=f"#{BLUE}")

    alert_index = dates.index("10-28")
    alert_x, alert_y = actual_points[alert_index]
    draw.ellipse((alert_x - 18, alert_y - 18, alert_x + 18, alert_y + 18), outline=f"#{RED}", width=7)
    draw.text((alert_x + 22, alert_y - 42), "Alert: z = -15.22", font=image_font(24, bold=True), fill=f"#{RED}")
    draw.rounded_rectangle((1040, 130, 1072, 162), radius=5, fill=f"#{TEAL}")
    draw.text((1090, 132), "Actual", font=image_font(21), fill=f"#{INK}")
    draw.rounded_rectangle((1230, 130, 1262, 162), radius=5, fill=f"#{BLUE}")
    draw.text((1280, 132), "Trailing expectation", font=image_font(21), fill=f"#{INK}")
    image.save(path, format="PNG", optimize=True)


def build_charts(
    inference: list[dict[str, str]],
    cuped: list[dict[str, str]],
    segments: list[dict[str, str]],
    monitoring: list[dict[str, str]],
) -> dict[str, Path]:
    ASSET_DIR.mkdir(parents=True, exist_ok=True)
    paths = {
        "effects": ASSET_DIR / "relative_effects.png",
        "cuped": ASSET_DIR / "cuped_variance.png",
        "segments": ASSET_DIR / "customer_segments.png",
        "monitoring": ASSET_DIR / "cart_rate_monitor.png",
    }
    make_effect_chart(inference, paths["effects"])
    make_cuped_chart(cuped, paths["cuped"])
    make_segment_chart(segments, paths["segments"])
    make_monitoring_chart(monitoring, paths["monitoring"])
    return paths


def add_cover(doc: Document) -> None:
    spacer = doc.add_paragraph()
    spacer.paragraph_format.space_after = Pt(90)

    kicker = doc.add_paragraph()
    kicker.alignment = WD_ALIGN_PARAGRAPH.CENTER
    kicker.paragraph_format.space_after = Pt(18)
    run = kicker.add_run("EXPERIMENT ANALYSIS REPORT")
    set_run_font(run, name="Arial", size=10.5, color=TEAL, bold=True)

    title = doc.add_paragraph()
    title.alignment = WD_ALIGN_PARAGRAPH.CENTER
    title.paragraph_format.space_before = Pt(0)
    title.paragraph_format.space_after = Pt(10)
    title_run = title.add_run("Personalized Coupon Experimentation\n& Growth Analytics Platform")
    set_run_font(title_run, name="Arial", size=28, color=NAVY, bold=True)

    subtitle = doc.add_paragraph()
    subtitle.alignment = WD_ALIGN_PARAGRAPH.CENTER
    subtitle.paragraph_format.space_after = Pt(34)
    subtitle_run = subtitle.add_run(
        "An end-to-end portfolio case study in experiment design, causal decision-making,\n"
        "CUPED variance reduction, failed-experiment diagnosis, and KPI monitoring"
    )
    set_run_font(subtitle_run, name="Arial", size=13, color=MUTED)

    metadata = [
        ("Prepared", date(2026, 8, 17).strftime("%d %B %Y")),
        ("Data period", "1–31 October 2019"),
        ("Analysis mode", "Semi-synthetic treatment on real public behavior data"),
        ("Primary decision", "Limited new-user rollout; no global launch"),
    ]
    for label, value in metadata:
        paragraph = doc.add_paragraph()
        paragraph.alignment = WD_ALIGN_PARAGRAPH.CENTER
        paragraph.paragraph_format.space_after = Pt(3)
        label_run = paragraph.add_run(f"{label}: ")
        set_run_font(label_run, name="Arial", size=10.5, color=INK, bold=True)
        value_run = paragraph.add_run(value)
        set_run_font(value_run, name="Arial", size=10.5, color=INK)

    disclosure = doc.add_paragraph()
    disclosure.alignment = WD_ALIGN_PARAGRAPH.CENTER
    disclosure.paragraph_format.space_before = Pt(36)
    disclosure.paragraph_format.space_after = Pt(0)
    disclosure_run = disclosure.add_run(
        "Disclosure: assignment, treatment effects, and coupon economics are simulated.\n"
        "The source behavior events are real public data; no production experiment is claimed."
    )
    set_run_font(disclosure_run, name="Arial", size=9.5, color=GOLD, italic=True)
    doc.add_page_break()


def add_body(
    doc: Document,
    data_quality: dict[str, Any],
    power: dict[str, Any],
    srm: dict[str, Any],
    aa: dict[str, Any],
    balance: list[dict[str, str]],
    summary: list[dict[str, str]],
    inference: list[dict[str, str]],
    cuped: list[dict[str, str]],
    segments: list[dict[str, str]],
    monitoring: list[dict[str, str]],
    charts: dict[str, Path],
) -> None:
    bullet_id = add_numbering_definition(doc, numbered=False)
    etl_decimal_id = add_numbering_definition(doc, numbered=True)
    rollout_decimal_id = add_numbering_definition(doc, numbered=True)
    reproduction_decimal_id = add_numbering_definition(doc, numbered=True)

    personalized_cvr = find_row(inference, scenario="personalized_coupon", test="cvr")
    personalized_rpu = find_row(inference, scenario="personalized_coupon", test="net_rpu")
    personalized_aov = find_row(inference, scenario="personalized_coupon", test="net_aov")
    aggressive_cvr = find_row(inference, scenario="aggressive_discount", test="cvr")
    aggressive_rpu = find_row(inference, scenario="aggressive_discount", test="net_rpu")
    aggressive_aov = find_row(inference, scenario="aggressive_discount", test="net_aov")
    personalized_control = find_row(summary, scenario="personalized_coupon", arm="control")
    personalized_treatment = find_row(summary, scenario="personalized_coupon", arm="treatment")
    aggressive_treatment = find_row(summary, scenario="aggressive_discount", arm="treatment")
    personalized_cuped = find_row(cuped, scenario="personalized_coupon")
    aggressive_cuped = find_row(cuped, scenario="aggressive_discount")
    customer_segments = {
        row["segment"]: row
        for row in segments
        if row["scenario"] == "personalized_coupon" and row["segment_type"] == "customer_type"
    }

    doc.add_heading("Executive Summary", level=1)
    doc.add_paragraph(
        "This report evaluates whether a personalized coupon should be launched when it can "
        "increase conversion but also introduce discount cost and reduce purchase value. The "
        "analysis uses 5.10 million sampled events from a public e-commerce behavior stream, "
        "reconstructs user sessions, and creates a 163,858-user experiment cohort. Assignment, "
        "treatment response, and coupon cost are then simulated under versioned scenario contracts."
    )
    doc.add_paragraph(
        "The personalized coupon produces a statistically reliable conversion gain, but financial "
        "guardrail uncertainty is too wide for a global launch. A limited new-user rollout with a "
        "persistent holdout is the appropriate next action. The deliberately aggressive discount "
        "demonstrates the opposite failure mode: conversion rises substantially while net commercial "
        "value deteriorates, so it should not launch."
    )
    add_callout(
        doc,
        "RECOMMENDATION",
        "Run a limited, instrumented rollout for new users only. Preserve a randomized holdout and "
        "power the follow-up for net revenue per user and net order-proxy value non-inferiority. "
        "Reject the aggressive-discount strategy.",
    )
    add_caption(doc, "Table 1. Decision summary")
    add_table(
        doc,
        ["Scenario", "CVR uplift", "Net RPU", "Net order-proxy value", "Decision"],
        [
            [
                "Personalized coupon",
                pct(as_float(personalized_cvr, "relative_uplift"), signed=True),
                pct(as_float(personalized_rpu, "relative_uplift"), signed=True),
                pct(as_float(personalized_aov, "relative_uplift"), signed=True),
                "LIMITED ROLLOUT",
            ],
            [
                "Aggressive discount",
                pct(as_float(aggressive_cvr, "relative_uplift"), signed=True),
                pct(as_float(aggressive_rpu, "relative_uplift"), signed=True),
                pct(as_float(aggressive_aov, "relative_uplift"), signed=True),
                "DO NOT LAUNCH",
            ],
        ],
        [2200, 1450, 1450, 2000, 2260],
        numeric_columns={1, 2, 3},
        status_column=4,
    )
    add_source_note(
        doc,
        "Source: measured outputs from the configured semi-synthetic run. Uplifts are relative to control.",
    )
    add_bullet(
        doc,
        bullet_id,
        "Experiment readiness. ",
        f"Actual sample {power['actual_total_users']:,} exceeds the {power['required_total_users']:,}-user requirement; SRM, repeated A/A, and covariate balance checks pass.",
    )
    add_bullet(
        doc,
        bullet_id,
        "Personalized coupon. ",
        f"CVR rises {pct(as_float(personalized_cvr, 'relative_uplift'), signed=True)} "
        f"({pp(as_float(personalized_cvr, 'absolute_uplift'), signed=True)}; 95% CI "
        f"{pp(as_float(personalized_cvr, 'ci_low'), signed=True)} to "
        f"{pp(as_float(personalized_cvr, 'ci_high'), signed=True)}). Net RPU is directionally positive, but its bootstrap interval includes harm.",
    )
    add_bullet(
        doc,
        bullet_id,
        "Failed experiment. ",
        f"The aggressive discount raises CVR {pct(as_float(aggressive_cvr, 'relative_uplift'), signed=True)} while reducing net RPU {pct(as_float(aggressive_rpu, 'relative_uplift'), signed=True)} and net order-proxy value {pct(as_float(aggressive_aov, 'relative_uplift'), signed=True)}.",
    )
    add_bullet(
        doc,
        bullet_id,
        "Variance reduction and monitoring. ",
        f"CUPED reduces personalized-coupon net-revenue variance {pct(as_float(personalized_cuped, 'variance_reduction'))}; the KPI monitor flags the 28 October cart-rate break for operational investigation.",
    )

    doc.add_heading("1. Business Context and Decision Framework", level=1)
    doc.add_heading("1.1 Business question", level=2)
    doc.add_paragraph(
        "Should an e-commerce platform launch a personalized coupon strategy when the intervention "
        "may increase the probability of purchase but also create discount cost and reduce the value "
        "of each purchase? This is a multi-metric decision: the primary behavioral metric establishes "
        "whether users respond, while commercial guardrails determine whether the response creates "
        "acceptable economic value."
    )
    doc.add_heading("1.2 Metric hierarchy", level=2)
    add_caption(doc, "Table 2. Decision metrics and interpretation")
    add_table(
        doc,
        ["Role", "Metric", "Definition", "Decision use"],
        [
            ["Primary", "User CVR", "Purchasing exposed users / exposed users", "Detect purchase behavior change"],
            ["Secondary", "Gross RPU", "Gross purchase revenue / exposed users", "Measure topline monetization"],
            ["Secondary", "Add-to-cart rate", "Users with cart activity / exposed users", "Diagnose funnel movement"],
            ["Guardrail", "Net RPU", "(Gross revenue − coupon cost) / exposed users", "Protect user-level commercial value"],
            ["Guardrail", "Net order-proxy value", "Net revenue / purchase-session order proxies", "Protect value per purchase occasion"],
            ["Guardrail", "Discount cost per user", "Simulated coupon cost / exposed users", "Expose subsidy intensity"],
        ],
        [1250, 2050, 3200, 2860],
    )
    doc.add_paragraph(
        "The configured decision rule requires a statistically reliable positive CVR effect and "
        "tests net RPU and net order-proxy value against −5% relative non-inferiority floors. A point "
        "estimate within the floor is not sufficient for global launch when its confidence interval "
        "still includes material harm; this state maps to limited rollout."
    )

    doc.add_heading("2. Data Foundation", level=1)
    doc.add_heading("2.1 Source and analytical scope", level=2)
    doc.add_paragraph(
        "The source is the public REES46 multi-category-store event stream distributed on Kaggle as "
        "eCommerce behavior data from a multi-category store. The October 2019 file contains user "
        "views, carts, and purchases with product, category, price, user, and source-session fields. "
        "The pipeline retains complete journeys for deterministically sampled users rather than "
        "sampling independent events."
    )
    add_caption(doc, "Table 3. Processed data profile")
    add_table(
        doc,
        ["Measure", "Value", "Measure", "Value"],
        [
            ["Clean sampled events", f"{data_quality['event_count']:,}", "Distinct users", f"{data_quality['user_count']:,}"],
            ["Products", f"{data_quality['product_count']:,}", "Views", f"{data_quality['view_count']:,}"],
            ["Cart events", f"{data_quality['cart_count']:,}", "Purchase events", f"{data_quality['purchase_count']:,}"],
            ["First event", data_quality["min_event_time"].replace("T", " ") + " UTC", "Last event", data_quality["max_event_time"].replace("T", " ") + " UTC"],
        ],
        [2100, 2580, 2100, 2580],
        numeric_columns={1, 3},
    )
    add_source_note(
        doc,
        "Source: data/processed/data_quality.json generated by the PySpark pipeline.",
    )
    doc.add_heading("2.2 ETL and cohort construction", level=2)
    add_numbered(doc, etl_decimal_id, "Validate and clean. ", "Enforce the event schema, allow-list event types, require positive prices and valid identifiers, and remove exact duplicate events.")
    add_numbered(doc, etl_decimal_id, "Sample by user. ", "Retain stable user-hash buckets, preserving every selected user’s full event journey while keeping the workload safe for an 8 GB machine.")
    add_numbered(doc, etl_decimal_id, "Reconstruct sessions. ", "Start a new analytical session after more than 30 minutes of inactivity; create a deterministic session identifier.")
    add_numbered(doc, etl_decimal_id, "Create pre-period features. ", "Aggregate behavior from 1–21 October strictly before exposure, including views, carts, purchases, sessions, revenue, recency, and customer type.")
    add_numbered(doc, etl_decimal_id, "Create experiment outcomes. ", "Aggregate exposed-user outcomes for 22–31 October, using purchase sessions as order proxies because no order ID is available.")
    add_callout(
        doc,
        "DATA CONTRACT",
        "An order proxy is a reconstructed session containing at least one purchase event. It is not "
        "presented as a true order, and all order-value language in this report retains that qualifier.",
        fill=GOLD_LIGHT,
        accent=GOLD,
    )

    doc.add_heading("3. Experiment Design", level=1)
    doc.add_heading("3.1 Population, assignment, and estimand", level=2)
    doc.add_paragraph(
        "The randomization unit is the user, matching the unit of analysis and preventing one journey "
        "from crossing arms. Eligible users have at least one product view during the experiment "
        "period. Assignment is deterministic, independent, and 50/50. The primary estimand is the "
        "intention-to-treat difference in purchase conversion among exposed users."
    )
    add_caption(doc, "Table 4. Pre-specified design parameters")
    add_table(
        doc,
        ["Parameter", "Specification", "Rationale"],
        [
            ["Pre-period", "1–21 October 2019", "Covariates and segment definitions only"],
            ["Experiment period", "22–31 October 2019", "Outcome measurement window"],
            ["Allocation", "50% control / 50% treatment", "Balanced power and simple interpretation"],
            ["Primary test", "Two-sided two-proportion z-test", "Detect benefit or harm"],
            ["Significance", "α = 0.05", "Pre-specified false-positive tolerance"],
            ["Power", "80%", "Conventional design target"],
            ["MDE", "5% relative CVR", "Smallest planned behavioral effect"],
            ["Revenue interval", "500 Poisson bootstrap iterations", "User-clustered, memory-bounded uncertainty"],
            ["Guardrail floor", "−5% relative", "Net RPU and net order-proxy value"],
        ],
        [2100, 2850, 4410],
    )
    doc.add_heading("3.2 Scenario contracts", level=2)
    doc.add_paragraph(
        "Observed behavior is treated as the untreated baseline. Only treatment users can receive "
        "incremental synthetic conversions or coupon cost. The same assignment is reused across both "
        "scenarios so the difference in decisions reflects scenario economics rather than allocation noise."
    )
    add_caption(doc, "Table 5. Versioned scenario assumptions")
    add_table(
        doc,
        ["Scenario", "Conversion input", "Coupon economics", "Analytical purpose"],
        [
            ["Personalized coupon", "+8% configured relative lift with segment multipliers", "10% cost on incremental orders; no blanket cost on existing buyers", "Evaluate targeted growth with uncertain guardrails"],
            ["Aggressive discount", "+20% configured relative lift with segment multipliers", "25% on incremental orders plus 20% on existing treatment purchases", "Deliberately test a conversion-positive commercial failure"],
        ],
        [1900, 2400, 2600, 2460],
    )

    doc.add_heading("4. Statistical Methods", level=1)
    doc.add_heading("4.1 Trust gates", level=2)
    add_bullet(doc, bullet_id, "Sample ratio mismatch. ", "A chi-square goodness-of-fit test compares observed arm counts with the planned 50/50 allocation; p < 0.001 fails the gate.")
    add_bullet(doc, bullet_id, "Covariate balance. ", "Absolute standardized mean differences below 0.10 indicate acceptable pre-period balance.")
    add_bullet(doc, bullet_id, "Repeated A/A suite. ", "Two hundred null reassignments test whether the implemented CVR test has an approximately 5% false-positive rate.")
    add_bullet(doc, bullet_id, "Temporal leakage control. ", "All CUPED covariates and segments are constructed before the experiment start.")
    doc.add_heading("4.2 Outcome inference", level=2)
    add_bullet(doc, bullet_id, "CVR. ", "A two-sided two-proportion z-test reports absolute and relative effect, 95% confidence interval, statistic, and p-value.")
    add_bullet(doc, bullet_id, "Revenue per user. ", "Zero-inclusive user-level means are evaluated with Welch’s t-test and a user-cluster Poisson bootstrap.")
    add_bullet(doc, bullet_id, "Order-proxy value. ", "A cluster bootstrap estimates uncertainty for the ratio of net revenue to purchase-session order proxies.")
    add_bullet(doc, bullet_id, "Segments. ", "Newness, value, and activity segments are defined before outcomes; Benjamini–Hochberg adjusted p-values control false-discovery rate across exploratory comparisons.")
    doc.add_heading("4.3 CUPED", level=2)
    add_callout(
        doc,
        "CUPED FORMULA",
        "Y_cuped = Y − θ(X − mean(X)), where θ = cov(Y, X) / var(X). Y is experiment-period "
        "net revenue and X is pre-period revenue. Centering preserves the randomized contrast while "
        "removing predictable outcome variation.",
        fill=LIGHT_GRAY,
        accent=BLUE,
    )

    doc.add_heading("5. Experiment Integrity and Readiness", level=1)
    max_smd = max(abs(as_float(row, "standardized_mean_difference")) for row in balance)
    add_caption(doc, "Table 6. Pre-result trust gates")
    add_table(
        doc,
        ["Gate", "Observed result", "Threshold", "Status"],
        [
            ["Sample adequacy", f"{power['actual_total_users']:,} users", f"≥ {power['required_total_users']:,}", power["sample_adequacy"]],
            ["SRM", f"81,749 control / 82,109 treatment; p = {srm['p_value']:.4f}", "Fail if p < 0.001", srm["status"]],
            ["Repeated A/A", f"{aa['false_positive_rate']:.1%} false-positive rate ({aa['false_positives']}/{aa['iterations']})", f"Acceptance {aa['acceptance_interval_low']:.0%}–{aa['acceptance_interval_high']:.0%}", aa["status"]],
            ["Covariate balance", f"Maximum |SMD| = {max_smd:.4f}", "All |SMD| < 0.10", "PASS"],
        ],
        [2000, 3400, 2300, 1660],
        status_column=3,
    )
    doc.add_paragraph(
        "All trust gates pass. The sample also exceeds the planned requirement by "
        f"{power['actual_total_users'] - power['required_total_users']:,} users, so the configured "
        "CVR MDE is adequately powered. These checks establish assignment and implementation "
        "readiness; they do not guarantee that every business guardrail is estimated precisely."
    )

    doc.add_heading("6. Personalized Coupon Results", level=1)
    add_caption(doc, "Table 7. Personalized-coupon arm comparison and inference")
    add_table(
        doc,
        ["Metric", "Control", "Treatment", "Absolute effect", "Relative effect", "Inference"],
        [
            [
                "User CVR",
                pct(as_float(personalized_cvr, "control")),
                pct(as_float(personalized_cvr, "treatment")),
                pp(as_float(personalized_cvr, "absolute_uplift"), signed=True),
                pct(as_float(personalized_cvr, "relative_uplift"), signed=True),
                f"95% CI {pp(as_float(personalized_cvr, 'ci_low'), signed=True)} to {pp(as_float(personalized_cvr, 'ci_high'), signed=True)}; p {p_value(as_float(personalized_cvr, 'p_value'))}",
            ],
            [
                "Net RPU",
                num(as_float(personalized_rpu, "control")),
                num(as_float(personalized_rpu, "treatment")),
                num(as_float(personalized_rpu, "absolute_uplift"), signed=True),
                pct(as_float(personalized_rpu, "relative_uplift"), signed=True),
                f"Bootstrap CI {num(as_float(personalized_rpu, 'bootstrap_ci_low'))} to {num(as_float(personalized_rpu, 'bootstrap_ci_high'))}; Welch p = {as_float(personalized_rpu, 'p_value'):.3f}",
            ],
            [
                "Net order-proxy value",
                num(as_float(personalized_aov, "control")),
                num(as_float(personalized_aov, "treatment")),
                num(as_float(personalized_aov, "absolute_uplift"), signed=True),
                pct(as_float(personalized_aov, "relative_uplift"), signed=True),
                f"Bootstrap CI {num(as_float(personalized_aov, 'bootstrap_ci_low'))} to {num(as_float(personalized_aov, 'bootstrap_ci_high'))}",
            ],
            [
                "Cart rate",
                pct(as_float(personalized_control, "cart_rate")),
                pct(as_float(personalized_treatment, "cart_rate")),
                pp(as_float(personalized_treatment, "cart_rate") - as_float(personalized_control, "cart_rate"), signed=True),
                pct(as_float(personalized_treatment, "cart_rate") / as_float(personalized_control, "cart_rate") - 1, signed=True),
                "Descriptive secondary metric",
            ],
            [
                "Discount cost / user",
                "0.00",
                num(as_float(personalized_treatment, "discount_per_user")),
                num(as_float(personalized_treatment, "discount_per_user"), signed=True),
                "n/a",
                "Simulated coupon cost",
            ],
        ],
        [1750, 1050, 1150, 1300, 1250, 2860],
        numeric_columns={1, 2, 3, 4},
    )
    add_picture(
        doc,
        charts["effects"],
        6.25,
        "Horizontal bars comparing relative CVR, net revenue per user, and net order-proxy value effects for the personalized coupon and aggressive discount scenarios.",
    )
    add_figure_caption(doc, "Figure 1. Relative effects reveal the divergence between conversion and commercial value")
    doc.add_heading("6.1 Interpretation", level=2)
    doc.add_paragraph(
        f"Treatment CVR is {pct(as_float(personalized_cvr, 'treatment'))} versus "
        f"{pct(as_float(personalized_cvr, 'control'))} in control, an absolute gain of "
        f"{pp(as_float(personalized_cvr, 'absolute_uplift'))}. The 95% interval excludes zero and the "
        "two-sided p-value is below 0.001, establishing a statistically reliable behavioral effect."
    )
    doc.add_paragraph(
        f"Net RPU improves {pct(as_float(personalized_rpu, 'relative_uplift'), signed=True)} on the point "
        f"estimate, but the bootstrap difference interval spans {num(as_float(personalized_rpu, 'bootstrap_ci_low'))} "
        f"to {num(as_float(personalized_rpu, 'bootstrap_ci_high'))} monetary units. Net order-proxy value "
        f"declines {pct(as_float(personalized_aov, 'relative_uplift'), signed=True)}, and its interval spans "
        f"{num(as_float(personalized_aov, 'bootstrap_ci_low'))} to {num(as_float(personalized_aov, 'bootstrap_ci_high'))}. "
        "The point estimates do not breach the −5% guardrails, but the uncertainty does not exclude "
        "material harm."
    )
    add_callout(
        doc,
        "DECISION — LIMITED ROLLOUT",
        "Do not launch globally. Restrict the next phase to the most promising pre-specified cohort, "
        "retain a persistent holdout, and make financial non-inferiority the primary powering constraint.",
        fill=GOLD_LIGHT,
        accent=GOLD,
    )

    doc.add_heading("7. Failed Experiment: Aggressive Discount", level=1)
    add_caption(doc, "Table 8. Aggressive-discount outcome summary")
    add_table(
        doc,
        ["Metric", "Control", "Treatment", "Relative effect", "Uncertainty", "Business reading"],
        [
            [
                "User CVR",
                pct(as_float(aggressive_cvr, "control")),
                pct(as_float(aggressive_cvr, "treatment")),
                pct(as_float(aggressive_cvr, "relative_uplift"), signed=True),
                f"95% CI {pp(as_float(aggressive_cvr, 'ci_low'), signed=True)} to {pp(as_float(aggressive_cvr, 'ci_high'), signed=True)}",
                "Strong behavioral lift",
            ],
            [
                "Net RPU",
                num(as_float(aggressive_rpu, "control")),
                num(as_float(aggressive_rpu, "treatment")),
                pct(as_float(aggressive_rpu, "relative_uplift"), signed=True),
                f"Bootstrap CI {num(as_float(aggressive_rpu, 'bootstrap_ci_low'))} to {num(as_float(aggressive_rpu, 'bootstrap_ci_high'))}",
                "Material value destruction",
            ],
            [
                "Net order-proxy value",
                num(as_float(aggressive_aov, "control")),
                num(as_float(aggressive_aov, "treatment")),
                pct(as_float(aggressive_aov, "relative_uplift"), signed=True),
                f"Bootstrap CI {num(as_float(aggressive_aov, 'bootstrap_ci_low'))} to {num(as_float(aggressive_aov, 'bootstrap_ci_high'))}",
                "Severe guardrail failure",
            ],
            [
                "Discount cost / user",
                "0.00",
                num(as_float(aggressive_treatment, "discount_per_user")),
                "n/a",
                "Scenario contract",
                "Subsidizes existing demand",
            ],
        ],
        [1700, 1000, 1100, 1250, 2350, 1960],
        numeric_columns={1, 2, 3},
    )
    doc.add_paragraph(
        "The aggressive scenario is intentionally designed to expose a common decision failure: "
        "optimizing conversion without accounting for subsidy and order value. The intervention raises "
        "CVR by 21.40%, yet discounting baseline purchases transfers value to users who would have bought "
        "anyway. Both commercial guardrails deteriorate well beyond their −5% floors, with bootstrap "
        "intervals that exclude zero."
    )
    add_callout(
        doc,
        "DECISION — DO NOT LAUNCH",
        "The primary metric is statistically significant, but the business outcome is unambiguously "
        "negative. Statistical success on conversion does not override commercial guardrail failure.",
        fill=RED_LIGHT,
        accent=RED,
    )

    doc.add_heading("8. CUPED and Segment Evidence", level=1)
    doc.add_heading("8.1 CUPED variance reduction", level=2)
    add_picture(
        doc,
        charts["cuped"],
        6.15,
        "Bars showing CUPED variance reduction of about twenty percent in both experiment scenarios.",
    )
    add_figure_caption(doc, "Figure 2. Pre-period revenue reduces net-revenue variance in both scenarios")
    add_table(
        doc,
        ["Scenario", "Raw variance", "CUPED variance", "Reduction", "Adjusted effect", "p-value"],
        [
            [
                "Personalized coupon",
                num(as_float(personalized_cuped, "raw_variance"), 0),
                num(as_float(personalized_cuped, "cuped_variance"), 0),
                pct(as_float(personalized_cuped, "variance_reduction")),
                num(as_float(personalized_cuped, "test_absolute_uplift"), signed=True),
                f"{as_float(personalized_cuped, 'test_p_value'):.3f}",
            ],
            [
                "Aggressive discount",
                num(as_float(aggressive_cuped, "raw_variance"), 0),
                num(as_float(aggressive_cuped, "cuped_variance"), 0),
                pct(as_float(aggressive_cuped, "variance_reduction")),
                num(as_float(aggressive_cuped, "test_absolute_uplift"), signed=True),
                "<0.001",
            ],
        ],
        [2050, 1500, 1550, 1200, 1550, 1510],
        numeric_columns={1, 2, 3, 4, 5},
    )
    doc.add_paragraph(
        "CUPED improves precision without changing the intended randomized contrast. The personalized "
        "coupon retains a positive adjusted point estimate, but its p-value remains 0.245; variance "
        "reduction helps, yet does not manufacture evidence when residual uncertainty remains."
    )
    doc.add_heading("8.2 Pre-specified customer-type segments", level=2)
    add_picture(
        doc,
        charts["segments"],
        6.2,
        "Grouped bars comparing personalized-coupon CVR, net revenue per user, and net order-proxy value effects for new and existing users.",
    )
    add_figure_caption(doc, "Figure 3. New users show the strongest personalized-coupon point estimates")
    segment_rows = []
    for segment_name in ("new", "existing"):
        row = customer_segments[segment_name]
        segment_rows.append(
            [
                segment_name.title(),
                f"{int(row['control_users']):,} / {int(row['treatment_users']):,}",
                pct(as_float(row, "relative_uplift"), signed=True),
                pct(as_float(row, "net_rpu_relative_uplift"), signed=True),
                pct(as_float(row, "net_aov_relative_uplift"), signed=True),
                f"{as_float(row, 'adjusted_p_value'):.4g}",
            ]
        )
    add_table(
        doc,
        ["Segment", "Control / treatment n", "CVR", "Net RPU", "Net order-proxy value", "CVR FDR p"],
        segment_rows,
        [1400, 2050, 1200, 1300, 2050, 1360],
        numeric_columns={1, 2, 3, 4, 5},
    )
    doc.add_paragraph(
        "New users combine the largest CVR point estimate (+15.89%) with positive net RPU (+12.72%) "
        "and nearly flat net order-proxy value (−0.76%). Existing users show smaller CVR movement, "
        "flat net RPU, and weaker order-proxy value. Because the segment analysis is exploratory, this "
        "pattern supports a follow-up targeting hypothesis—not a claim of confirmed treatment-effect "
        "heterogeneity."
    )

    doc.add_heading("8.3 Broader exploratory segment pattern", level=2)
    broader_rows = []
    for segment_type, segment_label in (
        ("value_segment", "Value"),
        ("activity_segment", "Activity"),
    ):
        for segment_name in ("low", "medium", "high"):
            row = find_row(
                segments,
                scenario="personalized_coupon",
                segment_type=segment_type,
                segment=segment_name,
            )
            broader_rows.append(
                [
                    segment_label,
                    segment_name.title(),
                    pct(as_float(row, "relative_uplift"), signed=True),
                    pct(as_float(row, "net_rpu_relative_uplift"), signed=True),
                    pct(as_float(row, "net_aov_relative_uplift"), signed=True),
                    f"{as_float(row, 'adjusted_p_value'):.4g}",
                ]
            )
    add_caption(doc, "Table 9. Broader pre-period segment results")
    add_table(
        doc,
        ["Dimension", "Segment", "CVR", "Net RPU", "Net order-proxy value", "CVR FDR p"],
        broader_rows,
        [1450, 1350, 1200, 1300, 2150, 1910],
        numeric_columns={2, 3, 4, 5},
    )
    doc.add_paragraph(
        "Value and activity results are not monotonic enough to justify a more granular targeting "
        "rule. Medium-activity users look directionally favorable, while low-activity users show "
        "commercial weakness; these patterns should be treated as hypotheses for future mechanism "
        "research rather than launch criteria."
    )

    doc.add_heading("9. KPI Monitoring", level=1)
    add_picture(
        doc,
        charts["monitoring"],
        6.25,
        "Line chart of actual and trailing expected daily cart rate from 22 to 31 October 2019, highlighting the 28 October alert.",
    )
    add_figure_caption(doc, "Figure 4. Cart-rate monitoring flags a persistent structural break beginning 28 October")
    alert = next(row for row in monitoring if row["alert"] == "True")
    doc.add_paragraph(
        f"On {alert['date']}, cart rate falls to {pct(as_float(alert, 'actual_value'))} versus a trailing "
        f"expectation of {pct(as_float(alert, 'expected_value'))}, producing z = {as_float(alert, 'z_score'):.2f}. "
        "The alert begins a multi-day level shift rather than a one-day spike, which increases the "
        "priority of instrumentation and operational review."
    )
    add_callout(
        doc,
        "MONITORING INTERPRETATION",
        "The alert is not proof of a causal incident. It is a trigger to inspect cart-event logging, "
        "site releases, availability, promotion configuration, and upstream schema changes before "
        "drawing product conclusions.",
        fill=GOLD_LIGHT,
        accent=GOLD,
    )

    doc.add_heading("10. Decision and Recommended Rollout Plan", level=1)
    add_caption(doc, "Table 10. Decision matrix")
    add_table(
        doc,
        ["Option", "Evidence", "Decision", "Conditions"],
        [
            ["Global personalized-coupon launch", "Positive CVR; unresolved guardrail interval risk", "NO", "Reconsider after powered non-inferiority evidence"],
            ["Limited new-user rollout", "Strongest pre-specified CVR and net-RPU point estimates", "YES — CONTROLLED", "Persistent holdout, improved logging, financial powering"],
            ["Aggressive discount", "Conversion lift with severe net-value destruction", "NO", "Redesign economics before any retest"],
        ],
        [2200, 3000, 1800, 2360],
        status_column=2,
    )
    doc.add_heading("10.1 Follow-up experiment plan", level=2)
    add_numbered(doc, rollout_decimal_id, "Target only new users. ", "Use the pre-exposure customer-type rule and freeze eligibility before assignment.")
    add_numbered(doc, rollout_decimal_id, "Preserve a persistent holdout. ", "Keep a randomized control group throughout rollout to estimate incremental value and detect novelty decay.")
    add_numbered(doc, rollout_decimal_id, "Power for commercial non-inferiority. ", "Treat the −5% net-RPU and net order-proxy value floors as formal design constraints rather than post-hoc checks.")
    add_numbered(doc, rollout_decimal_id, "Improve exposure and order instrumentation. ", "Log coupon eligibility, assignment, exposure, redemption, order ID, quantity, refund, product cost, and contribution margin.")
    add_numbered(doc, rollout_decimal_id, "Use staged traffic gates. ", "Advance only after assignment integrity, event completeness, CVR, net-value guardrails, and operational KPIs remain within pre-specified thresholds.")
    doc.add_heading("10.2 Suggested stopping and monitoring rules", level=2)
    add_bullet(doc, bullet_id, "Assignment integrity. ", "Pause interpretation if SRM fails at p < 0.001 or exposure loss differs by arm.")
    add_bullet(doc, bullet_id, "Commercial harm. ", "Stop or roll back if repeated guardrail monitoring indicates harm beyond the −5% floor under the approved sequential framework.")
    add_bullet(doc, bullet_id, "Instrumentation. ", "Pause ramp if cart, checkout, coupon, or order events show structural breaks that cannot be reconciled.")
    add_bullet(doc, bullet_id, "Decision cadence. ", "Avoid continuous unadjusted peeking; use pre-specified analysis checkpoints or an appropriate sequential design.")

    doc.add_heading("11. Risks, Limitations, and Interpretation Boundaries", level=1)
    add_bullet(doc, bullet_id, "Semi-synthetic treatment. ", "The source behavior is real, but assignment, response, and coupon cost are simulated. Results validate methodology, not a real coupon’s causal effect.")
    add_bullet(doc, bullet_id, "Exposure proxy. ", "A product view defines exposure because the source contains no experiment exposure log; production analysis should use explicit server-side assignment and exposure events.")
    add_bullet(doc, bullet_id, "Order proxy. ", "Purchase sessions substitute for orders because there is no order identifier, quantity, refund, or cancellation field.")
    add_bullet(doc, bullet_id, "Economics. ", "Net revenue subtracts simulated coupon cost but is not contribution margin or accounting profit; cost of goods, fulfillment, refunds, and lifetime value are absent.")
    add_bullet(doc, bullet_id, "Time horizon. ", "A ten-day outcome window does not capture repeat purchase, pull-forward, stockpiling, or longer-term price sensitivity.")
    add_bullet(doc, bullet_id, "External validity. ", "A single public store and month may not generalize to other assortments, geographies, seasons, devices, or customer mixes.")
    add_bullet(doc, bullet_id, "Segment uncertainty. ", "Pre-specification and FDR adjustment reduce p-hacking risk but do not make subgroup effects confirmatory.")

    doc.add_heading("12. Reproducibility and Technical Implementation", level=1)
    doc.add_paragraph(
        "The project is designed to rerun on an 8 GB Apple-silicon laptop. PySpark performs schema "
        "validation, deterministic user sampling, 30-minute session reconstruction, cohort creation, "
        "and Parquet output using two local cores, 2 GB driver/executor memory, DISK_ONLY persistence, "
        "and bounded partitions. Python performs scenario simulation and inference; DuckDB executes the "
        "SQL parity checks; Streamlit serves the decision dashboard."
    )
    add_caption(doc, "Table 11. Reproducibility controls")
    add_table(
        doc,
        ["Control", "Implementation", "Evidence"],
        [
            ["Versioned assumptions", "configs/project.yaml", "Periods, MDE, seeds, guardrails, scenarios, Spark resources"],
            ["Deterministic assignment", "Stable user-level hash with fixed seed", "Same assignment reused across scenarios"],
            ["SQL parity", "DuckDB metric queries compared with Python outputs", "Exact metric parity check passes"],
            ["Automated tests", "Unit and local PySpark integration tests", "6 tests pass"],
            ["Notebook execution", "Four narrative notebooks executed end-to-end", "EDA, design, A/B results, CUPED and segments"],
            ["Data hygiene", "Raw and user-level processed data ignored by Git", "Only compact aggregate dashboard contracts are versioned"],
        ],
        [2200, 3100, 4060],
    )
    dashboard_preview = ROOT / "docs" / "dashboard_preview.png"
    if dashboard_preview.exists():
        add_picture(
            doc,
            dashboard_preview,
            6.25,
            "Screenshot of the Streamlit experiment decision dashboard showing the personalized coupon limited-rollout recommendation and key metrics.",
        )
        add_figure_caption(doc, "Figure 5. Streamlit decision dashboard built from versioned aggregate outputs")

    doc.add_heading("Conclusion", level=1)
    doc.add_paragraph(
        "The project demonstrates why a statistically significant primary metric is only one input to "
        "a launch decision. The personalized coupon creates a credible conversion effect and promising "
        "new-user economics, but current guardrail precision supports only a controlled next step. The "
        "aggressive discount proves that conversion can improve while business value deteriorates. "
        "Reliable experimentation therefore requires assignment integrity, pre-specified metrics, "
        "commercial guardrails, variance reduction, uncertainty-aware segmentation, and operational "
        "monitoring in one coherent decision system."
    )
    add_callout(
        doc,
        "FINAL DECISION",
        "Limited new-user rollout for the personalized coupon; no global rollout; do not launch the "
        "aggressive discount. The follow-up must be powered for financial non-inferiority and retain a "
        "persistent randomized holdout.",
    )

    doc.add_heading("Appendix A. Metric Definitions", level=1)
    add_table(
        doc,
        ["Metric", "User-level definition", "Interpretation"],
        [
            ["User CVR", "purchased ∈ {0,1}; mean by arm", "Probability that an exposed user purchases"],
            ["Cart rate", "carted ∈ {0,1}; mean by arm", "Probability that an exposed user adds to cart"],
            ["Gross RPU", "gross revenue / exposed users", "Topline revenue intensity"],
            ["Net RPU", "(gross revenue − coupon cost) / exposed users", "User-level value after simulated discount"],
            ["Gross order-proxy value", "gross revenue / purchase-session proxies", "Gross value per purchase occasion"],
            ["Net order-proxy value", "net revenue / purchase-session proxies", "Net value per purchase occasion"],
            ["Orders per user", "purchase-session proxies / exposed users", "Purchase-frequency proxy"],
            ["Discount cost per user", "coupon cost / exposed users", "Subsidy intensity"],
        ],
        [2350, 3700, 3310],
    )

    doc.add_heading("Appendix B. Covariate Balance", level=1)
    balance_rows = []
    for row in balance:
        balance_rows.append(
            [
                row["covariate"],
                num(as_float(row, "control_mean"), 4),
                num(as_float(row, "treatment_mean"), 4),
                num(as_float(row, "standardized_mean_difference"), 4, signed=True),
                row["status"],
            ]
        )
    add_table(
        doc,
        ["Covariate", "Control mean", "Treatment mean", "SMD", "Status"],
        balance_rows,
        [2200, 1800, 1900, 1700, 1760],
        numeric_columns={1, 2, 3},
        status_column=4,
    )

    doc.add_heading("Appendix C. File Map and Reproduction", level=1)
    add_table(
        doc,
        ["Path", "Purpose"],
        [
            ["spark/pyspark_pipeline.py", "CLI entry point for raw-data processing"],
            ["src/ecommerce_experiment/data_pipeline.py", "Validation, sampling, sessions, and cohort construction"],
            ["src/ecommerce_experiment/experiment.py", "Power, SRM, balance, A/A, bootstrap, CUPED, and segments"],
            ["src/ecommerce_experiment/simulation.py", "Deterministic scenario effect injection"],
            ["sql/*.sql", "User metrics, experiment metrics, and monitoring contracts"],
            ["dashboard/app.py", "Interactive Streamlit decision dashboard"],
            ["notebooks/*.ipynb", "Narrative EDA, design, A/B results, CUPED, and segments"],
            ["reports/Ecommerce_Experimentation_Full_Report.docx", "This complete analysis deliverable"],
        ],
        [4500, 4860],
    )
    doc.add_heading("Reproduction sequence", level=2)
    add_numbered(doc, reproduction_decimal_id, "Download. ", ".venv/bin/python scripts/download_data.py")
    add_numbered(doc, reproduction_decimal_id, "Process. ", "JAVA_HOME=/opt/homebrew/opt/openjdk@17 .venv/bin/python spark/pyspark_pipeline.py")
    add_numbered(doc, reproduction_decimal_id, "Analyze. ", ".venv/bin/python scripts/run_analysis.py")
    add_numbered(doc, reproduction_decimal_id, "Verify SQL. ", ".venv/bin/python scripts/run_sql_checks.py")
    add_numbered(doc, reproduction_decimal_id, "Open dashboard. ", ".venv/bin/streamlit run dashboard/app.py")
    add_source_note(
        doc,
        "Dataset: https://www.kaggle.com/datasets/mkechinov/ecommerce-behavior-data-from-multi-category-store. "
        "Raw data is not redistributed in the repository."
    )


def preset_audit(doc: Document) -> None:
    section = doc.sections[0]
    expected = {
        "page_width": Inches(8.5),
        "page_height": Inches(11),
        "top_margin": Inches(1),
        "right_margin": Inches(1),
        "bottom_margin": Inches(1),
        "left_margin": Inches(1),
    }
    for attribute, value in expected.items():
        if getattr(section, attribute) != value:
            raise AssertionError(f"Preset audit failed: {attribute}")
    for table in doc.tables:
        tbl_w = table._tbl.tblPr.find(qn("w:tblW"))
        tbl_ind = table._tbl.tblPr.find(qn("w:tblInd"))
        grid_widths = [int(col.get(qn("w:w"))) for col in table._tbl.tblGrid]
        if tbl_w is None or int(tbl_w.get(qn("w:w"))) != PAGE_WIDTH_DXA:
            raise AssertionError("Preset audit failed: table width")
        if tbl_ind is None or int(tbl_ind.get(qn("w:w"))) != TABLE_INDENT_DXA:
            raise AssertionError("Preset audit failed: table indent")
        if sum(grid_widths) != PAGE_WIDTH_DXA:
            raise AssertionError("Preset audit failed: table grid")


def main() -> None:
    data_quality_path = ROOT / "data" / "processed" / "data_quality.json"
    with data_quality_path.open(encoding="utf-8") as file:
        data_quality = json.load(file)
    power = read_json("power_analysis.json")
    srm = read_json("srm.json")
    aa = read_json("aa_test.json")
    balance = read_csv("covariate_balance.csv")
    summary = read_csv("metric_summary.csv")
    inference = read_csv("inference.csv")
    cuped = read_csv("cuped.csv")
    segments = read_csv("segment_effects.csv")
    monitoring = read_csv("monitoring.csv")
    charts = build_charts(inference, cuped, segments, monitoring)

    doc = Document()
    set_document_styles(doc)
    set_header_footer(doc)
    properties = doc.core_properties
    properties.title = "Personalized Coupon Experimentation & Growth Analytics Platform"
    properties.subject = "Complete experiment analysis report"
    properties.author = "E-commerce Experimentation Portfolio Project"
    properties.keywords = "A/B testing, CUPED, PySpark, Streamlit, experimentation, growth analytics"
    properties.comments = "Treatment assignment, treatment effects, and coupon costs are simulated."

    add_cover(doc)
    add_body(
        doc,
        data_quality,
        power,
        srm,
        aa,
        balance,
        summary,
        inference,
        cuped,
        segments,
        monitoring,
        charts,
    )
    preset_audit(doc)
    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    doc.save(OUTPUT_PATH)
    print(f"Created {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
