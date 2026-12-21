"""Format the Word export of the final report: bold, numbered headings.

The Claude Doc exports its title as "Heading 1" and its sections as "Heading 2" and
"Heading 3", none of them bold or numbered. This script

- gives the title the "Title" style and moves the sections up one level, so that the
  sections are "Heading 1" and their parts "Heading 2" and "Heading 3";
- makes the title and all the headings bold;
- numbers "Heading 1" to "Heading 3" as 1, 1.1 and 1.1.1 with a multilevel list of Word
  tied to the styles, so that the numbers follow when a heading is added or moved in Word.
  Deeper headings stay bold and are not numbered;
- starts the "References" section on a new page and leaves its heading without a number,
  so that the pages of the report proper are easy to count;
- does the same for the appendix (from a level-1 heading that begins with "Appendix"), leaves all its
  headings without numbers and sets its pictures, pages of reports, as large as a page allows;
- sets the text of the tables in 10 points;
- centres the pictures and sets them the full width of the text (6.5 inches), at most 8 inches tall.

Usage: python runs/final_report/format_docx.py <export> <output.docx>

<export> is either a .docx or the file in which the docs connector saved the result of
its `export` call (a JSON array whose second text holds `data.bytes_b64`).
"""

import base64
import io
import json
import re
import sys
import zipfile
from pathlib import Path

FONT = '<w:rFonts w:ascii="Georgia" w:hAnsi="Georgia" w:cs="Georgia"/>'
SIZES = {1: 32, 2: 26, 3: 22}  # half-points
SPACING = {1: (360, 120), 2: (280, 80), 3: (240, 80)}


def read_docx(path):
    raw = path.read_bytes()
    if raw[:2] == b"PK":
        return raw
    for item in json.loads(raw):
        text = item["text"]
        start = text.find("{")
        if start < 0:
            continue
        try:
            data = json.JSONDecoder().raw_decode(text[start:])[0].get("data", {})
        except json.JSONDecodeError:
            continue
        if "bytes_b64" in data:
            return base64.b64decode(data["bytes_b64"])
    raise SystemExit(f"no Word file found in {path}")


def heading_style(level, num_id):
    before, after = SPACING[level]
    size = SIZES[level]
    return (
        f'<w:style w:type="paragraph" w:styleId="Heading{level}"><w:name w:val="heading {level}"/>'
        '<w:basedOn w:val="Normal"/><w:next w:val="Normal"/><w:qFormat/>'
        f'<w:pPr><w:keepNext/><w:numPr><w:ilvl w:val="{level - 1}"/><w:numId w:val="{num_id}"/></w:numPr>'
        f'<w:spacing w:before="{before}" w:after="{after}"/><w:outlineLvl w:val="{level - 1}"/></w:pPr>'
        f'<w:rPr>{FONT}<w:b/><w:bCs/><w:sz w:val="{size}"/><w:szCs w:val="{size}"/></w:rPr></w:style>'
    )


TITLE_STYLE = (
    '<w:style w:type="paragraph" w:styleId="Title"><w:name w:val="Title"/><w:basedOn w:val="Normal"/>'
    '<w:next w:val="Normal"/><w:qFormat/><w:pPr><w:spacing w:after="120"/><w:contextualSpacing/></w:pPr>'
    f'<w:rPr>{FONT}<w:b/><w:bCs/><w:sz w:val="44"/><w:szCs w:val="44"/></w:rPr></w:style>'
)


def numbering_level(level):
    text = ".".join(f"%{n}" for n in range(1, level + 1))
    return (
        f'<w:lvl w:ilvl="{level - 1}"><w:start w:val="1"/><w:numFmt w:val="decimal"/>'
        f'<w:pStyle w:val="Heading{level}"/><w:suff w:val="space"/><w:lvlText w:val="{text}"/>'
        '<w:lvlJc w:val="left"/><w:pPr><w:ind w:left="0" w:firstLine="0"/></w:pPr></w:lvl>'
    )


# Every picture, figures and the pages of the reports of the appendix, as large as the page allows:
# the full width between the margins, unless that would make it taller than the page.
PAGE_WIDTH = int(6.5 * 914400)  # EMU
MAX_PAGE_HEIGHT = int(8.0 * 914400)
PICTURE_WIDTH, MAX_PICTURE_HEIGHT = PAGE_WIDTH, MAX_PAGE_HEIGHT


def format_picture(match, width_limit=PICTURE_WIDTH, height_limit=MAX_PICTURE_HEIGHT):
    """One paragraph that holds a picture: centred, the full width of the text, at most 8 inches tall."""
    paragraph = match.group(0)
    width, height = map(int, re.search(r'<wp:extent cx="(\d+)" cy="(\d+)"', paragraph).groups())
    scale = min(width_limit / width, height_limit / height)
    paragraph = re.sub(
        r'(<(?:wp:extent|a:ext) cx=")(\d+)(" cy=")(\d+)"',
        lambda m: f'{m.group(1)}{round(int(m.group(2)) * scale)}{m.group(3)}{round(int(m.group(4)) * scale)}"',
        paragraph,
    )
    centred = '<w:jc w:val="center"/>'
    if "<w:pPr>" in paragraph:
        return paragraph.replace("</w:pPr>", centred + "</w:pPr>", 1)
    return paragraph.replace("<w:p>", f"<w:p><w:pPr>{centred}</w:pPr>", 1)


def format_appendix(xml):
    """The appendix: its headings without numbers, the first on a new page, and its pictures, pages of
    reports, as large as a page allows."""
    xml = re.sub(
        r'<w:pStyle w:val="Heading(\d)"/>',
        lambda m: m.group(0) + ("<w:pageBreakBefore/>" if m.group(1) == "1" else "")
        + '<w:numPr><w:ilvl w:val="0"/><w:numId w:val="0"/></w:numPr>',
        xml,
    )
    return re.sub(
        r"<w:p>(?:(?!</w:p>).)*?<w:drawing>.*?</w:p>",
        lambda m: format_picture(m, PAGE_WIDTH, MAX_PAGE_HEIGHT),
        xml,
        flags=re.S,
    )


def format_references_heading(match):
    """The heading "References": on a new page, without a number (numId 0 removes the style's one)."""
    paragraph = match.group(0)
    if '<w:pStyle w:val="Heading1"/>' not in paragraph:
        return paragraph
    return paragraph.replace(
        '<w:pStyle w:val="Heading1"/>',
        '<w:pStyle w:val="Heading1"/><w:pageBreakBefore/><w:numPr><w:ilvl w:val="0"/><w:numId w:val="0"/></w:numPr>',
    )


def format_document(xml):
    def move_up(match):
        level = int(match.group(1))
        return '<w:pStyle w:val="Title"/>' if level == 1 else f'<w:pStyle w:val="Heading{level - 1}"/>'

    xml = re.sub(r'<w:pStyle w:val="Heading(\d)"/>', move_up, xml)
    # The appendix starts at the first level-1 heading that begins with "Appendix".
    appendix = re.search(r'<w:p>(?:(?!</w:p>).)*?<w:pStyle w:val="Heading1"/>(?:(?!</w:p>).)*?<w:t[^>]*>Appendix', xml, re.S)
    body, appendix = (xml[: appendix.start()], xml[appendix.start():]) if appendix else (xml, "")
    body = re.sub(r"<w:p>(?:(?!</w:p>).)*?<w:t[^>]*>References</w:t>.*?</w:p>", format_references_heading, body, flags=re.S)
    body = re.sub(r"<w:p>(?:(?!</w:p>).)*?<w:drawing>.*?</w:p>", format_picture, body, flags=re.S)
    return body + format_appendix(appendix)


def format_styles(xml, num_id):
    def replace_style(xml, style_id, new):
        pattern = rf'<w:style [^>]*w:styleId="{style_id}"[^>]*>.*?</w:style>'
        if not re.search(pattern, xml, re.S):
            raise SystemExit(f"style {style_id} not found")
        return re.sub(pattern, lambda _: new, xml, count=1, flags=re.S)

    xml = replace_style(xml, "Title", TITLE_STYLE)
    table = re.search(r'<w:style [^>]*w:styleId="TableGrid"[^>]*>.*?</w:style>', xml, re.S).group(0)
    xml = xml.replace(table, table.replace("</w:pPr>", '</w:pPr><w:rPr><w:sz w:val="20"/><w:szCs w:val="20"/></w:rPr>', 1))
    for level in SIZES:
        xml = replace_style(xml, f"Heading{level}", heading_style(level, num_id))
    return xml


def format_numbering(xml):
    """Add the multilevel list of the headings. Returns the new xml and the id of the list."""
    abstract_id = max(map(int, re.findall(r'<w:abstractNum w:abstractNumId="(\d+)"', xml)), default=-1) + 1
    num_id = max(map(int, re.findall(r'<w:num w:numId="(\d+)"', xml)), default=0) + 1
    abstract = (
        f'<w:abstractNum w:abstractNumId="{abstract_id}"><w:multiLevelType w:val="multilevel"/>'
        + "".join(numbering_level(level) for level in SIZES)
        + "</w:abstractNum>"
    )
    num = f'<w:num w:numId="{num_id}"><w:abstractNumId w:val="{abstract_id}"/></w:num>'
    first_num = xml.find("<w:num ")  # every abstractNum must come before the first num
    if first_num < 0:
        first_num = xml.find("</w:numbering>")
    xml = xml[:first_num] + abstract + xml[first_num:]
    return xml.replace("</w:numbering>", num + "</w:numbering>"), num_id


def main(source, output):
    original = zipfile.ZipFile(io.BytesIO(read_docx(source)))
    parts = {info.filename: original.read(info.filename) for info in original.infolist()}
    numbering, num_id = format_numbering(parts["word/numbering.xml"].decode("utf-8"))
    parts["word/numbering.xml"] = numbering.encode("utf-8")
    parts["word/styles.xml"] = format_styles(parts["word/styles.xml"].decode("utf-8"), num_id).encode("utf-8")
    parts["word/document.xml"] = format_document(parts["word/document.xml"].decode("utf-8")).encode("utf-8")
    with zipfile.ZipFile(output, "w", zipfile.ZIP_DEFLATED) as formatted:
        for info in original.infolist():  # same order, [Content_Types].xml first
            formatted.writestr(info.filename, parts[info.filename])
    print(f"{output}: {output.stat().st_size / 1e6:.1f} MB")


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]))
