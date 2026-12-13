import csv
import json
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
import pdfplumber
from bs4 import BeautifulSoup
from docx import Document as WordDocument
from docx.table import Table as WordTable
from pdfminer.pdfdocument import PDFPasswordIncorrect
from pdfplumber.utils.exceptions import PdfminerException
from pytesseract import pytesseract


@dataclass
class Document:
    doc_id: str
    text: str
    metadata: dict


# --- Readers: one per format, each takes a path and returns text ---

def read_text(path: Path) -> str:
    return path.read_text(encoding="utf-8-sig")


def read_csv(path: Path) -> str:
    with path.open(encoding="utf-8-sig", newline="") as file:
        rows = csv.DictReader(file)
        lines = [
            ", ".join(f"{column}: {value}" for column, value in row.items())
            for row in rows
        ]
    return "\n".join(lines)


# For JSON, we flatten nested objects into a list of "key: value" strings, using dot notation for nested keys.
def flatten(value, prefix=""):
    """Turn nested JSON into a flat list of 'key: value' strings."""
    if isinstance(value, dict):
        parts = []
        for key, child in value.items():
            name = f"{prefix}.{key}" if prefix else key
            parts.extend(flatten(child, name))
        return parts
    if isinstance(value, list):
        parts = []
        for item in value:
            parts.extend(flatten(item, prefix))
        return parts
    return [f"{prefix}: {value}" if prefix else str(value)]


def read_json(path: Path) -> str:
    data = json.loads(path.read_text(encoding="utf-8-sig"))
    records = data if isinstance(data, list) else [data]
    return "\n".join(", ".join(flatten(record)) for record in records)


def clean_rows(rows):
    return [[" ".join((cell or "").split()) for cell in row] for row in rows]


def rows_to_text(header, rows):
    return "\n".join(
        ", ".join(f"{column}: {value}" for column, value in zip(header, row))
        for row in rows
    )


def table_block(rows):
    """Convert a table to text; boxed notes and one-row tables stay plain."""
    rows = clean_rows(rows)
    if len(rows) > 1 and len(rows[0]) > 1:
        return rows_to_text(rows[0], rows[1:])
    return "\n".join(" ".join(cell for cell in row if cell) for row in rows)


def text_outside(page, tables) -> str:
    boxes = [table.bbox for table in tables]

    def outside_tables(obj):
        x = (obj["x0"] + obj["x1"]) / 2
        y = (obj["top"] + obj["bottom"]) / 2
        return not any(
            x0 <= x <= x1 and top <= y <= bottom for x0, top, x1, bottom in boxes
        )

    return page.filter(outside_tables).extract_text() or ""


MIN_TEXT_CHARS = 20
INK_THRESHOLD = 130  # pixels lighter than this are background or watermark
MIN_FORM_CELLS = 6

def find_cells(gray):
    """Boxes (x, y, w, h) enclosed by ruled lines, top to bottom."""
    ink = cv2.adaptiveThreshold(
        gray, 255, cv2.ADAPTIVE_THRESH_MEAN_C, cv2.THRESH_BINARY_INV, 31, 10
    )
    horizontal = cv2.morphologyEx(ink, cv2.MORPH_OPEN, np.ones((1, 40), np.uint8))
    vertical = cv2.morphologyEx(ink, cv2.MORPH_OPEN, np.ones((40, 1), np.uint8))
    grid = cv2.dilate(horizontal | vertical, np.ones((3, 3), np.uint8))

    contours, hierarchy = cv2.findContours(grid, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
    if hierarchy is None:
        return []
    boxes = []
    for contour, info in zip(contours, hierarchy[0]):
        x, y, w, h = cv2.boundingRect(contour)
        is_hole = info[3] != -1  # an area enclosed by lines
        if is_hole and w > 30 and h > 20 and w * h < 0.5 * gray.size:
            boxes.append((x, y, w, h))
    return sorted(boxes, key=lambda box: (box[1], box[0]))


def group_rows(boxes):
    rows = []
    for box in boxes:
        if rows and abs(box[1] - rows[-1][0][1]) < 20:
            rows[-1].append(box)
        else:
            rows.append([box])
    return [sorted(row) for row in rows]


def read_lines(image, config="--psm 6"):
    text = pytesseract.image_to_string(image, config=config)
    return [line.strip() for line in text.splitlines() if line.strip()]


def row_to_text(cells):
    """cells: one list of text lines per cell, left to right."""
    cells = [lines for lines in cells if lines]
    if not cells:
        return ""
    height, matching = Counter(len(lines) for lines in cells).most_common(1)[0]
    if height > 1 and matching >= 3:  # columns of a list: pair them line by line
        rows = [" | ".join(c[i] for c in cells if i < len(c)) for i in range(height)]
        rows += [line for c in cells for line in c[height:]]
        return "\n".join(rows)
    return " | ".join(" ".join(lines) for lines in cells)


def read_form(gray, boxes) -> str:
    clean = np.where(gray > INK_THRESHOLD, 255, gray).astype(np.uint8)
    rows = group_rows(boxes)
    cells = [
        [read_lines(clean[y + 3:y + h - 3, x + 3:x + w - 3]) for x, y, w, h in row]
        for row in rows
    ]

    # text outside the grid (titles, footers)
    outside = clean.copy()
    for x, y, w, h in boxes:
        outside[max(y - 4, 0):y + h + 4, max(x - 4, 0):x + w + 4] = 255
    top = boxes[0][1]
    above = read_lines(outside[:top], "--psm 3")
    below = read_lines(outside[top:], "--psm 3")

    sizes = {len(row) for row in rows}
    if len(sizes) == 1 and min(sizes) > 1 and len(rows) > 1:  # a regular table
        body = table_block([[" ".join(lines) for lines in row] for row in cells])
    else:
        body = "\n".join(filter(None, (row_to_text(row) for row in cells)))
    return "\n".join(part for part in ["\n".join(above), body, "\n".join(below)] if part)


def ocr_region(region) -> str:
    gray = np.array(region.to_image(resolution=250).original.convert("L"))
    boxes = find_cells(gray)
    if len(boxes) >= MIN_FORM_CELLS:
        return read_form(gray, boxes)
    return "\n".join(read_lines(gray, "--psm 3"))


def is_scanned(page) -> bool:
    """True if one picture covers the page, even if it has a hidden text layer."""
    return any(
        (p["x1"] - p["x0"]) * (p["bottom"] - p["top"]) > 0.8 * page.width * page.height
        for p in page.images
    )


def add_ocr_text(page, text: str) -> str:
    """Add text that exists only as pixels: scanned pages and pictures."""
    parts = [text]
    for picture in page.images:
        box = (
            max(picture["x0"], 0),
            max(picture["top"], 0),
            min(picture["x1"], page.width),
            min(picture["bottom"], page.height),
        )
        width, height = box[2] - box[0], box[3] - box[1]
        if width < 100 or height < 20:
            continue  # logos, icons and lines
        parts.append(ocr_region(page.crop(box)))
    return "\n".join(part for part in parts if part)

SCAN_RESOLUTION = 250
TEXT_DARKNESS = 110

def has_ink(gray, char) -> bool:
    """False for characters over faint areas, such as a watermark."""
    if char["text"].isspace():
        return True
    scale = SCAN_RESOLUTION / 72
    patch = gray[
        max(int(char["top"] * scale), 0):int(char["bottom"] * scale) + 1,
        max(int(char["x0"] * scale), 0):int(char["x1"] * scale) + 1,
    ]
    return patch.size > 0 and np.mean(patch < TEXT_DARKNESS) > 0.03


def find_area(word, areas):
    """Index of the area containing the word's centre, or None."""
    x = (word["x0"] + word["x1"]) / 2
    y = (word["top"] + word["bottom"]) / 2
    for index, (x0, top, x1, bottom) in enumerate(areas):
        if x0 <= x <= x1 and top <= y <= bottom:
            return index
    return None


def visual_lines(words):
    """Group words that sit at the same height."""
    lines = []
    for word in sorted(words, key=lambda w: (w["top"], w["x0"])):
        if lines and word["top"] - lines[-1][0]["top"] < 6:
            lines[-1].append(word)
        else:
            lines.append([word])
    return [sorted(line, key=lambda w: w["x0"]) for line in lines]


def join_cells(cells):
    """cells: list of word lists, left to right. Empty cells are skipped."""
    return " | ".join(" ".join(w["text"] for w in words) for words in cells if words)


def read_layered_scan(page) -> str:
    """Characters from the scan's text layer, layout from the ruled lines."""
    gray = np.array(page.to_image(resolution=SCAN_RESOLUTION).original.convert("L"))
    page = page.filter(lambda obj: obj["object_type"] != "char" or has_ink(gray, obj))
    boxes = find_cells(gray)
    if len(boxes) < MIN_FORM_CELLS:
        return page.extract_text() or ""

    scale = 72 / SCAN_RESOLUTION  # image pixels -> PDF points
    rows = [
        [(x * scale, y * scale, (x + w) * scale, (y + h) * scale) for x, y, w, h in row]
        for row in group_rows(boxes)
    ]
    words = page.extract_words()
    areas = [area for row in rows for area in row]
    loose = [w for w in words if find_area(w, areas) is None]
    blocks = [(line[0]["top"], " ".join(w["text"] for w in line)) for line in visual_lines(loose)]

    for row in rows:
        cells = [[w for w in words if find_area(w, [area]) == 0] for area in row]
        found = visual_lines([w for cell in cells for w in cell])
        if not found:
            continue
        tall = max(len(visual_lines(cell)) for cell in cells) >= 3
        if tall:  # a list inside one tall row: one output line per printed line
            text = "\n".join(
                join_cells([[w for w in line if w in cell] for cell in cells])
                for line in found
            )
        else:  # a form field: keep wrapped labels together
            text = join_cells([[w for l in visual_lines(cell) for w in l] for cell in cells])
        blocks.append((row[0][1], text))

    return "\n".join(text for _, text in sorted(blocks, key=lambda block: block[0]))


def read_pdf(path: Path) -> str:
    pages = []
    open_header = None  # header of a table that may continue on the next page

    with pdfplumber.open(path) as pdf:
        for page in pdf.pages:
            if is_scanned(page):
                has_layer = len((page.extract_text() or "").strip()) >= MIN_TEXT_CHARS
                pages.append(read_layered_scan(page) if has_layer else ocr_region(page))
                open_header = None
                continue
            tables = sorted(page.find_tables(), key=lambda table: table.bbox[1])
            parts = [add_ocr_text(page, text_outside(page, tables))]
            next_header = None

            for index, table in enumerate(tables):
                rows = clean_rows(table.extract())
                top, bottom = table.bbox[1], table.bbox[3]
                continued = (
                    index == 0
                    and open_header is not None
                    and top < page.height * 0.2
                    and len(rows[0]) == len(open_header)
                )
                if continued:
                    header = open_header
                    if rows[0] == header:  # header repeated on the new page
                        rows = rows[1:]
                else:
                    header, rows = rows[0], rows[1:]

                if not continued and (not rows or len(table.rows[0].cells) < 2):
                    lines = [header] + rows
                    parts.append("\n".join(" ".join(c for c in line if c) for line in lines))
                    continue

                parts.append(rows_to_text(header, rows))
                if bottom > page.height * 0.8:
                    next_header = header

            open_header = next_header
            pages.append("\n".join(part for part in parts if part))

    return "\n\n".join(pages)



def read_docx(path: Path) -> str:
    parts = []
    for block in WordDocument(str(path)).iter_inner_content():
        if isinstance(block, WordTable):
            parts.append(table_block([[cell.text for cell in row.cells] for row in block.rows]))
        elif block.text.strip():
            style = block.style.name if block.style is not None else ""
            level = style.removeprefix("Heading ")
            prefix = "#" * int(level) + " " if level.isdigit() else ""
            parts.append(prefix + block.text)
    return "\n".join(parts)


def read_html(path: Path) -> str:
    soup = BeautifulSoup(path.read_bytes(), "html.parser")
    for tag in soup(["script", "style", "noscript", "template", "nav"]):
        tag.decompose()  # remove content that isn't document text

    for tag in soup.find_all(["h1", "h2", "h3", "h4", "h5", "h6"]):
        tag.insert(0, "#" * int(tag.name[1]) + " ")

    for table in reversed(soup.find_all("table")):  # inner tables first
        rows = [
            [cell.get_text(" ") for cell in row.find_all(["th", "td"])]
            for row in table.find_all("tr")
        ]
        table.replace_with(f"\n{table_block(rows)}\n")

    blocks = ["title", "p", "div", "li", "br", "section", "article",
              "h1", "h2", "h3", "h4", "h5", "h6"]
    for tag in soup.find_all(blocks):
        tag.insert_before("\n")
        tag.insert_after("\n")

    lines = (" ".join(line.split()) for line in soup.get_text().splitlines())
    return "\n".join(line for line in lines if line)


READERS = {
    ".txt": read_text,
    ".md": read_text,
    ".json": read_json,
    ".csv": read_csv,
    ".pdf": read_pdf,
    ".docx": read_docx,
    ".html": read_html,
    "htm": read_html,
}


class DocumentError(ValueError):
    def __init__(self, path: Path, reason: str):
        super().__init__(f"{path.name}: {reason}")
        self.file_name = path.name
        self.reason = reason


def is_password_protected(path: Path) -> bool:
    suffix = path.suffix.lower()
    if suffix == ".docx":
        data = path.read_bytes()
        return (
            data.startswith(b"\xd0\xcf\x11\xe0")
            and "EncryptedPackage".encode("utf-16-le") in data
        )
    if suffix == ".pdf":
        try:
            with pdfplumber.open(path):
                return False
        except PdfminerException as error:
            return isinstance(error.args[0], PDFPasswordIncorrect)
    return False


def check_file(path: Path) -> None:
    if path.suffix.lower() not in READERS:
        raise DocumentError(path, "unsupported type")
    if path.stat().st_size == 0:
        raise DocumentError(path, "empty file")
    if is_password_protected(path):
        raise DocumentError(path, "password protected")


# --- Loading ---

def load_document(path: Path) -> Document:
    check_file(path)
    suffix = path.suffix.lower()

    try:
        text = READERS[suffix](path)
    except Exception as error:
        raise DocumentError(path, "unreadable") from error

    text = text.replace("\r\n", "\n").strip()
    if not text:
        raise DocumentError(path, "no text found")

    return Document(
        doc_id=path.name,
        text=text,
        metadata={"file_name": path.name, "file_type": suffix},
    )


def load_directory(directory: Path) -> tuple[list[Document], list[DocumentError]]:
    documents, flagged = [], []
    for path in sorted(directory.iterdir()):
        if path.is_file() and path.suffix.lower() in READERS:
            try:
                documents.append(load_document(path))
            except DocumentError as error:
                flagged.append(error)
    return documents, flagged

