"""
pdf_parser.py

Parses recipe PDFs into structured chunks ready for embedding.

Extraction strategy (see project notes for why):
- Body text: pypdf's `extract_text()` -- handles rotated sidebar/margin
  text correctly (unlike pdfplumber's default extract_text(), which
  reverses rotated characters into garbled reading order).
- Titles: pdfplumber's character-level data, filtered to `upright` (i.e.
  non-rotated) chars, then the largest font-size cluster on the page.
  Title text on a styled recipe-book layout is reliably the biggest
  font on the page (~36pt vs ~9-10pt body text) -- much more robust
  than any plain-text heuristic (e.g. leading whitespace), which also
  matches tip/note callouts and produces false positives.
- Classification: pages are bucketed into "recipe" / "narrative" /
  "skip" using an ingredient-line regex (`word — number unit`) plus a
  word-count floor, since not every page in a "food and history" book
  is actually a recipe -- many are historical narrative or full-bleed
  photos with no useful text.
- Continuation pages: a recipe that spans multiple pages (e.g. a second
  variant of a dish, or a long borshch recipe) often has no title box
  of its own on page 2+. Title is inherited from the nearest preceding
  titled recipe page in that case, flagged via `title_inherited`.

This module has no MCP/Qdrant dependencies -- it's pure parsing logic,
so it can be tested and reused independently of the server.
"""

import re
from collections import Counter
from dataclasses import dataclass, field
from typing import Optional

from pypdf import PdfReader
import pdfplumber

INGREDIENT_PATTERN = re.compile(
    r'—\s*\d+[\d.,½¼¾]*\s*(g|kg|ml|l|tsp|tbsp|cup|pcs|pinch)?',
    re.IGNORECASE,
)

# Recurring furniture text (rotated margin labels, section dividers) that
# appears as literal readable words once rotation is handled correctly,
# but adds no content value -- stripped out of chunk bodies.
BOILERPLATE_EXACT = {
    "ingredients:", "ingredients:ingredients:",
    "Section I", "Section II", "Section ІІ", "Section І", "Section ІI",
}

MIN_TITLE_FONT_SIZE = 20  # pt; body text in this layout is 9-10pt, titles ~36pt


@dataclass
class Chunk:
    source: str
    page: int
    type: str  # "recipe" | "narrative"
    text: str
    title: Optional[str] = None
    title_inherited: bool = field(default=False)

    def to_dict(self) -> dict:
        d = {
            "source": self.source,
            "page": self.page,
            "type": self.type,
            "text": self.text,
        }
        if self.type == "recipe":
            d["title"] = self.title
            d["title_inherited"] = self.title_inherited
        return d


def classify_page(text: str) -> str:
    """Bucket a page's raw text into recipe / narrative / skip."""
    word_count = len(text.split())
    ingredient_hits = len(INGREDIENT_PATTERN.findall(text))
    if ingredient_hits >= 3:
        return "recipe"
    elif word_count > 80:
        return "narrative"
    return "skip"


def clean_body_text(text: str) -> str:
    """Strip boilerplate furniture lines and collapse excess blank lines."""
    lines = text.split("\n")
    kept = [l for l in lines if l.strip() not in BOILERPLATE_EXACT]
    cleaned = re.sub(r'\n\s*\n\s*\n+', '\n\n', "\n".join(kept))
    return cleaned.strip()


def extract_title_by_font(plumber_page, min_title_size: int = MIN_TITLE_FONT_SIZE) -> Optional[str]:
    """
    Find the title on a page by isolating the largest-font, upright
    (non-rotated) character cluster and reconstructing it line-by-line.
    Returns None if no cluster on this page clears min_title_size --
    that's the expected signal for a continuation page with no title box.
    """
    chars = [c for c in plumber_page.chars if c.get('upright', True)]
    if not chars:
        return None

    sizes = Counter(round(c['size'], 1) for c in chars)
    max_size = max(sizes)
    if max_size < min_title_size:
        return None

    title_chars = [c for c in chars if round(c['size'], 1) == max_size]
    title_chars.sort(key=lambda c: (round(c['top']), c['x0']))

    lines, current_line, last_top = [], [], None
    for c in title_chars:
        t = round(c['top'])
        if last_top is not None and abs(t - last_top) > 3:
            lines.append(current_line)
            current_line = []
        current_line.append(c)
        last_top = t
    if current_line:
        lines.append(current_line)

    line_texts = [''.join(c['text'] for c in line).strip() for line in lines]
    joined = ' '.join(t for t in line_texts if t)
    return joined if joined else None


def parse_recipe_pdf(pdf_path: str, source_name: Optional[str] = None) -> list[Chunk]:
    """
    Parse a recipe/cookbook PDF into a list of Chunks -- one per
    qualifying page (recipe or narrative; pure photo/divider pages are
    dropped). This is the main entry point `ingest_pdf` should call.

    Args:
        pdf_path: path to the PDF file on disk
        source_name: human-readable book/source name for metadata
                     (defaults to the PDF's Title metadata, then filename)
    """
    pypdf_reader = PdfReader(pdf_path)

    if source_name is None:
        meta_title = (pypdf_reader.metadata or {}).get("/Title")
        source_name = meta_title or pdf_path.split("/")[-1]

    chunks: list[Chunk] = []
    last_recipe_title: Optional[str] = None

    with pdfplumber.open(pdf_path) as plumber_pdf:
        total = len(pypdf_reader.pages)
        for i in range(total):
            page_num = i + 1
            raw_text = pypdf_reader.pages[i].extract_text() or ""
            ptype = classify_page(raw_text)
            if ptype == "skip":
                continue

            chunk = Chunk(
                source=source_name,
                page=page_num,
                type=ptype,
                text=clean_body_text(raw_text),
            )

            if ptype == "recipe":
                own_title = extract_title_by_font(plumber_pdf.pages[i])
                if own_title:
                    chunk.title = own_title
                    chunk.title_inherited = False
                else:
                    chunk.title = last_recipe_title
                    chunk.title_inherited = True
                if chunk.title:
                    last_recipe_title = chunk.title

            chunks.append(chunk)

    return chunks

