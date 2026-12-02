"""Extract clean, section-annotated text from PDFs.

Text is extracted per page with pypdf. Pages without a text layer (scanned PDFs) fall back
to OCR when the optional ``ocr`` extra is installed.
"""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass
from pathlib import Path

from pypdf import PdfReader

from research_assistant.models import Page

log = logging.getLogger(__name__)

# Numbered headings ("3 Method", "4.2 Results") or common unnumbered ones.
_HEADING = re.compile(
    r"^(?:(?P<num>\d{1,2}(?:\.\d{1,2}){0,2})\.?\s+(?P<title>[A-Z][A-Za-z0-9 ,:&\-/()]{2,80})"
    r"|(?P<named>Abstract|Introduction|Related Work|Background|Method(?:s|ology)?|Experiments?"
    r"|Results|Discussion|Conclusions?|Limitations|Acknowledg(?:e)?ments|References|Appendix))$"
)
STOP_SECTIONS = {"references", "acknowledgments", "acknowledgements"}


def clean_text(text: str) -> str:
    text = text.replace("­", "")  # soft hyphen
    text = re.sub(r"(\w)-\n(\w)", r"\1\2", text)  # de-hyphenate line breaks
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def _ocr_page(path: Path, page_number: int) -> str:
    try:
        import pytesseract
        from pdf2image import convert_from_path
    except ImportError:
        return ""
    images = convert_from_path(str(path), first_page=page_number, last_page=page_number)
    return pytesseract.image_to_string(images[0]) if images else ""


def extract_pages(path: Path, paper_id: str | None = None, ocr: bool = True) -> list[Page]:
    paper_id = paper_id or path.stem
    reader = PdfReader(str(path))
    pages: list[Page] = []
    for i, pdf_page in enumerate(reader.pages, start=1):
        text = pdf_page.extract_text() or ""
        if len(text.strip()) < 20 and ocr:
            text = _ocr_page(path, i) or text
            if not text.strip():
                log.warning("No text on %s page %d (install the 'ocr' extra for scans)", path, i)
        pages.append(Page(paper_id=paper_id, number=i, text=clean_text(text)))
    return pages


@dataclass
class Paragraph:
    page: int
    section: str
    text: str


def heading_of(line: str) -> str | None:
    line = line.strip()
    if len(line) > 90:
        return None
    m = _HEADING.match(line)
    if not m:
        return None
    if m.group("named"):
        return m.group("named")
    title = m.group("title").strip()
    # Reject lines that look like sentences or numeric table rows.
    if title.endswith(".") or sum(c.isdigit() for c in title) > len(title) // 3:
        return None
    return f"{m.group('num')} {title}"


def to_paragraphs(pages: list[Page], drop_references: bool = True) -> list[Paragraph]:
    """Split pages into paragraphs and tag each with the section it belongs to."""
    section = "Front matter"
    out: list[Paragraph] = []
    for page in pages:
        buf: list[str] = []
        for line in [*page.text.split("\n"), ""]:  # trailing "" flushes the last paragraph
            heading = heading_of(line)
            if heading or not line.strip():
                if buf:
                    out.append(Paragraph(page.number, section, " ".join(buf).strip()))
                    buf = []
                if heading:
                    section = heading
                continue
            buf.append(line.strip())

    if drop_references:
        kept, stopped = [], False
        for p in out:
            name = (
                p.section.split(" ", 1)[-1].lower() if p.section[0].isdigit() else p.section.lower()
            )
            if name in STOP_SECTIONS:
                stopped = True
            elif stopped and name.startswith("appendix"):
                stopped = False
            if not stopped:
                kept.append(p)
        out = kept
    return [p for p in out if len(p.text) > 1]
