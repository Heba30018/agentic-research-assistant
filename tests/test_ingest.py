from research_assistant.ingest.arxiv import parse_feed
from research_assistant.ingest.chunking import chunk_paragraphs
from research_assistant.ingest.parse import (
    Paragraph,
    clean_text,
    extract_pages,
    heading_of,
    to_paragraphs,
)

FEED = """<?xml version="1.0" encoding="UTF-8"?>
<feed xmlns="http://www.w3.org/2005/Atom">
  <entry>
    <id>http://arxiv.org/abs/1706.03762v7</id>
    <published>2017-06-12T17:57:34Z</published>
    <title>Attention Is All
      You Need</title>
    <summary>The dominant sequence transduction models...</summary>
    <author><name>Ashish Vaswani</name></author>
    <author><name>Noam Shazeer</name></author>
    <link title="pdf" href="http://arxiv.org/pdf/1706.03762v7" rel="related"/>
  </entry>
</feed>"""


def test_parse_feed():
    [p] = parse_feed(FEED)
    assert p.arxiv_id == "1706.03762"
    assert p.title == "Attention Is All You Need"
    assert p.authors == ["Ashish Vaswani", "Noam Shazeer"]
    assert p.published == "2017-06-12"
    assert p.pdf_url.endswith("1706.03762v7")


def test_clean_text_dehyphenates_and_squeezes():
    assert clean_text("trans-\nformer   model\n\n\n\nnext") == "transformer model\n\nnext"


def test_heading_detection():
    assert heading_of("3 Model Architecture") == "3 Model Architecture"
    assert heading_of("4.2 Results on WMT") == "4.2 Results on WMT"
    assert heading_of("References") == "References"
    assert heading_of("3 We train the model for three days.") is None
    assert heading_of("12 34 56 78 90 12") is None


def test_pdf_to_paragraphs_tracks_sections_and_drops_references(sample_pdf):
    pages = extract_pages(sample_pdf, "2401.00001", ocr=False)
    assert [p.number for p in pages] == [1, 2]
    paras = to_paragraphs(pages)
    sections = [p.section for p in paras]
    assert "1 Introduction" in sections and "2 Method" in sections
    assert not any("Someone" in p.text for p in paras)  # reference list removed
    intro = next(p for p in paras if p.section == "1 Introduction")
    assert "systems" in intro.text  # hyphenation across lines repaired


def _paras():
    return [
        Paragraph(1, "1 Intro", "Alpha sentence one. " * 10),
        Paragraph(1, "1 Intro", "Beta sentence two. " * 10),
        Paragraph(2, "2 Method", "Gamma sentence three. " * 10),
    ]


def test_section_chunks_never_cross_sections():
    chunks = chunk_paragraphs(_paras(), "x", "T", "section", size=500, overlap=100)
    assert all(c.text.startswith("[T | ") for c in chunks)
    for c in chunks:
        assert not ("Alpha" in c.text and "Gamma" in c.text)
    assert {c.section for c in chunks} == {"1 Intro", "2 Method"}
    assert next(c for c in chunks if c.section == "2 Method").page == 2


def test_recursive_chunks_respect_size_and_overlap():
    chunks = chunk_paragraphs(_paras(), "x", "T", "recursive", size=450, overlap=250)
    assert all(len(c.text) <= 450 for c in chunks)
    # overlap: consecutive chunks share a paragraph
    assert any(
        "Beta" in a.text and "Beta" in b.text for a, b in zip(chunks, chunks[1:], strict=False)
    )


def test_fixed_chunks_cover_text_with_pages():
    chunks = chunk_paragraphs(_paras(), "x", "T", "fixed", size=200, overlap=50)
    assert all(len(c.text) <= 200 for c in chunks)
    assert chunks[0].page == 1 and chunks[-1].page == 2
    assert len({c.id for c in chunks}) == len(chunks)
