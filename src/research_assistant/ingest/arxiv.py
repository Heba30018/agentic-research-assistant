"""Search arXiv through its public Atom API and download paper PDFs."""

from __future__ import annotations

import json
import time
import xml.etree.ElementTree as ET
from pathlib import Path

import httpx

from research_assistant.models import Paper

API_URL = "https://export.arxiv.org/api/query"
ATOM = "{http://www.w3.org/2005/Atom}"
# arXiv asks clients to wait ~3 seconds between requests.
REQUEST_DELAY_S = 3.0


def parse_feed(xml_text: str) -> list[Paper]:
    root = ET.fromstring(xml_text)
    papers: list[Paper] = []
    for entry in root.findall(f"{ATOM}entry"):
        raw_id = (entry.findtext(f"{ATOM}id") or "").rsplit("/abs/", 1)[-1]
        arxiv_id = raw_id.split("v")[0] if "v" in raw_id else raw_id
        pdf_url = ""
        for link in entry.findall(f"{ATOM}link"):
            if link.get("title") == "pdf":
                pdf_url = link.get("href", "")
        papers.append(
            Paper(
                arxiv_id=arxiv_id,
                title=" ".join((entry.findtext(f"{ATOM}title") or "").split()),
                authors=[a.findtext(f"{ATOM}name") or "" for a in entry.findall(f"{ATOM}author")],
                abstract=" ".join((entry.findtext(f"{ATOM}summary") or "").split()),
                published=(entry.findtext(f"{ATOM}published") or "")[:10],
                pdf_url=pdf_url or f"https://arxiv.org/pdf/{arxiv_id}",
            )
        )
    return papers


def search(query: str, max_results: int = 20, client: httpx.Client | None = None) -> list[Paper]:
    params = {
        "search_query": query,
        "start": 0,
        "max_results": max_results,
        "sortBy": "relevance",
    }
    own = client is None
    client = client or httpx.Client(timeout=60, follow_redirects=True)
    try:
        resp = client.get(API_URL, params=params)
        resp.raise_for_status()
        return parse_feed(resp.text)
    finally:
        if own:
            client.close()


def fetch_by_ids(ids: list[str], client: httpx.Client | None = None) -> list[Paper]:
    own = client is None
    client = client or httpx.Client(timeout=60, follow_redirects=True)
    try:
        resp = client.get(API_URL, params={"id_list": ",".join(ids), "max_results": len(ids)})
        resp.raise_for_status()
        return parse_feed(resp.text)
    finally:
        if own:
            client.close()


# A default corpus of well-known LLM, retrieval and agent papers.
PRESET_LLM_RAG = [
    "1706.03762",
    "1810.04805",
    "2005.14165",
    "2203.02155",
    "2307.09288",  # foundations
    "2005.11401",
    "2004.04906",
    "2007.01282",
    "2112.09118",
    "2004.12832",  # retrieval / RAG
    "2212.10496",
    "2310.11511",
    "2401.15884",
    "2404.16130",
    "2312.10997",
    "2307.03172",
    "2104.08663",
    "2309.15217",
    "2306.05685",  # long context / evaluation
    "2201.11903",
    "2203.11171",
    "2305.10601",
    "2210.03629",
    "2302.04761",  # reasoning / agents
    "2303.11366",
    "2308.11432",
    "2310.06770",
    "2106.09685",
    "2305.14314",
    "2009.03300",  # fine-tuning / benchmarks
]


def download(papers: list[Paper], dest: Path) -> list[Path]:
    """Download PDFs into ``dest`` and write a ``catalog.json`` with paper metadata."""
    dest.mkdir(parents=True, exist_ok=True)
    catalog_path = dest / "catalog.json"
    catalog: dict[str, dict] = {}
    if catalog_path.exists():
        catalog = json.loads(catalog_path.read_text())

    paths: list[Path] = []
    with httpx.Client(timeout=120, follow_redirects=True) as client:
        for i, paper in enumerate(papers):
            path = dest / f"{paper.arxiv_id.replace('/', '_')}.pdf"
            if not path.exists():
                if i:
                    time.sleep(REQUEST_DELAY_S)
                resp = client.get(paper.pdf_url)
                resp.raise_for_status()
                path.write_bytes(resp.content)
            catalog[paper.arxiv_id] = paper.model_dump()
            paths.append(path)
    catalog_path.write_text(json.dumps(catalog, indent=2))
    return paths


def load_catalog(papers_dir: Path) -> dict[str, Paper]:
    path = papers_dir / "catalog.json"
    if not path.exists():
        return {}
    return {k: Paper(**v) for k, v in json.loads(path.read_text()).items()}
