import pytest

from research_assistant.index.embeddings import HashingEmbedder
from research_assistant.index.store import ChunkIndex
from research_assistant.retrieval.rerank import LLMReranker
from research_assistant.retrieval.retriever import Retriever, reciprocal_rank_fusion


def test_rrf_rewards_agreement():
    fused = reciprocal_rank_fusion([[1, 2, 3], [3, 1, 4]])
    assert [i for i, _ in fused][:2] == [1, 3]
    assert {i for i, _ in fused} == {1, 2, 3, 4}


@pytest.mark.parametrize("mode", ["bm25", "dense", "hybrid"])
def test_modes_find_the_obvious_chunk(index, embedder, mode):
    r = Retriever(index, embedder, mode=mode, top_k=2)
    hits = r.retrieve("BLEU score WMT 2014 English-to-German translation")
    assert hits[0].chunk.id == "p1::1"
    assert hits[0].source == mode


def test_paper_filter(index, embedder):
    hits = Retriever(index, embedder, top_k=4).retrieve("model", paper_id="2106.09685")
    assert hits and all(h.chunk.paper_id == "2106.09685" for h in hits)


def test_reranker_reorders_candidates(index, embedder, scripted):
    llm = scripted(structured=[{"scores": [0, 0, 9, 0]}])
    r = Retriever(index, embedder, mode="hybrid", reranker=LLMReranker(llm), candidate_k=4, top_k=1)
    first_stage = Retriever(index, embedder, mode="hybrid", candidate_k=4).retrieve("x", k=4)
    [top] = r.retrieve("x")
    assert top.source == "rerank"
    assert top.chunk.id == first_stage[2].chunk.id


def test_index_roundtrip(tmp_path, index):
    index.save(tmp_path)
    loaded = ChunkIndex.load(tmp_path)
    assert [c.id for c in loaded.chunks] == [c.id for c in index.chunks]
    assert loaded.embeddings.shape == index.embeddings.shape


def test_embedder_mismatch_is_rejected(index):
    with pytest.raises(ValueError, match="rebuild the index"):
        Retriever(index, HashingEmbedder(dim=64))


def test_llm_and_embedder_use_configured_endpoint():
    from research_assistant.config import Settings
    from research_assistant.service import build_embedder, build_llm

    s = Settings(
        openai_base_url="http://localhost:11434/v1",
        embedding_model="nomic-embed-text",
        _env_file=None,
    )
    llm = build_llm("qwen2.5:7b", s)
    assert str(llm.openai_api_base).startswith("http://localhost:11434")
    emb = build_embedder(s)
    assert str(emb.client.base_url).startswith("http://localhost:11434")
    assert emb.name == "nomic-embed-text"
