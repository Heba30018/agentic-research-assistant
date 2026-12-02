from research_assistant.eval import dataset
from research_assistant.eval.metrics import (
    Judge,
    evidence_coverage,
    first_hit_rank,
    has_citation,
    mrr,
    recall_at_k,
)
from research_assistant.eval.run import retrieval_report, run_retrieval_experiment

from .conftest import CORPUS


def test_evidence_coverage_is_chunking_independent():
    ev = "the big transformer model achieves a BLEU score of 28.4"
    assert evidence_coverage(CORPUS[1].text, ev) == 1.0
    assert evidence_coverage(CORPUS[0].text, ev) < 0.5


def test_rank_metrics():
    ranks = [1, 3, None, 2]
    assert recall_at_k(ranks, 1) == 0.25
    assert recall_at_k(ranks, 5) == 0.75
    assert abs(mrr(ranks) - (1 + 1 / 3 + 0 + 1 / 2) / 4) < 1e-9
    assert first_hit_rank(CORPUS, "1706.03762", "BLEU score of 28.4") == 2
    assert first_hit_rank(CORPUS, "2005.11401", "BLEU score of 28.4") is None


def test_citation_detection():
    assert has_citation("It is 28.4 [1706.03762, p.8].")
    assert not has_citation("It is 28.4.")


def test_generate_keeps_only_grounded_questions(scripted, tmp_path):
    good = {
        "usable": True,
        "question": "What BLEU does the big Transformer reach on WMT14 En-De?",
        "answer": "28.4 BLEU.",
        "evidence": "the big transformer model achieves a BLEU score of 28.4",
    }
    hallucinated = {
        "usable": True,
        "question": "Q?",
        "answer": "A",
        "evidence": "a sentence that is nowhere in the passage at all",
    }
    unusable = {"usable": False}
    llm = scripted(structured=[hallucinated, good, unusable] + [unusable] * 10)
    long_chunks = [c.model_copy(update={"text": c.text * 4}) for c in CORPUS]
    items = dataset.generate(llm, long_chunks, target=5)
    assert len(items) == 1 and items[0].reference_answer == "28.4 BLEU."

    path = tmp_path / "qa.jsonl"
    dataset.save(items, path)
    assert dataset.load(path) == items


def test_judge_parses_scores(scripted):
    llm = scripted(structured=[{"correctness": 5, "faithfulness": 4, "reasoning": "fine"}])
    s = Judge(llm).score("q", "ref", "ans", CORPUS[:1])
    assert (s.correctness, s.faithfulness) == (5, 4)


def test_retrieval_experiment_end_to_end(settings):
    items = [
        dataset.EvalItem(
            id="q0",
            question="What BLEU score on WMT 2014 English-to-German?",
            reference_answer="28.4",
            evidence="achieves a BLEU score of 28.4",
            paper_id="1706.03762",
            source_chunk_id="p1::1",
        ),
        dataset.EvalItem(
            id="q1",
            question="How does LoRA reduce trainable parameters?",
            reference_answer="rank decomposition",
            evidence="injects trainable rank decomposition matrices into each layer",
            paper_id="2106.09685",
            source_chunk_id="p3::0",
        ),
    ]
    rows = run_retrieval_experiment(
        settings, items, ["section", "fixed"], ["bm25", "hybrid"], [False]
    )
    assert len(rows) == 2  # 'fixed' index does not exist and is skipped
    assert all(r.recall_at_5 == 1.0 for r in rows)
    assert "| section | hybrid" in retrieval_report(rows)


def test_agent_experiment_aggregates_and_survives_failures(service, scripted, settings, tmp_path):
    from research_assistant.agent import ResearchAgent
    from research_assistant.eval.run import agent_report, run_agent_experiment

    from .conftest import answer, tool_call

    def boom(_):
        raise RuntimeError("timeout")

    llm = scripted(
        [tool_call("search_papers", {"query": "BLEU"}), answer("28.4 [1706.03762, p.8]"), boom]
    )
    judge = Judge(scripted(structured=[{"correctness": 5, "faithfulness": 5, "reasoning": "ok"}]))
    items = [
        dataset.EvalItem(
            id=f"q{i}",
            question="BLEU?",
            reference_answer="28.4",
            evidence="28.4",
            paper_id="1706.03762",
            source_chunk_id="p1::1",
        )
        for i in range(2)
    ]
    [row] = run_agent_experiment(
        settings, items, {"m": ResearchAgent(llm, service)}, judge, tmp_path
    )
    assert row.n == 2 and row.correct_rate == 0.5 and row.citation_rate == 0.5
    assert row.avg_tool_calls == 0.5
    assert (tmp_path / "agent_m.json").exists()
    assert "| m | 50.0% |" in agent_report([row])
