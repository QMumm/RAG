import json
import math
import os
import subprocess
import sys
from pathlib import Path

import pytest

from rag_learning import evaluation as _evaluate
from rag_learning.models import TextPage
from rag_learning.providers import ProviderError

ROOT = Path(__file__).resolve().parents[1]
MANIFEST = ROOT / "data/evaluation/v1/manifest.json"


def test_precision_recall_and_ndcg_support_multiple_relevant_chunks():
    ranked = ["wrong", "relevant-b", "relevant-a", "other"]
    relevant = {"relevant-a", "relevant-b"}

    assert _evaluate.precision_at_k(ranked, relevant, 3) == 2 / 3
    assert _evaluate.recall_at_k(ranked, relevant, 3) == 1.0
    expected = (1 / math.log2(3) + 1 / math.log2(4)) / (1 + 1 / math.log2(3))
    assert _evaluate.ndcg_at_k(ranked, relevant, 3) == expected


def test_ranking_metrics_reports_hit_and_first_relevant_rank():
    scores = _evaluate.ranking_metrics(["noise", "target", "other"], {"target"}, 3)

    assert scores == {
        "precision": 1 / 3,
        "recall": 1.0,
        "ndcg": 1 / math.log2(3),
        "hit_rate": 1.0,
        "mrr": 0.5,
    }


def test_empty_relevance_is_explicitly_undefined_for_retrieval_scores():
    assert _evaluate.precision_at_k(["a"], set(), 3) == 0.0
    assert _evaluate.recall_at_k(["a"], set(), 3) == 0.0
    assert _evaluate.ndcg_at_k(["a"], set(), 3) == 0.0
    assert _evaluate.reciprocal_rank(["a"], set()) == 0.0


def test_duplicate_relevant_results_do_not_inflate_ndcg():
    assert _evaluate.ndcg_at_k(["a", "a", "a"], {"a"}, 3) == 1.0
    assert _evaluate.ranking_metrics(["a"], {"a"}, 0)["hit_rate"] == 0.0


def test_offline_cli_uses_versioned_dataset_and_writes_deterministic_report(tmp_path):
    report_path = tmp_path / "report.json"
    env = dict(os.environ, GENERATION_PROVIDER="invalid", EMBEDDING_PROVIDER="invalid")
    command = [
        sys.executable, str(ROOT / "scripts/evaluate.py"), "--lexical-only",
        "--output", str(report_path),
    ]
    first = subprocess.run(command, cwd=tmp_path, env=env, capture_output=True, text=True)
    assert first.returncode == 0, first.stderr
    serialized = report_path.read_bytes()
    report = json.loads(serialized)
    assert report["dataset"]["id"] == "rag-teaching-v1"
    assert report["dataset"]["queries"] == 35
    assert report["dataset"]["answerable"] == 29
    assert report["dataset"]["unanswerable"] == 6
    assert set(report["metrics"]) == {"bm25"}
    assert report["skipped"]["rerank"] == "not_enabled"
    answerable_rows = [row for row in report["results"] if row["answerable"]]
    for key, value in report["metrics"]["bm25"].items():
        assert value == sum(row["metrics"]["bm25"][key] for row in answerable_rows) / 29
    assert all(row["metrics"] is None for row in report["results"] if not row["answerable"])
    second = subprocess.run(command, cwd=tmp_path, env=env, capture_output=True, text=True)
    assert second.returncode == 0, second.stderr
    assert report_path.read_bytes() == serialized


def test_evaluation_limits_rerank_candidates_and_skips_disabled_reranking():
    dataset = _evaluate.load_dataset(MANIFEST)

    class Embedder:
        model = "fake-model"

        def embed(self, texts):
            return [[1.0, float(len(text) % 7), 2.0] for text in texts]

    class Reranker:
        def __init__(self):
            self.batch_sizes = []

        def score(self, query, documents):
            self.batch_sizes.append(len(documents))
            return [float(index) for index in range(len(documents))]

    options = _evaluate.EvaluationOptions(candidates=3)
    disabled = _evaluate.evaluate_dataset(dataset, options, embedder=Embedder())
    assert set(disabled["metrics"]) == {"bm25", "vector", "rrf"}
    assert disabled["skipped"] == {"rerank": "not_enabled"}
    reranker = Reranker()
    report = _evaluate.evaluate_dataset(dataset, options, embedder=Embedder(), reranker=reranker)
    assert len(reranker.batch_sizes) == 29
    assert all(0 < size <= 3 for size in reranker.batch_sizes)
    assert set(report["metrics"]) == {"bm25", "vector", "rrf", "rerank"}
    assert report["config"]["embedding_model"] == "fake-model"
    assert report["skipped"] == {}


@pytest.mark.parametrize("options", [
    _evaluate.EvaluationOptions(k=0),
    _evaluate.EvaluationOptions(candidates=2, k=3),
    _evaluate.EvaluationOptions(chunk_size=40, chunk_overlap=40),
    _evaluate.EvaluationOptions(rrf_k=-1),
])
def test_invalid_evaluation_options_are_rejected_before_model_calls(options):
    with pytest.raises(ValueError):
        _evaluate.evaluate_dataset(_evaluate.load_dataset(MANIFEST), options)


def test_evaluation_embedding_batches_preserve_alignment_and_validate_dimensions():
    calls = []

    class Embedder:
        def embed(self, texts):
            calls.append(list(texts))
            assert len(texts) <= 64
            return [[float(len(text)), 1.0] for text in texts]

    texts = [str(index) for index in range(130)]
    assert _evaluate._embed_batches(Embedder(), texts) == [
        [float(len(text)), 1.0] for text in texts
    ]
    assert [len(batch) for batch in calls] == [64, 64, 2]

    class InvalidEmbedder:
        def embed(self, texts):
            return [[1.0] if index == 0 else [1.0, 2.0] for index, _ in enumerate(texts)]

    with pytest.raises(ProviderError, match="dimensions"):
        _evaluate._embed_batches(InvalidEmbedder(), ["one", "two"])


def test_evaluation_cosine_handles_large_finite_values_and_query_dimension_changes():
    assert _evaluate._cosine([1e308, 1e308], [1e308, 1e308]) == pytest.approx(1.0)
    with pytest.raises(ProviderError, match="dimension"):
        _evaluate._cosine([1.0], [1.0, 2.0])


def test_all_unanswerable_dataset_has_no_fabricated_zero_average():
    dataset = _evaluate.EvaluationDataset(
        "unanswerable", 1, True,
        (_evaluate.EvaluationDocument("doc", "doc.txt", (TextPage("known text"),)),),
        (_evaluate.EvaluationQuery("q", "unrelated?", False, ()),), "0" * 64,
    )
    report = _evaluate.evaluate_dataset(dataset)
    assert report["metrics"] == {"bm25": None}
    assert report["results"] == [{"query_id": "q", "answerable": False, "metrics": None}]


def test_model_cli_uses_only_retrieval_providers_and_ignores_unused_generation_config(
    tmp_path, monkeypatch,
):
    import runpy

    from rag_learning import providers
    from rag_learning.config import Settings

    cli = runpy.run_path(str(ROOT / "scripts/evaluate.py"))["main"]
    monkeypatch.setattr(Settings, "from_env", classmethod(lambda cls, **kwargs: Settings(
        generation_provider="openai", openai_api_key="", rerank_provider="none",
    )))

    class Embedder:
        model = "fake-embedding"

        def embed(self, texts):
            return [[1.0, float(len(text)), 1.0] for text in texts]

    monkeypatch.setattr(providers, "create_embedder", lambda settings: Embedder())

    def must_not_initialize(settings):
        raise AssertionError("Unused provider was initialized")

    monkeypatch.setattr(providers, "create_generator", must_not_initialize)
    monkeypatch.setattr(providers, "create_reranker", must_not_initialize)
    report_path = tmp_path / "model-report.json"
    assert cli(["--output", str(report_path)]) == 0
    report = json.loads(report_path.read_text(encoding="utf-8"))
    assert set(report["metrics"]) == {"bm25", "vector", "rrf"}
    assert report["config"]["rerank_model"] is None
    assert report["skipped"] == {"rerank": "not_enabled"}


def test_cli_provider_failure_is_sanitized_and_does_not_write_report(
    tmp_path, monkeypatch, capsys,
):
    import runpy

    from rag_learning import providers
    from rag_learning.config import Settings

    cli = runpy.run_path(str(ROOT / "scripts/evaluate.py"))["main"]
    monkeypatch.setattr(Settings, "from_env", classmethod(lambda cls, **kwargs: Settings()))

    def fail(settings):
        raise ProviderError("https://private.example/download?key=private-token")

    monkeypatch.setattr(providers, "create_embedder", fail)
    report_path = tmp_path / "failed.json"
    assert cli(["--output", str(report_path)]) == 1
    assert not report_path.exists()
    captured = capsys.readouterr()
    assert "Check model availability" in captured.err
    assert "private.example" not in captured.err
    assert "private-token" not in captured.err