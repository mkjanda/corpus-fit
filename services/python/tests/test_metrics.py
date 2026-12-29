"""Tests for training and retrieval statistics."""

from __future__ import annotations

import io
import json
import os
import sys
import tempfile
import unittest
from contextlib import ExitStack, redirect_stderr, redirect_stdout
from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from corpusfit import COARSE_DIM, MANIFOLD_DIM  # noqa: E402
from corpusfit import metrics  # noqa: E402
from corpusfit.autoencoder import Autoencoder  # noqa: E402
from corpusfit.fit import FitResult, fine_tune_corpus, fit_corpus  # noqa: E402
from corpusfit.fit import main as fit_main  # noqa: E402
from corpusfit.ingest import IngestResult  # noqa: E402
from corpusfit.pca import PCAProjection  # noqa: E402
from corpusfit.pipeline import (  # noqa: E402
    BuildResult,
    _emit_fit_event,
    ask_collection,
    build_collection,
    increment_collection,
)
from corpusfit.project import encoder_path, stepdown_encoder_path  # noqa: E402
from corpusfit.retrieve import (  # noqa: E402
    QuestionChunk,
    RetrieveResult,
    result_to_dict,
    retrieve,
)
from corpusfit.retrieve import main as retrieve_main  # noqa: E402

DIM = 300


def _vectors(count: int, dim: int = DIM, seed: int = 0, rank: int = 6) -> np.ndarray:
    rng = np.random.default_rng(seed)
    basis = np.random.default_rng(99 + dim).normal(size=(rank, dim))
    data = rng.normal(size=(count, rank)) @ basis + 0.05 * rng.normal(size=(count, dim))
    return data / np.linalg.norm(data, axis=1, keepdims=True)


def _conn() -> MagicMock:
    conn = MagicMock()
    conn.corpusfit_paramstyle = "qmark"
    conn.cursor.return_value.__enter__.return_value.fetchone.return_value = (0,)
    conn.cursor.return_value.__exit__.return_value = False
    return conn


def _strict_json(value) -> str:
    return json.dumps(value, allow_nan=False)


class MetricFunctionTests(unittest.TestCase):
    def test_sampling_is_bounded_and_deterministic(self) -> None:
        np.testing.assert_array_equal(metrics.sample_indices(5, 10), np.arange(5))
        sample = metrics.sample_indices(10_000, 100)
        self.assertEqual(sample.shape, (100,))
        self.assertEqual(np.unique(sample).shape, (100,))
        self.assertTrue(sample.min() >= 0 and sample.max() < 10_000)
        np.testing.assert_array_equal(sample, metrics.sample_indices(10_000, 100))

    def test_variance_and_pca(self) -> None:
        data = _vectors(400, dim=40, rank=3)
        baseline = metrics.mean_predictor_mse(data)
        self.assertAlmostEqual(baseline, float(np.mean((data - data.mean(0)) ** 2)))
        self.assertAlmostEqual(metrics.variance_explained(baseline / 4, baseline), 0.75)
        self.assertIsNone(metrics.variance_explained(1.0, 0.0))
        for subset in (data, data[:10]):
            pca = PCAProjection.fit(subset, output_dim=2)
            centered = subset - subset.mean(0)
            sv = np.linalg.svd(centered, compute_uv=False) ** 2
            self.assertAlmostEqual(pca.explained_variance_ratio, sv[:2].sum() / sv.sum())

    def test_neighbor_recall_and_anisotropy(self) -> None:
        data = _vectors(300, dim=30)
        same = metrics.neighbor_recall(data, data)
        self.assertAlmostEqual(same["neighbor_recall_at_10"], 1.0)
        self.assertAlmostEqual(same["neighbor_recall_at_100"], 1.0)
        noise = np.random.default_rng(1).normal(size=(300, 30))
        self.assertLess(metrics.neighbor_recall(data, noise)["neighbor_recall_at_10"], 0.2)
        self.assertIsNone(metrics.neighbor_recall(data[:1], data[:1])["neighbor_recall_at_10"])

        flat = np.ones((20, 8))
        stats = metrics.anisotropy_stats(flat)
        self.assertAlmostEqual(stats["random_pair_cosine"], 1.0, places=5)
        self.assertAlmostEqual(stats["shared_mean_length"], 1.0, places=5)
        self.assertLess(metrics.anisotropy_stats(noise)["shared_mean_length"], 0.3)

    def test_pca_component_diagnostics(self) -> None:
        variance = np.array([5.0, 3.0, 2.0])
        self.assertEqual(metrics.components_for_variance(variance, 10.0, 0.8), 2)
        self.assertIsNone(metrics.components_for_variance(variance[:1], 10.0, 0.8))
        model = PCAProjection.fit(_vectors(80, dim=20), output_dim=8)
        self.assertAlmostEqual(metrics.subspace_overlap(model, model), 1.0)
        empty = PCAProjection.fit(_vectors(1, dim=20), output_dim=8)
        self.assertIsNone(metrics.subspace_overlap(empty, model))

    def test_warning_thresholds(self) -> None:
        large = {"config": {"corpus_chunks": 20_000}, "neighbor_pool_size": 20_000}
        self.assertEqual(metrics.fit_warnings({**large, "neighbor_recall_at_200": 0.95}), [])
        warnings = metrics.fit_warnings({**large, "neighbor_recall_at_200": 0.3})
        self.assertEqual(len(warnings), 1)
        self.assertIn("recall@200", warnings[0])
        small = {"config": {"corpus_chunks": 500}, "neighbor_pool_size": 500}
        self.assertEqual(metrics.fit_warnings({**small, "neighbor_recall_at_200": 0.3}), [])

    def test_ranking_stats(self) -> None:
        ids = list(range(10, 40))
        s256 = np.linspace(0.9, 0.5, 30)
        sfull = s256[::-1].copy()
        stats = metrics.ranking_stats(ids, s256, sfull, np.array([29, 28]), 0.45)
        self.assertEqual(stats["kept_rank_256"], [30, 29])
        self.assertEqual(stats["worst_kept_rank_256"], 30)
        self.assertAlmostEqual(stats["rank_correlation"], -1.0)
        self.assertAlmostEqual(stats["score_256_min"], 0.5)
        self.assertAlmostEqual(stats["score_256_max"], 0.9)
        self.assertAlmostEqual(stats["kept_margin_256_min"], 0.05)
        self.assertAlmostEqual(stats["keep_cutoff"], sfull[28])
        self.assertEqual(len(metrics.retrieval_warnings(stats)), 1)
        healthy = metrics.ranking_stats(ids, s256, s256, np.array([0, 1]), 0.45)
        self.assertAlmostEqual(healthy["rank_correlation"], 1.0)
        self.assertEqual(metrics.retrieval_warnings(healthy), [])

        topk = {**metrics.ranking_stats(ids, s256, sfull, np.array([29]), None), "candidate_limit_256": 200}
        self.assertAlmostEqual(topk["candidate_cutoff_256"], 0.5)
        self.assertAlmostEqual(topk["kept_margin_256_min"], 0.0)
        self.assertIn("PCA-256", metrics.retrieval_warnings(topk)[0])

    def test_non_finite_values_stay_json_safe(self) -> None:
        self.assertIsNone(metrics.variance_explained(float("nan"), 1.0))
        self.assertIsNone(metrics.spearman(np.ones(3), np.arange(3.0)))

    def test_diagnostics_failure_is_contained(self) -> None:
        def boom():
            raise RuntimeError("secret-token")

        with self.assertLogs(metrics.LOGGER, "WARNING") as logs:
            self.assertEqual(metrics.safely("probe", boom, "fallback"), "fallback")
        self.assertNotIn("secret-token", "\n".join(logs.output))


class TrainingStatsTests(unittest.TestCase):
    def _fit(self, root: Path, events=None) -> FitResult:
        data = _vectors(30)
        with patch("corpusfit.fit.load_chunk_vectors", return_value=(list(range(30)), data)):
            return fit_corpus(
                7,
                connection=_conn(),
                encoder_root=root,
                on_progress=None if events is None else events.append,
            )

    def test_fit_corpus_stats_and_events(self) -> None:
        events: list[dict] = []
        with tempfile.TemporaryDirectory() as tmp:
            with (
                patch.dict(os.environ, {"VOYAGE_API_KEY": "sk-hidden-value"}),
                self.assertLogs(metrics.LOGGER, "INFO") as logs,
            ):
                result = self._fit(Path(tmp), events)
            stats = result.stats
            self.assertEqual(stats["config"]["method"], "pca")
            self.assertEqual(stats["config"]["centering"], "mean")
            self.assertEqual(stats["config"]["corpus_id"], 7)
            self.assertEqual(stats["config"]["max_components"], 29)
            self.assertEqual(stats["fitted_components"], 29)
            self.assertEqual(stats["padded_components"], MANIFOLD_DIM - 29)
            self.assertAlmostEqual(stats["variance_explained"], 1.0, places=6)
            for key in (
                "mean_predictor_mse", "final_mse", "variance_explained", "components_for_80pct",
                "random_pair_cosine", "shared_mean_length", "neighbor_recall_at_10",
                "neighbor_recall_at_100", "neighbor_recall_at_200", "train_ms", "project_ms",
                "warnings",
            ):
                self.assertIn(key, stats)
                self.assertIsNotNone(stats[key], key)
            text = _strict_json(stats) + _strict_json(events) + "\n".join(logs.output)
        self.assertNotIn("sk-hidden-value", text)
        self.assertNotIn(tmp, "\n".join(logs.output))
        self.assertIn("method=pca", text)
        summaries = [e for e in events if e["message"].startswith("Fit stats")]
        self.assertEqual([e["stage"] for e in summaries], ["project"])
        for event in summaries:
            self.assertEqual(event["level"], "warn" if event["stats"]["warnings"] else "info")

        forwarded: list[dict] = []
        for event in events:
            _emit_fit_event(forwarded.append, event)
        percents = [e["percent"] for e in forwarded]
        self.assertEqual(percents, sorted(percents))
        summary = next(e for e in forwarded if e["message"].startswith("Fit stats"))
        self.assertEqual(summary["stats"], summaries[0]["stats"])

    def test_single_chunk_stats_are_json_safe(self) -> None:
        with tempfile.TemporaryDirectory() as tmp, patch(
            "corpusfit.fit.load_chunk_vectors", return_value=([1], _vectors(1))
        ):
            result = fit_corpus(7, connection=_conn(), encoder_root=Path(tmp))
        self.assertEqual(result.stats["fitted_components"], 0)
        self.assertIsNone(result.stats["variance_explained"])
        _strict_json(result.stats)

    def test_fine_tune_stats(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self._fit(root)
            data = _vectors(36, seed=4)
            flags = [False] * 30 + [True] * 6
            with patch(
                "corpusfit.fit.load_chunk_vectors_with_projection",
                return_value=(list(range(36)), data, flags),
            ):
                result = fine_tune_corpus(7, connection=_conn(), encoder_root=root)
                with patch.object(PCAProjection, "same_as", return_value=True):
                    partial = fine_tune_corpus(7, connection=_conn(), encoder_root=root)
        stats = result.stats
        self.assertTrue(stats["config"]["incremental"])
        self.assertEqual(stats["config"]["corpus_chunks"], 36)
        self.assertEqual(stats["config"]["new_chunks"], 6)
        self.assertLess(stats["previous_variance_explained"], stats["variance_explained"])
        self.assertGreater(stats["subspace_overlap"], 0)
        self.assertIsNotNone(stats["mean_shift"])
        self.assertIn("subspace_overlap=", stats["summary"])
        self.assertFalse(partial.encoder_changed)
        self.assertEqual(partial.stats["neighbor_pool_size"], 36)

    def test_fit_cli_prints_stats(self) -> None:
        result = FitResult(
            corpus_id=3, chunk_count=5, reconstruction_loss=0.1, encoder_path=Path("3.npz"),
            stats={"variance_explained": 0.04, "fitted_components": 4, "warnings": ["low"]},
        )
        out = io.StringIO()
        with patch("corpusfit.fit.fit_collections", return_value=[result]), redirect_stdout(out):
            self.assertEqual(fit_main(["--corpus-id", "3"]), 0)
        text = out.getvalue()
        self.assertIn("var_explained=4.0% components=4/256", text)
        self.assertIn("warning: corpus_id=3 stage=256 low", text)


class PipelineStatsTests(unittest.TestCase):
    def test_adapter_honors_level_and_default(self) -> None:
        events: list[dict] = []
        _emit_fit_event(events.append, {"stage": "project", "level": "warn", "stats": {"a": 1}})
        _emit_fit_event(events.append, {"stage": "train", "message": "x"})
        self.assertEqual((events[0]["level"], events[0]["stats"]), ("warn", {"a": 1}))
        self.assertEqual(events[1]["level"], "debug")
        self.assertNotIn("stats", events[1])

    def test_build_and_increment_carry_stats(self) -> None:
        fit = FitResult(
            corpus_id=14, chunk_count=4, reconstruction_loss=0.1, encoder_path=Path("14.npz"),
            stats={"variance_explained": 0.25},
        )
        count = type("Count", (), {"filename": "d.md", "pages": 1, "detail": "1"})()
        with tempfile.TemporaryDirectory() as tmp, ExitStack() as stack:
            root = Path(tmp)
            doc = root / "d.md"
            doc.write_text("# T\n\nBody.\n", encoding="utf-8")
            encoder_path(root, "14").write_bytes(b"x")
            values = {
                "connect": MagicMock(), "encoder_dir": root, "corpus_session_id": "s",
                "corpus_stored_page_count": 1, "corpus_document_count": 1,
                "ensure_document_page_count": None, "ensure_chunks_vector_full": None,
                "qwen_reachable": False,
                "measure_files": ([count], 1), "load_cleaned_markdown": ("d.md", "# T\n\nB."),
                "ingest_markdown": IngestResult(corpus_id=14, document_id=1, filename="d.md", chunk_count=4),
                "fit_corpus": fit, "fine_tune_corpus": fit,
            }
            for name, value in values.items():
                stack.enter_context(patch(f"corpusfit.pipeline.{name}", return_value=value))
            stack.enter_context(patch("corpusfit.embed.voyage_configured", return_value=False))
            for run in (
                lambda ev: build_collection([doc], session_id="s", on_progress=ev),
                lambda ev: increment_collection([doc], corpus_id=14, session_id="s", on_progress=ev),
            ):
                events: list[dict] = []
                result = run(events.append)
                self.assertEqual(result.stats, fit.stats)
                self.assertIn("var_explained=25.0%", events[-1]["message"])

    def test_done_events_include_stats(self) -> None:
        from fastapi.testclient import TestClient

        from corpusfit.app import app

        built = BuildResult(
            corpus_id=99, document_count=1, chunk_count=3, page_count=1,
            reconstruction_loss=0.01, stub_embeddings=True, elapsed_ms=1, stats={"a": 1},
        )
        client = TestClient(app)
        with (
            patch("corpusfit.app.build_collection", return_value=built),
            patch("corpusfit.app.increment_collection", return_value=built),
        ):
            for path, data in (
                ("/collections/build", {"session_id": "s"}),
                ("/collections/increment", {"session_id": "s", "corpus_id": "99"}),
            ):
                res = client.post(path, data=data, files=[("files", ("d.md", b"# D\n", "text/markdown"))])
                done = json.loads(res.text.strip().splitlines()[-1])
                self.assertEqual(done["stats"], {"a": 1})

    def test_ask_separates_retrieval_and_answer_time(self) -> None:
        result = RetrieveResult(
            corpus_id=1, question="q", question_chunks=(), corpus_chunk_count=10,
            candidate_count=0, keep_count=0, hits=(),
            stats={"timings_ms": {"embed": 1.0}, "empty_reason": "no_256d_candidates"},
        )
        rewrite = {"rewrite_used": True, "rewrite_fallback": None, "rewrite_model": "m"}
        with (
            patch("corpusfit.embed.voyage_configured", return_value=False),
            patch("corpusfit.pipeline.qwen_reachable", return_value=False),
            patch("corpusfit.pipeline.claude_configured", return_value=False),
            patch("corpusfit.pipeline.retrieve", return_value=result),
            patch("corpusfit.pipeline.rewrite_from_passages", return_value=rewrite),
        ):
            payload = ask_collection("q", corpus_source="britannica", session_id="sid-secret")
        timings = payload["stats"]["timings_ms"]
        self.assertEqual(timings["embed"], 1.0)
        self.assertIn("retrieval", timings)
        self.assertIn("answer", timings)
        self.assertNotIn("answer", result.stats["timings_ms"])
        self.assertIn("answer=", payload["stats"]["summary"])
        self.assertTrue(payload["stats"]["warnings"])
        self.assertNotIn("sid-secret", _strict_json(payload))


class RetrievalStatsTests(unittest.TestCase):
    def setUp(self) -> None:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        model = Autoencoder(device="cpu", input_dim=DIM)
        model.discard_decoder()
        model.save_encoder(encoder_path(self.root, "8"))
        stepdown_encoder_path(self.root, "8", COARSE_DIM).write_bytes(b"x")
        self.q_full = np.eye(1, DIM)[0]
        self.q_256 = np.eye(1, MANIFOLD_DIM)[0]
        self.full = {}
        self.c256 = []
        for i in range(10):
            v = np.zeros(DIM)
            v[0] = 0.9 - i * 0.03
            v[1] = np.sqrt(1 - v[0] ** 2)
            self.full[i] = v
            w = np.zeros(MANIFOLD_DIM)
            w[0] = 0.95 - i * 0.05
            w[2] = np.sqrt(1 - w[0] ** 2)
            self.c256.append(w)

    def _retrieve(self, **kwargs):
        stack = ExitStack()
        self.addCleanup(stack.close)
        stack.enter_context(patch(
            "corpusfit.retrieve.project_vectors", return_value=self.q_256.reshape(1, -1)
        ))
        stack.enter_context(patch(
            "corpusfit.retrieve.load_chunk_vectors_1500",
            side_effect=lambda conn, ids, expected_dim=None: {i: self.full[i] for i in ids},
        ))
        return retrieve(
            "private question words", 8, connection=_conn(), encoder_root=self.root,
            embed_fn=lambda texts: [self.q_full.tolist()], **kwargs,
        )

    def _small_corpus(self):
        ids = list(range(10))
        stack = ExitStack()
        stack.enter_context(patch("corpusfit.retrieve.count_corpus_chunks", return_value=(10, 0, True)))
        stack.enter_context(patch(
            "corpusfit.retrieve.load_corpus_vector_256",
            return_value=(ids, [1] * 10, ["body"] * 10, [None] * 10, np.vstack(self.c256)),
        ))
        return stack

    def test_two_stage_stats(self) -> None:
        with self._small_corpus(), self.assertLogs(metrics.LOGGER, "INFO") as logs:
            result = self._retrieve(manifold_threshold=0.6, tiered_chunk_threshold=100)
        stats = result.stats
        self.assertEqual(result.candidate_count, 8)
        self.assertAlmostEqual(stats["pass_fraction_256"], 0.8)
        self.assertIsNone(stats["pass_fraction_32"])
        self.assertEqual(stats["question_nonzero_256_units"], 1.0)
        self.assertEqual(stats["kept_rank_256"], list(range(1, result.keep_count + 1)))
        self.assertAlmostEqual(stats["rank_correlation"], 1.0)
        self.assertAlmostEqual(stats["keep_cutoff"], result.hits[-1].similarity_1500)
        for key in ("embed", "project_256", "count_chunks", "filter_256", "load_full", "score_full", "total"):
            self.assertIn(key, stats["timings_ms"])
        self.assertIs(result_to_dict(result)["stats"], stats)
        logged = "\n".join(logs.output) + _strict_json(stats)
        self.assertNotIn("private question", logged)
        self.assertEqual(sum("Retrieval stats" in line for line in logs.output), 1)

        out = io.StringIO()
        with patch("corpusfit.retrieve.retrieve", return_value=result), redirect_stdout(out):
            self.assertEqual(retrieve_main(["--corpus-id", "8", "--question", "q"]), 0)
        self.assertIn("stats legacy=autoencoder pass256=80.00%", out.getvalue())

    def test_empty_256_stage(self) -> None:
        with self._small_corpus():
            result = self._retrieve(manifold_threshold=0.99, tiered_chunk_threshold=100)
        self.assertEqual(result.stats["empty_reason"], "no_256d_candidates")
        self.assertEqual(result.stats["pass_fraction_256"], 0.0)
        err = io.StringIO()
        with (
            patch("corpusfit.retrieve.retrieve", return_value=result),
            redirect_stdout(io.StringIO()),
            redirect_stderr(err),
        ):
            retrieve_main(["--corpus-id", "8", "--question", "q"])
        self.assertIn("256-d stage returned no candidates", err.getvalue())

    def _tiered(self, coarse):
        def project(chunks, path):
            return [
                QuestionChunk(c.body, c.offset, c.vector_1500, c.vector_256, vector_32=np.ones(COARSE_DIM))
                for c in chunks
            ]

        with (
            patch("corpusfit.retrieve.count_corpus_chunks", return_value=(10, 10, True)),
            patch("corpusfit.retrieve.project_question_to_32", side_effect=project),
            patch("corpusfit.retrieve.filter_corpus_vector_32_sql", return_value=coarse),
            patch(
                "corpusfit.retrieve.filter_candidates_vector_256_sql",
                return_value=([(0, 0.9), (1, 0.8)], {0: (1, "b", None), 1: (1, "b", None)}),
            ),
        ):
            return self._retrieve(tiered_chunk_threshold=5)

    def test_tiered_stats(self) -> None:
        stats = self._tiered([(i, 0.95) for i in range(5)]).stats
        self.assertAlmostEqual(stats["pass_fraction_32"], 0.5)
        self.assertAlmostEqual(stats["pass_fraction_256"], 0.2)
        self.assertIn("project_32", stats["timings_ms"])
        self.assertIn("filter_32", stats["timings_ms"])
        self.assertEqual(stats["worst_kept_rank_256"], 2)

        empty = self._tiered([]).stats
        self.assertEqual(empty["empty_reason"], "no_32d_candidates")
        self.assertEqual(empty["pass_fraction_32"], 0.0)
        self.assertIsNone(empty["pass_fraction_256"])
        self.assertIn("32-d", empty["warnings"][0])

    def test_fallback_stats(self) -> None:
        with (
            patch("corpusfit.retrieve.count_corpus_chunks", return_value=(10, 0, True)),
            patch(
                "corpusfit.retrieve.filter_corpus_vector_256_sql",
                return_value=([(0, 0.9)], {0: (1, "b", None)}),
            ),
        ):
            result = self._retrieve(tiered_chunk_threshold=5)
        self.assertEqual(result.retrieval_path, "256d->full (fallback)")
        self.assertAlmostEqual(result.stats["pass_fraction_256"], 0.1)
        self.assertIsNone(result.stats["rank_correlation"])


    def _use_pca(self) -> None:
        PCAProjection.fit(_vectors(20)).save_encoder(encoder_path(self.root, "8"))

    def test_exact_pca_stats(self) -> None:
        self._use_pca()
        ids = list(range(10))
        with (
            patch("corpusfit.retrieve.count_corpus_chunks", return_value=(10, 0, True)),
            patch("corpusfit.retrieve.load_corpus_chunks", return_value=(ids, {i: (1, "b", None) for i in ids})),
        ):
            result = self._retrieve(tiered_chunk_threshold=100)
        stats = result.stats
        self.assertEqual(stats["search_mode"], "exact")
        self.assertEqual(stats["scored_full"], 10)
        self.assertIsNone(stats["pass_fraction_256"])
        self.assertNotIn("kept_rank_256", stats)
        self.assertAlmostEqual(stats["keep_cutoff"], result.hits[-1].similarity_1500)
        self.assertEqual(stats["warnings"], [])
        self.assertIn("mode=exact", stats["summary"])
        self.assertIn("full_scored=10", stats["summary"])
        self.assertIn("load_chunks", stats["timings_ms"])

    def test_topk_pca_stats(self) -> None:
        self._use_pca()
        candidates = [(i, float(self.c256[i][0])) for i in range(8)]
        with (
            patch("corpusfit.retrieve.count_corpus_chunks", return_value=(1_000, 0, True)),
            patch(
                "corpusfit.retrieve.top_corpus_vector_256_sql",
                return_value=(candidates, {i: (1, "b", None) for i, _ in candidates}),
            ),
        ):
            result = self._retrieve(tiered_chunk_threshold=100)
        stats = result.stats
        self.assertEqual(stats["search_mode"], "pca256_topk")
        self.assertEqual(stats["candidate_limit_256"], 200)
        self.assertAlmostEqual(stats["pass_fraction_256"], 0.008)
        self.assertIsNone(stats["pass_fraction_32"])
        self.assertAlmostEqual(stats["candidate_cutoff_256"], candidates[-1][1])
        self.assertAlmostEqual(stats["rank_correlation"], 1.0)
        self.assertIn("topk_256", stats["timings_ms"])
        self.assertIn("topk256=200", stats["summary"])


if __name__ == "__main__":
    unittest.main()
