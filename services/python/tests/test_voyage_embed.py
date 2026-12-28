"""Unit tests for Voyage AI embeddings, provider selection, and variable-dimension pipeline."""

from __future__ import annotations

import email.message
import io
import json
import os
import sys
import tempfile
import unittest
import urllib.error
from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from corpusfit import EMBEDDING_DIM, MANIFOLD_DIM  # noqa: E402
from corpusfit.app import TrainRequest, ProjectRequest, health, project, train  # noqa: E402
from corpusfit.autoencoder import Autoencoder  # noqa: E402
from corpusfit.embed import (  # noqa: E402
    active_embed_batch_size,
    active_embedding_info,
    resolve_embedding_provider,
)
from corpusfit.fit import (  # noqa: E402
    FitError,
    fine_tune_corpus,
    fit_corpus,
    load_chunk_vectors,
    parse_vector,
)
from corpusfit.ingest import (  # noqa: E402
    VECTOR_BLOB_MAGIC,
    encode_vector_blob,
    ingest_markdown,
    pipeline_embed_texts,
)
from corpusfit.pipeline import ask_collection  # noqa: E402
from corpusfit.project import encoder_input_dim, encoder_path, project_vectors  # noqa: E402
from corpusfit.retrieve import (  # noqa: E402
    RetrieveError,
    embed_and_project_question,
    load_chunk_vectors_1500,
    retrieve,
)
from corpusfit.voyage_embed import (  # noqa: E402
    DEFAULT_VOYAGE_MODEL,
    DEFAULT_VOYAGE_OUTPUT_DIMENSION,
    VOYAGE_API_URL,
    VoyageEmbeddingError,
    _iter_token_bounded_batches,
    embed_texts as voyage_embed_texts,
    voyage_info,
    voyage_output_dimension,
)


def _fake_http_response(payload: dict) -> MagicMock:
    raw = json.dumps(payload).encode("utf-8")
    resp = MagicMock()
    resp.read.return_value = raw
    resp.__enter__.return_value = resp
    resp.__exit__.return_value = False
    return resp


def _make_http_error(
    code: int,
    body: str,
    *,
    headers: dict[str, str] | None = None,
) -> urllib.error.HTTPError:
    msg = email.message.Message()
    for key, value in (headers or {}).items():
        msg[key] = value
    return urllib.error.HTTPError(
        VOYAGE_API_URL,
        code,
        f"HTTP {code}",
        msg,
        io.BytesIO(body.encode("utf-8")),
    )


def _synthetic_vectors(count: int, dim: int, seed: int = 11) -> np.ndarray:
    rng = np.random.default_rng(seed)
    basis = rng.normal(size=(6, dim))
    coeffs = rng.normal(size=(count, 6))
    noise = 0.01 * rng.normal(size=(count, dim))
    vectors = coeffs @ basis + noise
    norms = np.maximum(np.linalg.norm(vectors, axis=1, keepdims=True), 1e-12)
    return vectors / norms


class VoyageEnvAndContractTests(unittest.TestCase):
    def test_reads_voyage_settings_from_env_local_and_never_exposes_key(self) -> None:
        secret = "pa-super-secret-voyage-key-12345"
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / ".env.local").write_text(
                "\n".join(
                    [
                        f"VOYAGE_API_KEY={secret}",
                        "VOYAGE_PROJECT_NAME=CorpusFit Prod",
                        "VOYAGE_PROJECT_ID=proj_abc123",
                        "VOYAGE_EMBED_MODEL=voyage-4-large",
                        "VOYAGE_OUTPUT_DIMENSION=1024",
                    ]
                )
                + "\n",
                encoding="utf-8",
            )
            clean_env = {
                k: v
                for k, v in os.environ.items()
                if not k.startswith("VOYAGE_") and k != "CORPUSFIT_EMBED_PROVIDER"
            }
            with (
                patch.dict(os.environ, clean_env, clear=True),
                patch("corpusfit.envfile._REPO_ROOT", root),
            ):
                info = voyage_info()
                self.assertEqual(info["configured"], True)
                self.assertEqual(info["model"], "voyage-4-large")
                self.assertEqual(info["output_dimension"], 1024)
                self.assertEqual(info["project_name"], "CorpusFit Prod")
                self.assertEqual(info["project_id"], "proj_abc123")
                self.assertNotIn(secret, json.dumps(info))

                with (
                    patch("corpusfit.app._database_status", return_value={"reachable": True, "detail": "ok"}),
                    patch("corpusfit.app.qwen_reachable", return_value=False),
                ):
                    health_payload = health()
                self.assertEqual(health_payload["embedding_provider"], "voyage")
                self.assertEqual(health_payload["embedding_model"], "voyage-4-large")
                self.assertEqual(health_payload["embedding_dim"], 1024)
                self.assertEqual(health_payload["voyage"]["project_name"], "CorpusFit Prod")
                self.assertEqual(health_payload["voyage"]["project_id"], "proj_abc123")
                self.assertNotIn(secret, json.dumps(health_payload))

    def test_request_uses_bearer_auth_no_project_headers_and_input_type(self) -> None:
        captured_requests: list[tuple[str, dict[str, str], dict]] = []

        def fake_urlopen(req, **kwargs):
            body = json.loads(req.data.decode("utf-8"))
            headers = {k.lower(): v for k, v in req.header_items()}
            captured_requests.append((req.full_url, headers, body))
            dim = body.get("output_dimension", DEFAULT_VOYAGE_OUTPUT_DIMENSION)
            # Return rows out of order to verify index sorting.
            rows = [
                {"object": "embedding", "index": idx, "embedding": [float(idx + 1)] * dim}
                for idx in reversed(range(len(body["input"])))
            ]
            return _fake_http_response(
                {"object": "list", "data": rows, "model": body["model"], "usage": {"total_tokens": 10}}
            )

        env = {
            "VOYAGE_API_KEY": "pa-test-key",
            "VOYAGE_PROJECT_ID": "proj_999",
            "VOYAGE_PROJECT_NAME": "MyProject",
        }
        with (
            patch.dict(os.environ, env, clear=False),
            patch("urllib.request.urlopen", side_effect=fake_urlopen),
        ):
            doc_vecs = voyage_embed_texts(["chunk zero", "chunk one"], input_type="document")
            query_vecs = voyage_embed_texts(["what is a piston?"], input_type="query")

        self.assertEqual(len(doc_vecs), 2)
        self.assertEqual(len(doc_vecs[0]), DEFAULT_VOYAGE_OUTPUT_DIMENSION)
        self.assertEqual(doc_vecs[0][0], 1.0)
        self.assertEqual(doc_vecs[1][0], 2.0)
        self.assertEqual(len(query_vecs), 1)
        self.assertEqual(len(query_vecs[0]), DEFAULT_VOYAGE_OUTPUT_DIMENSION)

        url, doc_headers, doc_body = captured_requests[0]
        self.assertEqual(url, VOYAGE_API_URL)
        self.assertEqual(doc_headers["authorization"], "Bearer pa-test-key")
        self.assertEqual(doc_headers["content-type"], "application/json")
        # Voyage AI scopes API keys to projects server-side; never invent project headers.
        self.assertFalse(any("project" in header for header in doc_headers))
        self.assertEqual(doc_body["model"], DEFAULT_VOYAGE_MODEL)
        self.assertEqual(doc_body["input_type"], "document")
        self.assertEqual(doc_body["output_dimension"], 1024)
        self.assertEqual(doc_body["truncation"], True)

        _qurl, _qheaders, q_body = captured_requests[1]
        self.assertEqual(q_body["input_type"], "query")
        self.assertEqual(q_body["model"], DEFAULT_VOYAGE_MODEL)

    def test_rejects_invalid_matryoshka_output_dimension(self) -> None:
        with patch.dict(
            os.environ,
            {"VOYAGE_EMBED_MODEL": "voyage-4-large", "VOYAGE_OUTPUT_DIMENSION": "1500"},
            clear=False,
        ):
            with self.assertRaises(VoyageEmbeddingError):
                voyage_output_dimension()

        with patch.dict(
            os.environ,
            {"VOYAGE_EMBED_MODEL": "voyage-4-large", "VOYAGE_OUTPUT_DIMENSION": "2048"},
            clear=False,
        ):
            self.assertEqual(voyage_output_dimension(), 2048)


class VoyageBatchingAndRetryTests(unittest.TestCase):
    def test_token_bounded_batching_splits_before_item_cap(self) -> None:
        # 5 items each ~100 tokens -> with max_tokens=250 and max_items=100,
        # must split into multiple batches of <= 2 items each.
        texts = [" ".join(f"tok{j}" for j in range(100)) for _ in range(5)]
        batches = list(_iter_token_bounded_batches(texts, max_items=100, max_tokens=260))
        self.assertGreater(len(batches), 2)
        self.assertEqual(sum(len(b) for b in batches), 5)

    def test_reports_per_chunk_and_per_batch_progress(self) -> None:
        chunk_ticks: list[tuple[int, int]] = []
        batch_ticks: list[tuple[int, int]] = []

        def fake_urlopen(req, **kwargs):
            body = json.loads(req.data.decode("utf-8"))
            dim = body["output_dimension"]
            rows = [
                {"index": i, "embedding": [0.1] * dim}
                for i in range(len(body["input"]))
            ]
            return _fake_http_response({"data": rows})

        with (
            patch.dict(os.environ, {"VOYAGE_API_KEY": "pa-progress"}, clear=False),
            patch("urllib.request.urlopen", side_effect=fake_urlopen),
        ):
            vectors = voyage_embed_texts(
                ["a", "b", "c", "d", "e"],
                input_type="document",
                batch_size=2,
                on_chunk=lambda done, total: chunk_ticks.append((done, total)),
                on_batch=lambda done, total: batch_ticks.append((done, total)),
            )

        self.assertEqual(len(vectors), 5)
        self.assertEqual(chunk_ticks, [(1, 5), (2, 5), (3, 5), (4, 5), (5, 5)])
        self.assertEqual(batch_ticks, [(2, 5), (4, 5), (5, 5)])

    def test_retries_429_with_retry_after_and_503_with_exponential_backoff(self) -> None:
        sleeps: list[float] = []
        calls = 0

        def fake_urlopen(req, **kwargs):
            nonlocal calls
            calls += 1
            if calls == 1:
                raise _make_http_error(
                    429,
                    '{"detail":"rate limit"}',
                    headers={"Retry-After": "3.5"},
                )
            if calls == 2:
                raise _make_http_error(503, '{"detail":"service unavailable"}')
            body = json.loads(req.data.decode("utf-8"))
            dim = body["output_dimension"]
            return _fake_http_response(
                {"data": [{"index": 0, "embedding": [0.5] * dim}]}
            )

        with (
            patch.dict(os.environ, {"VOYAGE_API_KEY": "pa-retry"}, clear=False),
            patch("urllib.request.urlopen", side_effect=fake_urlopen),
        ):
            vectors = voyage_embed_texts(
                ["retry me"],
                input_type="query",
                max_retries=4,
                sleep_fn=sleeps.append,
            )

        self.assertEqual(calls, 3)
        self.assertEqual(sleeps, [3.5, 2.0])
        self.assertEqual(len(vectors), 1)
        self.assertEqual(vectors[0][0], 0.5)

    def test_bisects_batch_on_400_token_limit_error(self) -> None:
        seen_sizes: list[int] = []

        def fake_urlopen(req, **kwargs):
            body = json.loads(req.data.decode("utf-8"))
            items = body["input"]
            seen_sizes.append(len(items))
            if len(items) > 2:
                raise _make_http_error(
                    400,
                    '{"detail":"Total number of tokens in the batch exceeds the max limit"}',
                )
            dim = body["output_dimension"]
            return _fake_http_response(
                {"data": [{"index": i, "embedding": [0.25] * dim} for i in range(len(items))]}
            )

        with (
            patch.dict(os.environ, {"VOYAGE_API_KEY": "pa-bisect"}, clear=False),
            patch("urllib.request.urlopen", side_effect=fake_urlopen),
        ):
            vectors = voyage_embed_texts(["a", "b", "c", "d"], batch_size=4, max_retries=0)

        self.assertEqual(seen_sizes, [4, 2, 2])
        self.assertEqual(len(vectors), 4)

    def test_401_fails_immediately_and_redacts_api_key(self) -> None:
        secret = "pa-secret-do-not-leak"
        sleeps: list[float] = []

        def fake_urlopen(req, **kwargs):
            raise _make_http_error(401, f"invalid key {secret}")

        with (
            patch.dict(os.environ, {"VOYAGE_API_KEY": secret}, clear=False),
            patch("urllib.request.urlopen", side_effect=fake_urlopen),
        ):
            with self.assertRaises(VoyageEmbeddingError) as ctx:
                voyage_embed_texts(["hello"], max_retries=3, sleep_fn=sleeps.append)

        self.assertEqual(sleeps, [])
        self.assertNotIn(secret, str(ctx.exception))
        self.assertIn("[REDACTED]", str(ctx.exception))


class ProviderSelectionAndDimensionPipelineTests(unittest.TestCase):
    def test_provider_selection_prefers_voyage_when_key_set_and_respects_override(self) -> None:
        with patch.dict(
            os.environ,
            {"VOYAGE_API_KEY": "pa-active", "CORPUSFIT_EMBED_PROVIDER": "auto"},
            clear=False,
        ):
            self.assertEqual(resolve_embedding_provider(qwen_is_reachable=False), "voyage")
            info = active_embedding_info(qwen_is_reachable=False)
            self.assertEqual(info["provider"], "voyage")
            self.assertEqual(info["dim"], 1024)
            self.assertFalse(info["stub"])
            self.assertEqual(active_embed_batch_size(), 128)

        with patch.dict(
            os.environ,
            {"VOYAGE_API_KEY": "pa-active", "CORPUSFIT_EMBED_PROVIDER": "qwen"},
            clear=False,
        ):
            self.assertEqual(resolve_embedding_provider(qwen_is_reachable=True), "qwen")
            self.assertEqual(resolve_embedding_provider(qwen_is_reachable=False), "stub")

    def test_pipeline_embed_texts_routes_to_voyage_with_input_type(self) -> None:
        seen_kwargs: list[dict] = []

        def fake_voyage(texts, *, input_type="document", on_batch=None, on_chunk=None):
            seen_kwargs.append({"texts": list(texts), "input_type": input_type})
            return [[0.1] * 1024 for _ in texts]

        with (
            patch.dict(
                os.environ,
                {"VOYAGE_API_KEY": "pa-route", "CORPUSFIT_EMBED_PROVIDER": "auto"},
                clear=False,
            ),
            patch("corpusfit.ingest.voyage_embed_texts", side_effect=fake_voyage),
            patch("corpusfit.ingest.qwen_reachable", return_value=False),
        ):
            doc_vecs, doc_stub = pipeline_embed_texts(["doc text\r\n"], input_type="document")
            q_vecs, q_stub = pipeline_embed_texts(["question text"], input_type="query")

        self.assertFalse(doc_stub)
        self.assertFalse(q_stub)
        self.assertEqual(len(doc_vecs[0]), 1024)
        self.assertEqual(len(q_vecs[0]), 1024)
        self.assertEqual(seen_kwargs[0]["input_type"], "document")
        self.assertEqual(seen_kwargs[1]["input_type"], "query")

    def test_1024d_and_2048d_autoencoder_ingest_fit_finetune_and_retrieve(self) -> None:
        for dim, expected_hidden in ((1024, (768, 512)), (2048, (1024, 512))):
            with self.subTest(dim=dim):
                vectors = _synthetic_vectors(12, dim=dim, seed=5)
                model = Autoencoder(rng=np.random.default_rng(0), input_dim=dim)
                self.assertEqual(model.input_dim, dim)
                self.assertEqual(model.hidden_dims, expected_hidden)
                before_loss = model.reconstruction_loss(vectors)
                after_loss = model.train(vectors, epochs=6, lr=1e-3, batch_size=6)
                self.assertLess(after_loss, before_loss)

                with tempfile.TemporaryDirectory() as tmp:
                    root = Path(tmp)
                    enc = encoder_path(root, "42")
                    model.discard_decoder()
                    model.save_encoder(enc)
                    self.assertEqual(encoder_input_dim(enc), dim)
                    projected = project_vectors(enc, vectors)
                    self.assertEqual(projected.shape, (12, MANIFOLD_DIM))

                    # Verify ingest stores non-1500-d vectors in vector_full as CFV1 BLOB.
                    cursor = MagicMock()
                    cursor.lastrowid = 1
                    conn = MagicMock()
                    conn.cursor.return_value.__enter__.return_value = cursor
                    conn.cursor.return_value.__exit__.return_value = False
                    conn.corpusfit_paramstyle = "qmark"

                    ingest_markdown(
                        "# Voyage Doc\n\nSome content for Voyage embedding.\n",
                        "voyage.md",
                        connection=conn,
                        embed_fn=lambda items: [vectors[0].tolist() for _ in items],
                    )
                    chunk_inserts = [
                        call
                        for call in cursor.execute.call_args_list
                        if str(call.args[0]).startswith("INSERT INTO chunks")
                    ]
                    self.assertEqual(len(chunk_inserts), 1)
                    self.assertIn("vector_full", chunk_inserts[0].args[0])
                    blob = chunk_inserts[0].args[1][2]
                    self.assertTrue(isinstance(blob, bytes) and blob.startswith(VECTOR_BLOB_MAGIC))
                    decoded = parse_vector(blob, dim)
                    np.testing.assert_allclose(decoded, vectors[0], rtol=1e-5, atol=1e-5)

    def test_fit_finetune_and_retrieve_end_to_end_on_1024d_blobs(self) -> None:
        dim = 1024
        old_vectors = _synthetic_vectors(8, dim=dim, seed=21)
        new_vectors = _synthetic_vectors(3, dim=dim, seed=22)
        old_blobs = [encode_vector_blob(row) for row in old_vectors]
        new_blobs = [encode_vector_blob(row) for row in new_vectors]

        cursor = MagicMock()
        cursor.fetchall.return_value = [(10 + i, blob) for i, blob in enumerate(old_blobs)]
        conn = MagicMock()
        conn.cursor.return_value.__enter__.return_value = cursor
        conn.cursor.return_value.__exit__.return_value = False
        conn.corpusfit_paramstyle = "qmark"

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            fit_res = fit_corpus(7, connection=conn, epochs=3, batch_size=4, encoder_root=root)
            self.assertEqual(fit_res.chunk_count, 8)
            enc_file = encoder_path(root, "7")
            self.assertEqual(encoder_input_dim(enc_file), dim)

            # Fine-tune with 3 new 1024-d chunks.
            cursor.fetchall.return_value = [
                (10 + i, blob, 0) for i, blob in enumerate(old_blobs)
            ] + [(20 + i, blob, 1) for i, blob in enumerate(new_blobs)]
            ft_res = fine_tune_corpus(7, connection=conn, epochs=2, batch_size=4, encoder_root=root)
            self.assertEqual(ft_res.chunk_count, 11)
            self.assertEqual(ft_res.new_chunk_count, 3)

            # Retrieve against the 1024-d corpus.
            query_vec = old_vectors[0]
            query_256 = project_vectors(enc_file, query_vec.reshape(1, -1))[0]
            corpus_256 = project_vectors(enc_file, old_vectors)
            stage1_rows = [
                (10 + i, 1, f"Chunk body {i}", json.dumps({"index": i}), json.dumps(corpus_256[i].tolist()))
                for i in range(len(old_vectors))
            ]
            stage2_rows = [(10 + i, blob) for i, blob in enumerate(old_blobs)]
            ret_cursor = MagicMock()
            ret_cursor.fetchone.return_value = (len(old_vectors), 0)
            ret_cursor.fetchall.side_effect = [stage1_rows, stage2_rows]
            ret_conn = MagicMock()
            ret_conn.cursor.return_value.__enter__.return_value = ret_cursor
            ret_conn.cursor.return_value.__exit__.return_value = False
            ret_conn.corpusfit_paramstyle = "qmark"

            result = retrieve(
                "test query",
                corpus_id=7,
                connection=ret_conn,
                encoder_root=root,
                embed_fn=lambda _items: [query_vec.tolist()],
            )
            self.assertGreaterEqual(len(result.hits), 1)
            self.assertEqual(result.hits[0].chunk_id, 10)
            self.assertAlmostEqual(result.hits[0].similarity_1500, 1.0, places=4)

            # Mismatched 1500-d question against a 1024-d saved encoder raises clear RetrieveError.
            with self.assertRaises(RetrieveError) as mismatch:
                embed_and_project_question(
                    [type("C", (), {"body": "q", "start_char": 0, "end_char": 1, "index": 0})()],
                    enc_file,
                    embed_fn=lambda _items: [[0.0] * EMBEDDING_DIM],
                )
            self.assertIn("1024", str(mismatch.exception))

    def test_legacy_db_fallback_when_vector_full_column_missing(self) -> None:
        raw_1500 = json.dumps([0.1] * EMBEDDING_DIM)
        cursor = MagicMock()
        calls: list[str] = []

        def fake_execute(sql, params=None):
            calls.append(sql)
            if "vector_full" in sql:
                raise RuntimeError("Unknown column 'chunks.vector_full' in 'field list'")

        cursor.execute.side_effect = fake_execute
        cursor.fetchall.return_value = [(1, raw_1500)]
        conn = MagicMock()
        conn.cursor.return_value.__enter__.return_value = cursor
        conn.cursor.return_value.__exit__.return_value = False
        conn.corpusfit_paramstyle = "format"

        ids, matrix = load_chunk_vectors(conn, corpus_id=1)
        self.assertEqual(ids, [1])
        self.assertEqual(matrix.shape, (1, EMBEDDING_DIM))
        self.assertEqual(len(calls), 2)

        calls.clear()
        loaded = load_chunk_vectors_1500(conn, [1])
        self.assertEqual(loaded[1].shape, (EMBEDDING_DIM,))
        self.assertEqual(len(calls), 2)

    def test_http_train_and_project_support_1024d_vectors(self) -> None:
        vectors = _synthetic_vectors(6, dim=1024, seed=3).tolist()
        with tempfile.TemporaryDirectory() as tmp:
            with patch("corpusfit.app.ENCODER_DIR", Path(tmp)):
                trained = train(TrainRequest(collection_id="voyage-test", vectors=vectors))
                self.assertEqual(trained["embedding_dim"], 1024)
                self.assertTrue(trained["encoder_saved"])
                projected = project(ProjectRequest(collection_id="voyage-test", vectors=vectors[:2]))
                self.assertEqual(projected["dim"], MANIFOLD_DIM)
                self.assertEqual(len(projected["vectors"]), 2)
                self.assertEqual(len(projected["vectors"][0]), MANIFOLD_DIM)

    def test_ask_collection_uses_voyage_query_input_type_and_keeps_qwen_chat(self) -> None:
        seen_input_types: list[str | None] = []
        conn = MagicMock()

        def fake_pipeline_embed(texts, *, input_type="document", on_batch=None, on_chunk=None):
            seen_input_types.append(input_type)
            return [[0.1] * 1024 for _ in texts], False

        fake_result = MagicMock()
        fake_result.corpus_id = 3
        fake_result.question = "What is Voyage?"
        fake_result.question_chunks = (
            type("QC", (), {"vector_1500": np.zeros(1024)})(),
        )
        fake_result.corpus_chunk_count = 5
        fake_result.candidate_count = 2
        fake_result.keep_count = 1
        fake_result.hits = (
            type(
                "H",
                (),
                {
                    "chunk_id": 9,
                    "document_id": 1,
                    "similarity_256": 0.8,
                    "similarity_1500": 0.9,
                    "metadata": None,
                    "body": "Voyage provides embeddings.",
                },
            )(),
        )

        def fake_retrieve(question, corpus_id, *, embed_fn=None):
            assert embed_fn is not None
            embed_fn([question])
            return fake_result

        with (
            patch.dict(
                os.environ,
                {"VOYAGE_API_KEY": "pa-ask", "CORPUSFIT_EMBED_PROVIDER": "auto"},
                clear=False,
            ),
            patch("corpusfit.pipeline.connect", return_value=conn),
            patch("corpusfit.ingest.corpus_session_id", return_value="sess-v"),
            patch("corpusfit.pipeline.pipeline_embed_texts", side_effect=fake_pipeline_embed),
            patch("corpusfit.pipeline.retrieve", side_effect=fake_retrieve),
            patch("corpusfit.pipeline.claude_configured", return_value=False),
            patch(
                "corpusfit.pipeline.rewrite_from_passages",
                return_value={
                    "rewritten_answer": "Voyage provides embeddings.",
                    "rewrite_used": True,
                    "rewrite_model": "qwen3:14b",
                    "rewrite_fallback": None,
                },
            ),
        ):
            payload = ask_collection("What is Voyage?", 3, session_id="sess-v")

        self.assertEqual(seen_input_types, ["query"])
        self.assertFalse(payload["stub_embeddings"])
        self.assertEqual(payload["embedding_provider"], "voyage")
        self.assertEqual(payload["embedding_model"], "voyage-4-large")
        self.assertEqual(payload["embedding_dim"], 1024)
        self.assertTrue(payload["rewrite_used"])
        self.assertEqual(payload["rewrite_model"], "qwen3:14b")


if __name__ == "__main__":
    unittest.main()
