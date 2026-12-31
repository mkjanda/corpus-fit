# Changelog

All notable changes to CorpusFit are recorded here.

## Unreleased

### In-memory PCA-256 candidate search

- Large PCA collections keep each corpus's `vector_256` matrix in the Python process and score the top 200 candidates there. Questions no longer read `chunks.vector_256` from MariaDB after the first load. The existing full-vector rerank still reads `vector_full` / `vector_1500` for those 200 rows only.
- The Python service loads corpus `#1` at startup when MariaDB is reachable. The cache is dropped when a corpus is trained, incrementally trained, cleared, or expired. Britannica's 133,177 chunks occupy about 140 MB as 256-d float32.

### Fixed 128-token training for new user documents

- Removed the Narrative, Web Page, and Analytical radios and the 128/512 chunk-size radios from the upload panel. New user documents train at 128 tokens with the existing 25% overlap.
- Removed the note that 512-token chunks work better with large, analytical works.
- The PCA threshold notice estimates new uploads at 128 tokens per chunk.
- Collections already trained at 512 tokens stay searchable. Incremental training leaves stored chunks in place and chunks only the new documents at 128.
- Question chunking is unchanged: every question, including Britannica, is still split at 128 tokens.

### Ask elapsed-time counter

- The ask panel shows a visible elapsed-time counter while a question is being answered. It starts when **Ask** is pressed, updates about once a second, and is removed when the answer arrives or the request fails. The counter stays in the ask area when the app is served under `/corpusfit`.

### Faster corpus counts and PCA candidate search

- `count_corpus_chunks` now counts fitted chunks from `chunks_document_present`, a covering index on `document_id` plus virtual `vector_256_present` and `vector_32_present` flags. The count still excludes rows with NULL `vector_256`, and the `vector_32` total still counts only rows that also have `vector_256`. Existing databases need `db_schema/chunks_presence.sql`. Until that migration runs, retrieval falls back to the previous clustered count.
- The PCA top-200 query converts each question-chunk vector once, then orders by `VEC_DISTANCE_COSINE` against those converted vectors. `VEC_FromText` is no longer evaluated inside the `ORDER BY`.

### Clear corpus with a persistent page allowance

- Added **Clear my corpus** with a confirmation. `DELETE /api/corpus` and `POST /collections/clear` remove the session's documents, chunks, vectors, and PCA file. Corpus `#1` is always refused, and clearing returns HTTP 409 while an embedding job is running.
- Consumed pages persist in a new `page_usage` table, keyed by the embedding lock's session and client IP. Builds, incremental training, and crawls are limited to the remaining allowance, which the upload panel shows.
- Jobs are charged for the pages they leave stored. Usage expires after 14 days without activity.
- Existing deployments need `db_schema/page_usage.sql` when the database user cannot create tables.

### Locked Claude model, chunk size defaults, and Markdown answers

- Claude answers always use `claude-sonnet-5-6`. Removed the **Model** selector, and `/api/ask` and the Python `/ask` and `/retrieve` routes reject any other requested Claude model. `CLAUDE_MODEL` is ignored. Local Qwen chat is used only when `CLAUDE_API_KEY` is absent.
- Added per-document **Chunk size** radios for 128 and 512 tokens. Narrative, Web Page, and Analytical all default to 128, and the 256-token option is gone. A note says that 512-token chunks work better with large, analytical works.
- `/api/train`, `/api/train/increment`, `/collections/build`, and `/collections/increment` accept per-file `chunk_sizes` (`128` or `512`). `/chunk-counts` now keys its counts by chunk size.
- Collections stored with 256-token chunks keep working.
- Model-written answers render as formatted Markdown. Raw HTML is shown as text, only `http`, `https`, and `mailto` links are active, images are not loaded, and citation markers such as `[1]` are kept as written.

### 2500-page upload limit and text-based crawl limit

- Raised the per-collection upload limit from `200` to `2500` pages in `lib/limits.ts` and `services/python/corpusfit/pages.py`. The page UI, Python progress messages, and `/pages` response follow those constants.
- Raised the multipart limits on `/pages`, `/chunk-counts`, `/collections/build`, and `/collections/increment` from Starlette's default of 1,000 files to 2,500.
- The web crawler's limit now counts pages of text (3,000 characters each, at least one per web page) and accepts up to `2500`. `remaining_page_budget` still follows the `2500`-page collection limit.
- Raised the default and maximum crawl depth from `2` and `5` to `2500`. The total crawl timeout now scales at 3 seconds per text page, from `45` seconds up to `7500` seconds (previously `45`, at most `120`).

### Duplicate detection

- Build and incremental training skip exact and near-duplicate chunks before embedding, using normalized hashes and MinHash over word shingles. Incremental training also checks against stored chunks. The chunker's overlap is excluded from the comparison.
- The training panel reports how many duplicate chunks were removed. Uploads with more than 50% duplicate chunks are rejected.

### Embedding cancellation and job lock

- Closing the browser or disconnecting cancels an in-progress build or incremental training job after a short grace period. The job stops before the next embedding batch. A cancelled build deletes its partial corpus; a cancelled increment removes only the documents it added.
- Only one embedding job may run per session and per client IP. Extra requests get HTTP 409 and a message in the training panel. The lock is a renewed lease released on completion, failure, cancellation, or expiry.
- `X-Real-IP` and `X-Forwarded-For` are trusted only when the request comes from the local nginx proxy on loopback.

### PCA-256 projection

- Replaced the 256-d autoencoder with a mean-centered PCA-256 projection of the full embeddings. Collections with fewer than 257 chunks keep the available components and zero-pad the rest.
- Incremental training refits the projection on all chunks and re-projects them.
- Retrieval takes the top 200 PCA-256 candidates and re-ranks on full vectors above 10,000 chunks, and searches full vectors exactly at or below 10,000. The 32-d stage is no longer trained or used for PCA collections.
- Legacy autoencoder collections keep working with the previous retrieval cascade until refit with `python -m corpusfit.fit --corpus-id <id>`.
- Training and retrieval statistics now describe the PCA projection and the new retrieval paths.
- The training panel explains when PCA-256 retrieval is used and flags collections over the threshold. Before training it estimates the chunk count from each document and updates as the chunk size changes (`POST /chunk-counts`); after training it shows the actual count.
- Removed the "Résumé project" label from the page footer.

### Training and retrieval statistics

- Added `services/python/corpusfit/metrics.py` and the `corpusfit.metrics` logger. Every 256-d and 32-d fit records run configuration, variance explained per epoch and at the end, the PCA baseline, weight changes, ReLU activity, projected-vector anisotropy, neighbor-preservation recall, and timings in `FitResult.stats`.
- `RetrieveResult.stats` records filter pass fractions, stage timings, candidate score summaries, kept-hit 256-d ranks and margins, rank correlation, full-vector score percentiles, and the reason for an empty result. `/ask` adds separate retrieval and answer times.
- Statistics appear in the developer log, the `/collections/build` and `/collections/increment` done events, and the fit and retrieve CLI output, with warnings for weak encoders and empty or strained filters.

### Claude answer generation

- Added `services/python/corpusfit/claude_chat.py`. When `CLAUDE_API_KEY` is set in the process environment or repo-root `.env.local`, the ask path sends the existing answer prompt to Claude's Messages API. Local Qwen chat remains the provider when the key is absent. The key is never logged or returned.
- `CLAUDE_MODEL` sets the default Claude model (`claude-sonnet-5-6` when unset). A **Model** selector in `03 Ask a question` overrides it per question. Next.js and the Python service only accept `claude-sonnet-5-6`, `claude-opus-5-6`, `claude-haiku-5-5`, and `claude-fable-5-2`.
- The answer panel shows which model wrote the answer, and `/health` and `/api/health` report Claude status and the active chat provider.

### Optional base path

- Added `NEXT_PUBLIC_BASE_PATH` to serve CorpusFit under a sub-path such as `/corpusfit`. `next.config.ts` uses it as `basePath`, `withBasePath` in `lib/base-path.ts` prefixes the page's `/api` requests, and session cookies are scoped to it. When unset, the app stays at `/`.

### Higher 32-d retrieval threshold

- Raised the default `COARSE_COSINE_MIN` in `services/python/corpusfit/retrieve.py` from `0.25` to `0.90` (MariaDB `VEC_DISTANCE_COSINE <= 0.10`). `TIERED_MANIFOLD_COSINE_MIN` remains `0.75`. On 32 Britannica questions, this setting cut average retrieval time from 4.01 s to 3.36 s and returned the same passages as the previous default. The fallback 32-d threshold shown in `lib/ask-answer.ts` and `app/page.tsx` now matches.

### Batched full-vector retrieval scoring

- `_rank_candidates_full` (`services/python/corpusfit/retrieve.py`) now scores every candidate with one batched float64 matrix multiply (`batched_max_cosine_against_questions`) on the CPU, replacing one cosine computation per candidate. Each candidate keeps its best cosine against any question chunk, and the leading candidates are rescored with the scalar cosine so ranking, ties, and dropoff match the per-candidate result. The 32-d and 256-d filters and their thresholds are unchanged.

### Voyage re-embed CLI for stored chunk bodies

- Added `python -m corpusfit.fit --corpus-id <id> --reembed` (`services/python/corpusfit/reembed.py`, `fit.py`) to read existing `chunks.body` rows, embed them with the current provider (Voyage `voyage-4-large` / 1024-d when configured), and write `chunks.vector_full` as `CFV1` float32 blobs.
- Resume-safe: skips rows that already have `vector_full`. Does not delete the corpus, change chunk text, or overwrite `vector_1500`, `vector_256`, or `vector_32`. Allowed for corpus id 1 even though UI ingest protects that collection.
- Uses the active provider's paid-rate batch size (Voyage default 128) and relies on Voyage HTTP 429 retries rather than hard-coding the unpaid 3 RPM pace.
- Fails with a clear error when `chunks.vector_full` is missing instead of writing 1024-d values into `vector_1500`.

### Session-cookie corpus restore and two-week expiry

- When a browser `GET /api/session` includes the existing `corpusfit_session` cookie, CorpusFit loads that session’s corpus from MariaDB and restores documents, page counts, training readiness, and ask readiness (`lib/session-corpus.ts`, `app/api/session/route.ts`, `app/page.tsx`). Reloading the page reuses the saved collection and does not create a new empty corpus.
- `GET /collections/session` on the Python service performs the same session-scoped load. Missing or unknown cookies never return another session’s corpus, and corpus `#1` is never restored as a user collection.
- User corpora expire two weeks after `corpus.last_access`, not two weeks after creation (`SESSION_CORPUS_TTL_DAYS = 14`). Restore, ask, train, and incremental train refresh `last_access` for the owning session. A non-Britannica corpus is deleted only when `last_access` is more than 14 days old. Expired corpora and their documents, chunks, and encoder artifacts are deleted. Corpus `#1` (The Encyclopedia Britannica of 1911) never expires and is never pruned, claimed, overwritten, or reassigned.
- Existing prune default in `prune_expired_session_corpora` is now 14 days and still excludes `id = 1`. Cleanup also removes `{corpus_id}.npz` encoder files for deleted user corpora.

### Encyclopedia Britannica (1911) query source, corpus `#1` protection, and 200-page upload limit

- Added a **Source** radio toggle (**My documents** vs **The Encyclopedia Britannica (1911)**, `corpus #1`) in `03 Ask a question` (`app/page.tsx`, `app/globals.css`) so users can immediately query corpus `#1` without uploading or training documents first, with active source badges in the Answer header and explicit source logging in the Developer Log.
- Added server-side corpus-source validation (`lib/corpus-sources.ts`, `app/api/ask/route.ts`, `services/python/corpusfit/pipeline.py`, `services/python/corpusfit/app.py`) supporting `corpus_source: "user" | "britannica"` across Next.js `/api/ask` and FastAPI `/ask` + `/retrieve`: allows querying either the caller's own session corpus or the explicitly configured Britannica preset (`corpus_id = 1`), rejects unauthorized arbitrary corpus IDs with HTTP `403`, and returns a clear message when corpus `#1` or `1.npz` is not yet populated in a fresh dev environment.
- Protected corpus `#1` from mutation, overwrite, append, claiming, deletion, and session pruning across Python and Next.js (`services/python/corpusfit/ingest.py`, `pipeline.py`, `app.py`, `lib/db.ts`, `app/api/collection/route.ts`, `app/api/train/increment/route.ts`): rejects appends/incremental training/encoder overwrites/`/api/collection` claims targeting corpus `#1`, reserves `AUTO_INCREMENT = 2` before creating new user session corpora, excludes `id = 1` in `listCorporaForSession`, `_cleanup_empty_document`, `delete_session_corpus`, and `prune_expired_session_corpora`.
- Raised the per-collection document upload limit from `50` pages to `200` pages consistently across Next.js (`lib/limits.ts`, `lib/crawl.ts`, `app/page.tsx`), Python (`services/python/corpusfit/pages.py`, `pipeline.py`, `app.py`, `crawl.py`), documentation (`README.md`), and unit tests.
- Verified `db_schema/schema.sql` includes `vector_32 VECTOR(32)` immediately after `vector_256 VECTOR(256)` while preserving `vector_full MEDIUMBLOB`.

### Staged `256 → 32` stepdown autoencoder (`chunks.vector_32`), backfill CLI, and tiered cosine retrieval cascade

- Generalized `Autoencoder` (`services/python/corpusfit/autoencoder.py`) with configurable `bottleneck_dim` (default `MANIFOLD_DIM = 256`, plus `COARSE_DIM = 32` and `STEPDOWN_32_HIDDEN_DIMS = (128, 64)` in `corpusfit/__init__.py`), optional `bottleneck_relu: bool = True` (set `False` for the linear signed 32-d bottleneck), and `normalize_input: bool = False` (set `True` for the `256 → 32` stage so L2-normalization applies identically in `train()` and `encode()` without altering stored `chunks.vector_256`). Persisted `bottleneck_relu` and `normalize_input` in `.npz` encoder and checkpoint archives with backwards-compatible defaults (`True`, `False`) for legacy `.npz` files, and moved epoch loss accumulation on-device (`device.py` `sum_square`/`scalar_to_float`) to eliminate per-batch GPU→CPU sync stalls during training.
- Added `vector_32 VECTOR(32)` to `db_schema/schema.sql`, `ensure_chunks_vector_32(conn)` in `services/python/corpusfit/ingest.py` (`ALTER TABLE chunks ADD COLUMN IF NOT EXISTS vector_32 VECTOR(32)`), and `.32.npz` / `.32.train.npz` path helpers + generalized bottleneck validation in `services/python/corpusfit/project.py`.
- Updated `services/python/corpusfit/fit.py` with keyset-paginated DB reads (`WHERE chunks.id > ? ORDER BY chunks.id LIMIT ?`), batched `cursor.executemany(...)` writes with periodic commits (`write_vector_256` and `write_vector_32`), standalone `fit_vector_32_corpus(...)` and `fine_tune_vector_32_corpus(...)` trained directly on existing `chunks.vector_256` without modifying `vector_256` (with a clear error if any chunks are missing `vector_256`), `--stage 32|256|both`, and `--verify-256` to sample-check `{corpus_id}.npz` against stored `chunks.vector_256`.
- Wired automatic `vector_32` training/fine-tuning into `build_collection` and `increment_collection` in `services/python/corpusfit/pipeline.py`.
- Wired the tiered cosine retrieval cascade into `services/python/corpusfit/retrieve.py` (with named defaults `TIERED_CHUNK_THRESHOLD = 10_000`, `COARSE_COSINE_MIN = 0.25`, `TIERED_MANIFOLD_COSINE_MIN = 0.75`, and `MANIFOLD_COSINE_MIN = 0.45`, overridable by function arguments and `CORPUSFIT_*` env settings):
  - For corpora with `> 10,000` chunks: projects query embeddings `full -> 256-d ({corpus_id}.npz) -> 32-d ({corpus_id}.32.npz)`, filters `chunks.vector_32` via MariaDB `VEC_DISTANCE_COSINE <= 0.75` (`cosine >= 0.25`), filters surviving IDs on `chunks.vector_256` via `VEC_DISTANCE_COSINE <= 0.25` (`cosine >= 0.75`), and scores/ranks passing candidates on full vectors (`chunks.vector_full` or legacy `chunks.vector_1500`). Gracefully falls back to 256-d (`>= 0.45`) → full-vector retrieval with a warning and Developer Log notice when `{corpus_id}.32.npz` or populated `chunks.vector_32` is missing.
  - For corpora with `<= 10,000` chunks: skips the 32-d stage and runs 256-d (`cosine >= 0.45`) → full-vector ranking.
- Surfaced active retrieval path (`32d->256d->full`, `256d->full`, or `256d->full (fallback)`), per-stage candidate counts, thresholds, `similarity_32` scores, and fallback notes across `result_to_dict`, `pipeline.py`, `/api/ask`, `lib/ask-answer.ts`, and the Developer Log / hit cards in `app/page.tsx`.

### Voyage AI (`voyage-4-large`) embeddings with variable-dimension pipeline support

- Added `services/python/corpusfit/voyage_embed.py` implementing Voyage AI's `POST https://api.voyageai.com/v1/embeddings` REST API using Python stdlib (`urllib.request`, zero extra dependencies):
  - Defaults to Voyage AI's active Voyage-large model `voyage-4-large` (`output_dimension=1024`, supporting Matryoshka dimensions `256`, `512`, `1024`, and `2048` via `VOYAGE_OUTPUT_DIMENSION` and model overrides via `VOYAGE_EMBED_MODEL`).
  - Reads `VOYAGE_API_KEY`, `VOYAGE_PROJECT_ID`, `VOYAGE_PROJECT_NAME`, `VOYAGE_EMBED_MODEL`, `VOYAGE_OUTPUT_DIMENSION`, `VOYAGE_EMBED_BATCH_SIZE`, `VOYAGE_EMBED_TIMEOUT_SECONDS`, and `VOYAGE_EMBED_MAX_RETRIES` from process env -> repo-root `.env.local` -> `.env`, authenticating with `Authorization: Bearer <VOYAGE_API_KEY>` (never sending unsupported project headers and never logging or returning the API key).
  - Sends `input_type="document"` for corpus chunk embeddings and `input_type="query"` for question retrieval.
  - Enforces both Voyage's item-count cap (up to `1,000`, default batch size `128`) and conservative per-model token budgets (`80%` of `120K` for `voyage-4-large` / `voyage-3-large`, `320K` for `voyage-4`, `1M` for `voyage-4-lite`), with recursive batch bisection on token-limit 400s and exponential backoff + `Retry-After` retries on HTTP `429` and transient `5xx`/network errors, preserving the per-chunk streaming progress bar and incremental MariaDB commits.
- Updated `embed.py`, `ingest.py`, `pipeline.py`, `retrieve.py`, and `app.py` to automatically select Voyage AI when `VOYAGE_API_KEY` is configured (overridable via `CORPUSFIT_EMBED_PROVIDER=auto|voyage|qwen|stub`) while keeping local Qwen (`qwen3:14b`) for chat rewrites and local Qwen embeddings + deterministic stubs as fallbacks when Voyage is not configured.
- Added a dimension-agnostic `chunks.vector_full MEDIUMBLOB` column to `db_schema/schema.sql` (auto-added on existing MariaDB databases via `ALTER TABLE chunks ADD COLUMN IF NOT EXISTS vector_full MEDIUMBLOB` alongside `chunks.vector_1500`) storing compact `CFV1` float32 embeddings for non-1500-d models, and updated `autoencoder.py`, `project.py`, `fit.py`, and `retrieve.py` to infer and validate full embedding dimensions dynamically (`1024 → 768 → 512 → 256` for Voyage `1024-d`, `2048 → 1024 → 512 → 256` for `2048-d`, `1500 → 1024 → 512 → 256` for Qwen/stub `1500-d`) while keeping existing 1500-d corpora readable.
- Updated `/health` (`app.py`, `app/api/health/route.ts`), `/api/ask` (`lib/ask-answer.ts`), and `app/page.tsx` to display active Voyage status (model, dimension, project metadata), distinguish local Qwen chat availability from embedding fallback (no false stub-embedding warnings when Voyage is active), and show actual embedding dimensions instead of hardcoded `1500-d`.

### Narrative, Web Page, and Analytical document-type presets

- Replaced the per-document `Fiction`/`Nonfiction` (plus unspecified) radios with three explicit presets across the frontend (`lib/document-types.ts`, `app/page.tsx`, `app/globals.css`), Next.js API routes (`/api/train`, `/api/train/increment`), and Python backend (`chunk.py`, `ingest.py`, `pipeline.py`, `retrieve.py`, `app.py`):
  - **Narrative** (`narrative`, new default everywhere): 128 tokens, 25% overlap (32-token overlap)
  - **Web Page** (`web_page`): 256 tokens, 25% overlap (64-token overlap)
  - **Analytical** (`analytical`): 512 tokens, 25% overlap (128-token overlap)
- Defaulted newly uploaded files, crawled webpages, omitted API/CLI `document_type` parameters, chunk-count estimates, and question chunking to **Narrative** (128 tokens), removing the obsolete `Clear` button from document rows while keeping radio controls locked after training.
- Preserved backwards-compatible normalization aliases (`fiction` -> `narrative`, `nonfiction`/`non-fiction` -> `analytical`, `webpage`/`web-page` -> `web_page`) in both TypeScript and Python form/CLI parsing.

### Streaming sliding-window chunking and bounded `documents.markdown` storage

- Replaced full-document token-span materialization in `services/python/corpusfit/chunk.py` with a bounded `collections.deque` sliding-window generator (`iter_chunks(...)`) holding at most `max_tokens + 1` spans in memory while producing byte-for-byte identical chunks to `chunk_markdown(...)` (now a thin `list(iter_chunks(...))` wrapper), plus O(1) `estimate_chunk_count(...)`.
- Eliminated redundant file reads and double document conversions across `ingest.py`, `pages.py`, `pipeline.py`, and `app/page.tsx`: `load_cleaned_markdown()` reads `.txt`/`.text`/`.tab` files once, `measure_file()` stream-counts characters for text/Markdown/`.tab` files without running `convert_file()`, skips full PDF text extraction during page counting, caches `.docx` Markdown when requested by `build_collection()` / `increment_collection()`, and `inspectLocally()` in `app/page.tsx` only calls `file.arrayBuffer()` for PDFs and estimates large text files (>2 MiB) from `file.size`.
- Updated `ingest_markdown()` and `pipeline.py` to pull chunks lazily from `iter_chunks()` straight into Ollama embedding batches and incremental MariaDB commits instead of pre-chunking all documents into memory first, emitting an immediate `stage="embedding"` progress event with `estimated: true` (smoothly bumping if `completed` exceeds the estimate) and finalizing with exact `completed == total` and `estimated: false` for both `/collections/build` and `/collections/increment`.
- Added bounded UTF-8 truncation (`truncate_markdown_for_storage`, configurable via `CORPUSFIT_DOCUMENT_MARKDOWN_MAX_BYTES`, default 4 MiB, hard-capped at 15 MiB) for `documents.markdown` so huge documents never exceed MariaDB's 16 MiB `MEDIUMTEXT` or default `max_allowed_packet` limits while keeping `documents.page_count` accurate and persisting every chunk in full in `chunks.body`, logging an `INFO` notice when truncated.
- Updated `lib/train-stream.ts`, `app/components/EmbeddingProgressBar.tsx`, and `app/page.tsx` to support `estimated?: boolean` on embedding progress events (displaying `Embedded <n> / ~<est> chunks · <pct>%` while streaming and switching to exact counts on completion).

### Long-running embedding/training timeouts and per-chunk progress bar

- Replaced default Node `fetch` (`undici`) calls in `lib/python-service.ts` with a dedicated `undici` `Agent` configured with `headersTimeout: 0` and `bodyTimeout: 0` by default (configurable via `PYTHON_SERVICE_TIMEOUT_MS`, with a 30-second TCP connect timeout), fixing `UND_ERR_BODY_TIMEOUT` / `Error: failed to pipe response` when proxying multi-minute embedding or training streams from FastAPI. Added `serverExternalPackages: ["undici"]` in `next.config.ts`.
- Removed the 300-second `maxDuration` caps on `app/api/train/route.ts` and `app/api/train/increment/route.ts` and the 120-second `maxDuration` cap on `app/api/crawl/route.ts`, set `runtime = "nodejs"` and `dynamic = "force-dynamic"` across Python-proxying routes, and added `X-Accel-Buffering: no` / `Cache-Control: no-cache, no-store` streaming headers.
- Added structured per-chunk NDJSON embedding progress events (`{"type": "progress", "stage": "embedding", "completed": <n>, "total": <total>, "percent": <p>}`) across `embed.py`, `qwen_embed.py` (preserving batched Ollama calls with configurable `QWEN_EMBED_BATCH_SIZE`), `ingest.py`, and `pipeline.py` for both `/collections/build` and `/collections/increment`, kept completely separate from Developer Log entries so large runs never flood the log array.
- Added a dedicated dark-themed per-chunk embedding progress bar (`app/components/EmbeddingProgressBar.tsx` + `lib/train-stream.ts` + `app/globals.css`) inside the Train card displaying `Embedded <n> / <total> chunks · <pct>%` with `requestAnimationFrame`-coalesced updates so only the progress bar re-renders during rapid per-chunk streams, resetting cleanly between runs and on error.
- Added periodic NDJSON keep-alive heartbeat events (`{"type": "heartbeat", "elapsed_ms": ...}`) in FastAPI's `/collections/build` and `/collections/increment` streams (`CORPUSFIT_STREAM_HEARTBEAT_SECONDS`, default `15`s) and ignored them in `app/page.tsx`, plus 1 MiB chunked upload writes in `_save_uploads`.
- Increased local Ollama HTTP client timeouts in `qwen_embed.py` (`QWEN_EMBED_TIMEOUT_SECONDS`, default `600`s) and `qwen_chat.py` (`QWEN_CHAT_TIMEOUT_SECONDS`, default `600`s; `0` disables), kept short probe timeouts for `/api/tags`, and wrapped `TimeoutError` cleanly into `EmbeddingError`/`ChatError`.
- Raised Uvicorn `timeout_keep_alive` to `75`s (`CORPUSFIT_UVICORN_TIMEOUT_KEEP_ALIVE`), added MariaDB connection liveness checks and automatic reconnect (`ensure_connection`) before writes that follow long embedding or training phases in `ingest.py`, `fit.py`, and `pipeline.py`, updated `ingest_markdown` to persist and commit each embedded batch of chunks incrementally to MariaDB (keeping `vector_256` NULL until training completes so `/ask` and incremental training stay safe while slashing peak embedding RAM and preserving progress on mid-run failures), added batched intermediate commits in `write_vector_256`, and batched `Autoencoder.encode()` in slices of 4,096 rows to reduce peak memory during large-corpus projection.

### Webpage text extraction and same-domain link crawling

- Added `services/python/corpusfit/crawl.py` and `POST /crawl` in `app.py` (proxied by Next.js `app/api/crawl/route.ts` and `lib/python-service.ts`) to extract clean readable Markdown and same-domain links from webpages.
- Uses headless **Playwright Chromium** when available to render JavaScript, extract clean readable Markdown from the live DOM (stripping `<script>`, `<style>`, `<noscript>`, `<svg>`, and hidden elements), and discover `<a href>` links via `document.querySelectorAll('a[href]')` resolved against `window.location.href`. Automatically falls back to a built-in HTTP + HTML parser (`html-fallback`) when Playwright or Chromium is unavailable, reporting the active engine in responses and the Developer Log. Declared `playwright` in `services/python/pyproject.toml` (`[project.optional-dependencies].browser`) and `services/python/requirements.txt`.
- Implements same-domain BFS link crawling with URL normalization (lowercased scheme/host, default port removal, `#fragment` stripping, deduplication), exact host matching across redirects, non-HTML asset skipping, per-page and total timeouts, max-pages/max-depth caps, remaining 50-page budget enforcement (`3,000` chars/page), and SSRF protection blocking non-`http(s)` schemes as well as loopback, private, link-local, multicast, CGNAT, and reserved IPs on seed URLs, links, and redirects.
- Added a compact URL input (`Fetch URL` / `Crawl` button, same-domain crawl toggle enabled by default, and max-pages input) inside `01 Upload documents` that stages each extracted page as a `.md` file (`# Title` + `Source:` header, estimated page count, `Fiction`/`Nonfiction` radios, and `Remove` button) flowing through the 50-page meter, `Train collection`, and `Train incrementally`, with full crawl telemetry in the Developer Log.

### 2/5 – 3/5 desktop column ratio

- Updated `.workspace` at `960px+` in `app/globals.css` to `minmax(320px, 2fr) minmax(0, 3fr)` (40% left upload/train column, 60% right ask/answer column) while preserving the `min(1760px, 96vw)` desktop container, larger typography scale, zero outer double-scrolling, single-column phone layout, and collapsible mobile developer log drawer.

### Tab-delimited (`.tab`) file uploads

- Added end-to-end support for `.tab` uploads (case-insensitive) alongside PDF, Word (`.docx`), Markdown, and plain text across both the Next.js app and the Python service.
- Python conversion (`corpusfit.convert`) decodes `.tab` files cleanly (UTF-8, UTF-8-sig BOM, UTF-16 BOM, CP1252/Latin-1, and replacement fallback) and converts both TSV tables (preserving empty cells, ragged rows, and escaping literal `|` pipes) and tab-formatted text/headings into normalized Markdown for chunking and retrieval.
- Python page estimation (`corpusfit.pages`) and client-side estimation estimate `.tab` files at 3,000 characters per page, matching Markdown and plain text.
- Updated the file picker `accept` attribute, drag-and-drop filtering, upload hint copy, and Next.js upload API routes (`/api/pages`, `/api/train`, `/api/train/increment`) to validate and accept `.tab` files.

### Wider desktop columns and larger typography

- Expanded the aligned desktop container (`site-header-inner`, `main`, and `log-dock-inner`) from `1320px` to `min(1760px, 96vw)` with responsive edge padding (`clamp(1.25rem, 2vw, 2.25rem)`) and widened the two-column workspace grid to `minmax(360px, 0.92fr) 1.08fr` (`gap: 1.25rem`) so wide screens (`1440px`, `1920px`, ultrawide) fill generously while staying balanced at `1280px`.
- Increased typography sizes across the interface for comfortable reading on desktop and mobile: section titles (`1.32rem`), header title (`1.5rem`), body/hint copy (`0.96–0.98rem`), inputs & buttons (`1–1.04rem`), file names (`1.02rem`) and metadata (`0.85rem`), `Fiction`/`Nonfiction` radio pills (`0.9rem`) and token-window summaries (`0.83rem`), status pills & badges (`0.84rem`), `Source Serif 4` answers (`1.14rem`), cited passages (`1.02rem`), and `IBM Plex Mono` developer log entries (`0.9rem` desktop / `0.84rem` phone).

### `michaeljanda.me` visual restyle, viewport workspace, and phone log drawer

- Restyled the CorpusFit web UI to match `https://michaeljanda.me`: obsidian background (`#0a0c0d`), elevated slate panels (`#121618`, `#1a1f21`), off-white ink (`#e8ece9`), muted sage-slate (`#8b9690`), teal accents (`#2a9d8f`, `#14919b`), hairline borders (`#242b2d`, `#343c3e`), warm-paper primary button hover (`#f3efe6`), matching dark favicon, styled per-document `Fiction`/`Nonfiction` genre radio pills, and the four-font typography stack (`Fraunces` display headings, `Source Sans 3` UI body, `Source Serif 4` answers, and `IBM Plex Mono` eyebrows, scores, status pills, and logs).
- Redesigned the two-column laptop/desktop layout (`960px+`, `>= 680px` viewport height) into a single-screen viewport-fitting workspace with a compact sticky header combining branding and live service/quota pills, asymmetric `0.88fr / 1.12fr` columns, inline Ask input + CTA, and a flex-growing `.answer-scroll` pane so Upload, Train, Ask, Answer, and the 8–12-line Developer Log stay visible together without outer-page double-scrolling.
- Arranged the phone developer log (`<= 700px`) as a collapsible bottom drawer: collapsed by default into a compact ~55px bar with entry count, a live 1-line preview of the latest entry, and a `Show`/`Hide` toggle that expands into a scrollable drawer with verbosity and clear controls.

### Token-based overlapping chunking and per-document genre selection

- Replaced character-based zero-overlap chunking with offline token-based chunking using 25% overlap by default:
  - Fiction: 128 tokens (32-token overlap)
  - Unspecified (default, including questions in retrieval): 256 tokens (64-token overlap)
  - Nonfiction: 512 tokens (128-token overlap)
- `MarkdownChunk` and stored `chunks.metadata` record exact `index`, `start_char` (`offset`), `end_char`, and `token_count` relative to the cleaned Markdown string, with guaranteed forward progress on all edge cases.
- Added per-document `Fiction` and `Nonfiction` radio buttons (defaulting to unspecified, with click-to-clear and an explicit `Clear` control) to uploaded-document rows for both initial and incremental training, forwarding each file's setting end-to-end through Next.js API routes to the Python service.

### Larger developer log and scrollable answer panel

- On laptop and desktop widths (`960px` and wider), the bottom developer log dock is taller (`clamp(11rem, 25dvh, 17rem)`, `min-height: 6.5rem`) and aligns with the `1280px` workspace width so more log entries stay visible at once.
- The answer section now keeps its heading and cited-passage count pinned while scrolling long rewritten answers and cited fragments inside a bounded `.answer-scroll` container (`clamp(15rem, 34dvh, 25rem)` at `960px+`, `clamp(15rem, 38dvh, 24rem)` at `701px–959px`, and `clamp(14rem, 40dvh, 22rem)` at `<= 700px`), preventing long responses from expanding the page or crowding the developer log.

### Qwen model keys from `.env.local`

- When `QWEN_CHAT_MODEL` or `QWEN_EMBED_MODEL` is unset in the process environment, the Python service reads them from repo-root `.env.local`, then `.env`.
- A process environment value still wins over the file. If neither the environment nor the files set them, the defaults stay `qwen3:14b` and `qwen3-embedding:latest`.
- A Linux deployment can put those keys in `.env.local` and restart the Python service.

### Two-column training page

- On laptop and desktop widths (960px and wider), the home page places collection upload and training in the left column and asking and answers in the right column.
- On narrower phone screens, those sections stay in a single-column stack.
- The developer log stays in a reserved band at the bottom of the viewport. The page scrolls above that band, with extra space at the end so upload, train, ask, answer, and the last citation can sit fully above the log.
- After a question, the log records the nearest-neighbor 256-d candidate count and each kept hit's 256-d and 1500-d scores. After training, it records the reconstruction loss that compares the forward-pass input matrix with the decoder reconstruction.

### Local Qwen answer rewrite

- After retrieval, the ask path rewrites the answer from the question and the retrieved passages with local Qwen chat.
- The default chat model is `qwen3:14b`. Set `QWEN_CHAT_MODEL` to use another local chat model such as `qwen3:30b`.
- Embeddings still use `QWEN_EMBED_MODEL`, default `qwen3-embedding:latest`. The chat model is not used for embeddings.
- Chat requests stay on local Ollama at `http://127.0.0.1:11434`. Non-local hosts and unexpected ports are refused, matching the embedding client.
- Retrieved passages remain available with the answer. If Ollama or the chat model is unavailable, the ask path falls back to the re-ranked passage answer and says that the rewrite was unavailable.

### Retrieval cutoff

- The 256-d manifold filter keeps a chunk only when cosine similarity is greater than 0.45. A score of exactly 0.45 is discarded.
- Surviving chunks are still re-ranked on their 1500-d vectors, and the dropoff rule still keeps 5 to 8 hits.
- The empty-result ask message and the README describe the 0.45 cutoff.

### GPU support

- CorpusFit detects whether a usable CUDA GPU is present and logs the device it chose.
- When a usable GPU is present, autoencoder training, projection onto the 256-d manifold, and retrieval matrix work run on that GPU.
- When no GPU is present, or CUDA cannot be used, those steps stay on the CPU. Setting `CORPUSFIT_DEVICE=cpu` keeps the CPU path even if a GPU is visible.
- Device tests cover CPU selection and use. GPU-only checks skip only when no GPU is present, and they fail if a visible GPU was not used for training, projection, or retrieval matrix work.
- Default `pip install torch` installs a CUDA-capable wheel on Linux and a CPU-only wheel on Windows. On Windows with an NVIDIA GPU, the documented install upgrades Torch from the CUDA 13.2 index after the requirements install. Windows without a GPU keeps the CPU install.

## master

### Known-item evaluation

- Synthetic known-item questions can be built from stored chunks and scored per collection with Recall@k and Hit Rate@k.

### Incremental training

- A trained user collection can take new documents without a full rebuild. Incremental training continues from the saved encoder, fine-tunes on the new chunks plus a replay sample, and re-projects the collection when the encoder changes.

### Training page

- The home page supports document upload, collection training, questions, retrieved passages, page limits, a daily question cap, and a developer log.

### Question retrieval

- A question is chunked, embedded, projected with the collection encoder, filtered on 256-d cosine similarity, and re-ranked with the original 1500-d vectors.

### Autoencoder projection

- Each collection trains its own bottleneck autoencoder and stores 256-d chunk vectors beside the original 1500-d embeddings.

### Chunking and embeddings

- Cleaned Markdown is chunked, embedded with local Qwen when that service is reachable, and stored in MariaDB.

### Document conversion

- Word, PDF, Markdown, and text uploads can be converted to cleaned Markdown.

### Project skeleton

- The repository includes the Next.js app, Python service skeleton, MariaDB schema, and project README.
