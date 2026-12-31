# CorpusFit

Per-collection embedding compression for document question-answering.

CorpusFit lets a user upload a document collection, fit a collection-specific PCA-256 projection, and ask questions against those pages. Large collections use the reduced vectors for speed and re-rank with the original embeddings for precision. Small collections search the original embeddings directly.

The intended default collection is the 1911 Encyclopædia Britannica. That encoder and index are not shipped in this repository. User collections are trained independently and never mixed with Britannica or with another session.

## Features

- Training page at `/`: upload documents or fetch/crawl webpages, train a collection, ask questions against your own documents or **The Encyclopedia Britannica (1911)** (`corpus_id = 1`, ready immediately with no upload required), and read a rewritten answer plus the retrieved passages
- User collections from PDF, Word (`.docx`), Markdown, plain text, tab-delimited (`.tab`) files, and fetched/crawled webpages (Playwright headless Chromium DOM extraction with HTML fallback, same-domain BFS link crawling, and SSRF protection)
- Incremental addition to a trained user collection refits that collection's PCA-256 projection only
- Size-aware retrieval: exact full-dimension search up to 10,000 chunks, and the top 200 PCA-256 candidates followed by full-dimension re-ranking above that (`1024-d` with Voyage `voyage-4-large` by default, or `1500-d` with local Qwen)
- On-screen developer log with selectable verbosity (`error`, `warn`, `info`, `debug`) and color-coded levels
- Session identity via a long-lived httpOnly cookie
- Reloading the training page with that cookie restores the session’s saved collection from MariaDB
- User collections expire two weeks after last access and are then deleted; The Encyclopedia Britannica (1911) (`corpus_id = 1`) never expires
- 20 questions per day per session
- 2500 pages of uploaded documents per user. Clearing a corpus does not refund used pages
- Up to 2500 pages of text per web crawl, counted the same way

When `VOYAGE_API_KEY` is configured (in the environment or repo-root `.env.local`), CorpusFit embeds corpus chunks (`input_type="document"`) and search questions (`input_type="query"`) with Voyage AI's `voyage-4-large` model (`1024-d` by default, configurable via `VOYAGE_EMBED_MODEL` and `VOYAGE_OUTPUT_DIMENSION`). When `VOYAGE_API_KEY` is unset (or `CORPUSFIT_EMBED_PROVIDER=qwen`), embeddings use local Qwen (`QWEN_EMBED_MODEL`, default `qwen3-embedding:latest`, `1500-d`), with deterministic stub vectors if Ollama is down. After retrieval, the ask path writes the answer with Claude Sonnet 5.6 (`claude-sonnet-5-6`) when `CLAUDE_API_KEY` is configured, and otherwise with local Qwen chat (`QWEN_CHAT_MODEL`, default `qwen3:14b`) when Ollama is reachable. Both use the same prompt. The chat model is not used for embeddings. Retrieved passages stay available under the answer. If the answer model is unavailable, the answer falls back to the re-ranked passages and says so. **The Encyclopedia Britannica (1911)** (`corpus_id = 1`) is selectable as a read-only query source when populated in MariaDB with its encoder (`1.npz`), and is unconditionally protected from user overwrites, appends, deletions, and session pruning. Highlighted answer spans and optional display name or PIN are not implemented on this branch.

## Architecture

```
documents → clean → chunk → embed (Voyage 1024-d / Qwen 1500-d)
                              ↓
                    fit collection PCA-256 projection
                              ↓
                    project → store 256-d vectors
                              ↓
question → embed → project → top 200 PCA-256 neighbors (over 10,000 chunks)
                              ↓
                    rank with full-dimension cosine
                    (10,000 chunks or fewer: search all of them)
                              ↓
                    top passages
                              ↓
                    Claude or local Qwen chat rewrite
                    (fallback: show passages)
```

Each collection's projection is a mean-centered principal component analysis of its own full embeddings: the corpus mean is subtracted and the result is multiplied by the leading 256 principal directions. A collection with fewer than 257 chunks has at most `chunks - 1` directions, and the remaining 256-d coordinates are zero. The mean and projection are saved in `{corpus_id}.npz`.

Reduced vectors (`chunks.vector_256`) and original full embeddings (`chunks.vector_full` for Voyage / non-1500-d widths, `chunks.vector_1500` for 1500-d Qwen) are both stored. Final ranking always uses the full-dimension vectors.

## Training page

The home page is the training and question interface. It shows live status for the Python service, Claude (when configured), local Qwen, MariaDB, and the daily question count. On laptop and desktop widths (960px and wider), upload and training sit in the left column (2/5 width, 40%) and asking and answers sit in the right column (3/5 width, 60%). On narrower phone screens, those sections stay in a single-column stack.

Upload PDF, Word, Markdown, text, or `.tab` files with the file button or drag-and-drop area—or enter an `http://`/`https://` webpage URL to extract readable Markdown and optionally crawl same-domain links (enabled by default with a configurable limit of up to 2500 pages of text). Crawled pages stage as `.md` documents with `# Title` and `Source:` headers. Every new user document trains at 128 tokens with 25% overlap, can be removed before training, and counts toward the same 2500-page limit. Collections that were already trained at 512 tokens remain searchable. Progress messages stream while the run converts, embeds, trains, and projects. After a successful train, ask questions against your collection—or switch the **Source** selector in `03 Ask a question` to **The Encyclopedia Britannica (1911)** (`corpus #1`) to ask immediately without uploading or training documents. While a question is being answered, the ask panel shows an elapsed-time counter that starts when **Ask** is pressed, updates about once a second, and disappears when the answer arrives or the request fails. When Claude is configured, every answer is written by Claude Sonnet 5.6. The answer panel shows the active source badge, the model that wrote the answer, the rewritten answer as formatted Markdown when chat is available, and lists the retrieved passages inside a bounded scrollable container so long answers stay readable without pushing the developer log out of view.

Markdown answers show raw HTML as text, link only absolute `http`, `https`, and `mailto` URLs, and show images as their alt text. Citation markers such as `[1]` stay as written. Passage fallbacks are shown as plain text.

PDF page counts are read from the file. Word, Markdown, plain text, and `.tab` files do not carry a reliable printed page count, so those files are estimated at 3,000 characters per page. The page and the train endpoints both enforce a 2500-page allowance. That allowance covers every page the user has trained, including pages from a corpus they later cleared. One upload request can contain up to 2500 files. The app sets no file-size or request-body limit, so raise any reverse-proxy body limit (such as nginx `client_max_body_size`) to fit large collections.

Each browser session may ask 20 questions per UTC day. The count is stored on the server under `var/question-quota.json`, keyed by the session cookie, and mirrored in `localStorage` so a reload keeps the same remaining count. A question is counted only after retrieval succeeds.

## Incremental training

After a collection has been trained, new documents can be added and trained again without rebuilding the collection from scratch. Changing the file list does not silently clear a finished collection. Trained documents stay in the collection; only files that have not been trained yet can be removed.

New documents are converted, chunked, and embedded, then stored under the existing `corpus_id`. Documents and chunks that were already in the collection stay.

Incremental training refits the PCA-256 projection on all old and new chunk embeddings for that corpus. If the projection changes, every chunk in that corpus is re-projected to 256 dimensions so retrieval stays consistent. A collection still fitted with a legacy autoencoder is converted to PCA-256.

## Duplicate detection

Before embedding, every upload is checked for repeated content within and across its documents. Incremental training also compares against the chunks already stored in the collection.

- Exact duplicates match on a hash of the normalized words (case, spacing, and punctuation are ignored).
- Near duplicates are found with MinHash over 3-word shingles and confirmed when the shingle sets have a Jaccard similarity of at least 0.8, or when at least 90% of a chunk's shingles occur in a short run of neighboring chunks. Chunks with fewer than 20 new words are only checked for exact matches.
- Each chunk is compared on the text it adds after the previous chunk, so the chunker's 25% overlap is not treated as duplication.
- Duplicate chunks are skipped and the training panel reports how many were removed. A document whose chunks are all duplicates is not stored.
- An upload is rejected before embedding when more than 50% of its chunks are duplicates.

## Developer log

The interface includes a developer log that records uploads, webpage crawls (engine used: headless Chromium vs HTML fallback, pages extracted, same-domain links discovered and followed, skipped URLs or budget stops), removals, page-limit checks, training progress, incremental training, retrieval steps, question counts, timings, and errors. Training records the PCA reconstruction loss. A question records the retrieval path, the candidate count, and each kept hit's 256-d and full-vector scores. On laptop and desktop widths (`960px` and wider), the log stays open in a bottom dock sized so 8–12 entries remain visible alongside the two-column workspace while long answers and cited passages scroll inside the answer panel. On phone widths (`<= 700px`), the log collapses by default into a compact bottom bar with a live latest-entry preview and expands into a scrollable drawer on demand. Verbosity is selectable (`error`, `warn`, `info`, `debug`). Choosing a level shows that level and every stricter one. Entries are color-coded by level. The log can be cleared.

### Training and retrieval statistics

`services/python/corpusfit/metrics.py` records read-only statistics and writes them to the `corpusfit.metrics` logger. The same statistics appear in the developer log and in the `corpusfit.fit` and `corpusfit.retrieve` CLI output.

- **Training** reports the PCA configuration, variance explained, the number of fitted and zero-padded components, the components needed for 80% of the variance, how much the projected vectors share one direction, neighbor-preservation recall@10, @100, and @200, and fit and projection time. Incremental fits also report the previous projection's variance explained on the combined corpus, subspace overlap, and mean shift. On collections over 10,000 chunks, a warning is shown when neighbor recall@200 is below 0.9.
- **Retrieval** reports the search mode, stage timings, full-vector score percentiles, the keep cutoff, and separate retrieval and answer times. The PCA-256 path also reports the candidate fraction, 256-d score spread, each kept hit's margin above the lowest candidate score and its rank in the 256-d ordering, and the rank correlation between 256-d and full-vector scores. A warning is shown when a kept hit ranks in the bottom 10% of the 256-d candidates.

Training statistics use fixed-size samples. They contain only aggregate numbers and configuration, and they do not change training or retrieval results.

## Stack

- Next.js (React) frontend and API routes
- Python service for page counts, ingest, training, projection, and retrieval. Linux `pip install torch` installs a CUDA-capable wheel. Windows `pip install torch` installs a CPU-only wheel, so a Windows NVIDIA GPU needs the CUDA Torch index. PCA fitting and projection run on CPU. A usable CUDA GPU is still used for legacy autoencoder projection and the legacy 256-d retrieval filter. Full-vector retrieval scoring always runs as one batched CPU matrix multiply
- MariaDB for corpus, document, and chunk rows, including full-dimension embeddings (`chunks.vector_full` / `chunks.vector_1500`) and `256-d` PCA vectors (`chunks.vector_256`)
- Voyage AI (`https://api.voyageai.com/v1/embeddings`) when `VOYAGE_API_KEY` is configured: defaults to `voyage-4-large` (`1024-d`, Matryoshka `256`/`512`/`1024`/`2048`), sending `input_type="document"` for corpus chunks and `input_type="query"` for questions, with token- and item-bounded batching plus retry/backoff on HTTP 429/5xx
- Claude (`https://api.anthropic.com/v1/messages`) when `CLAUDE_API_KEY` is configured: writes the answer from the retrieved passages. The model is locked to `claude-sonnet-5-6`. Both `/api/ask` and the Python `/ask` and `/retrieve` routes reject any other requested Claude model with HTTP 400
- Local Qwen at `http://127.0.0.1:11434`: answer rewrite with `QWEN_CHAT_MODEL` (default `qwen3:14b`) when Claude is not configured and fallback embeddings with `QWEN_EMBED_MODEL` (default `qwen3-embedding:latest`, `1500-d`) when Voyage is not configured. Chat and local Qwen embeddings stay on that local Ollama host and port. If neither Voyage nor local Qwen is available, the web train and ask paths use deterministic stub vectors and say so. If chat is unreachable, ask falls back to the retrieved passages

## Identity and limits

No accounts. A long random token is stored in an httpOnly cookie (`corpusfit_session`) on first use and identifies the browser session. Collections belong to that session. A later `GET` that includes the cookie loads that session’s corpus from MariaDB and restores documents, page counts, training readiness, and ask readiness. Reloading the page does not create a new empty corpus. One session cannot load another session’s corpus. Britannica remains the read-only preset query source (`corpus_id = 1`) and is never treated as the user’s session collection.

User collections expire two weeks after `corpus.last_access`, not two weeks after the corpus was created. Asking a question, training, or restoring the collection refreshes `last_access`. A non-Britannica corpus is deleted only when `last_access` is more than 14 days old. Expired corpora and their documents, chunks, and encoder files are deleted. Corpus `#1` never expires and is never deleted, pruned, claimed, overwritten, or reassigned by session cleanup. Search engines are discouraged; the instance is linked only from the author’s résumé, LinkedIn, and GitHub profile.

**Clear my corpus** deletes the session's corpus after a confirmation: its documents, chunks, vectors, and PCA file in `services/python/var/encoders`. Corpus `#1` can never be cleared. Clearing is refused with HTTP 409 while an embedding job runs for the same session or network.

Consumed pages are stored in the `page_usage` table under the same session and client-IP keys as the embedding job lock, so a new tab or an incognito window on the same network shares the allowance. Training and crawling only get the pages that remain. A job is charged for the pages it leaves stored: cancelled and duplicate-rejected jobs cost nothing, fully duplicate documents are not counted, and a failed job is charged only for documents it left behind. Usage resets after 14 days without activity and stays alive while the corpus is in use.

On an existing database whose application user cannot create tables, run `sudo mariadb corpus_fit < db_schema/page_usage.sql` before deploying.

Existing databases also need the covering retrieval-count index: `sudo mariadb corpus_fit < db_schema/chunks_presence.sql`. That adds virtual `vector_256_present` and `vector_32_present` columns and `chunks_document_present`. Until it is applied, question retrieval keeps the previous clustered chunk count.

Each session and each client IP may run one embedding job at a time. Closing the tab or losing the connection cancels the job before its next embedding batch and discards the partial work. Behind nginx, keep Next.js bound to `127.0.0.1` and forward `X-Real-IP`; forwarded headers from any non-loopback peer are ignored. People who share one public IP share this limit.

## Status

Résumé project. User-collection training, incremental training, webpage URL extraction and same-domain crawling, retrieval, Claude and local Qwen answer rewrite, the training page, and the synthetic known-item evaluator are implemented on this branch. The Britannica encoder and index are not included.

## Setup

Britannica encoder weights, the Britannica index, and model credentials are not included.

Copy `.env.example` to `.env.local` and fill in local values. Do not commit secrets. Credentials and local service URLs belong in `.env.local`:

- `NEXT_PUBLIC_BASE_PATH`: optional URL prefix for serving the web app under a sub-path such as `/corpusfit`. Leave it unset to serve at `/`. Set it before `npm run build` and keep the same value for `npm start`. The reverse proxy must forward the prefix unchanged. `PYTHON_SERVICE_URL` is unaffected
- `DATABASE_URL`: MariaDB connection for `corpus_fit`
- `PYTHON_SERVICE_URL`: Python service URL, default `http://127.0.0.1:8000`
- `PYTHON_SERVICE_TIMEOUT_MS`: Next.js `undici` headers/body timeout in milliseconds for Python service requests, default `0` (unlimited so long-running embedding and training streams do not hit Node's 5-minute `UND_ERR_BODY_TIMEOUT`)
- `CORPUSFIT_STREAM_HEARTBEAT_SECONDS`: interval in seconds between NDJSON keep-alive heartbeats emitted by `/collections/build` and `/collections/increment` while embedding or training runs silently, default `15` (`0` disables)
- `CORPUSFIT_CANCEL_GRACE_SECONDS`: delay before an embedding job is cancelled after its client disconnects, default `3`
- `CORPUSFIT_JOB_LEASE_SECONDS`: lease length for the one-job-per-user embedding lock, default `60`
- `CORPUSFIT_DOCUMENT_MARKDOWN_MAX_BYTES`: max UTF-8 byte length stored in `documents.markdown` before truncating cleanly to a bounded preview (default `4194304` / 4 MiB, hard-capped at 15 MiB to stay under MariaDB's 16 MiB `MEDIUMTEXT` and default `max_allowed_packet` limits; every chunk is still stored in full in `chunks.body`)
- `CORPUSFIT_EMBED_PROVIDER`: embedding provider override (`auto` default, `voyage`, `qwen`, or `stub`). In `auto` mode, setting `VOYAGE_API_KEY` selects Voyage AI automatically
- `VOYAGE_API_KEY`: Voyage AI API key (sent only as `Authorization: Bearer <key>` to `https://api.voyageai.com/v1/embeddings`; never logged or returned by `/health`)
- `VOYAGE_PROJECT_ID` and `VOYAGE_PROJECT_NAME`: optional Voyage project metadata displayed in `/health` and UI tooltips/logs (Voyage scopes API keys to projects server-side and does not use project HTTP headers)
- `VOYAGE_EMBED_MODEL`: Voyage embedding model, default `voyage-4-large`
- `VOYAGE_OUTPUT_DIMENSION`: output dimension for Matryoshka Voyage models (`256`, `512`, `1024` default, or `2048`)
- `VOYAGE_EMBED_BATCH_SIZE`: max chunks per Voyage `/v1/embeddings` request, default `128` (capped at Voyage's `1000`-item and per-model token limits: `120K` tokens for `voyage-4-large`)
- `VOYAGE_EMBED_TIMEOUT_SECONDS`: per-request Voyage HTTP timeout in seconds, default `120` (`0` disables)
- `VOYAGE_EMBED_MAX_RETRIES`: max retries with exponential backoff / `Retry-After` on HTTP 429 or transient 5xx/network errors, default `6`
- `EMBEDDING_API_URL` and `EMBEDDING_API_KEY`: unused legacy placeholders
- `CLAUDE_API_KEY`: Claude API key for answer generation (sent only as `Authorization: Bearer <key>` to `https://api.anthropic.com/v1/messages`; never logged or returned by `/health`). When unset, answers use local Qwen chat
- `CLAUDE_MODEL`: no longer used. Answers always use `claude-sonnet-5-6`, and any value left in an env file is ignored
- `CLAUDE_WORKSPACE_ID`: optional Claude workspace ID, required only for an organization-scoped API key
- `CLAUDE_TIMEOUT_SECONDS`: per-request Claude timeout in seconds, default `300` (`0` disables)
- `LLM_API_URL` and `LLM_API_KEY`: unused legacy placeholders
- `QWEN_EMBED_MODEL`: local fallback embedding model, default `qwen3-embedding:latest`
- `QWEN_CHAT_MODEL`: local chat model for the answer rewrite when `CLAUDE_API_KEY` is unset, default `qwen3:14b`
- `QWEN_EMBED_TIMEOUT_SECONDS`: per-batch Ollama embedding request timeout in seconds, default `600` (`0` disables)
- `QWEN_EMBED_BATCH_SIZE`: chunks sent per Ollama `/v1/embeddings` request, default `8` (`1` for strict single-chunk requests)
- `QWEN_CHAT_TIMEOUT_SECONDS`: Ollama chat rewrite request timeout in seconds, default `600` (`0` disables)

The Python service reads these settings from the process environment, then from repo-root `.env.local`, then from `.env`. A process environment value wins over the file. Local Qwen stays on `http://127.0.0.1:11434` (CorpusFit refuses any non-local host or non-11434 port for Qwen). Voyage requests go only to `https://api.voyageai.com/v1/embeddings`, and Claude requests go only to `https://api.anthropic.com/v1/messages`.

Apply `db_schema/schema.sql` to MariaDB 11.7 or later when initializing a fresh database. Existing databases created from an earlier schema are migrated automatically on first ingest via `ALTER TABLE documents ADD COLUMN IF NOT EXISTS page_count ...` and `ALTER TABLE chunks ADD COLUMN IF NOT EXISTS vector_full MEDIUMBLOB` (instant metadata-only DDL in MariaDB InnoDB), or you can run `ALTER TABLE chunks ADD COLUMN IF NOT EXISTS vector_full MEDIUMBLOB;` manually. Apply `db_schema/chunks_presence.sql` on an existing database so each question can count fitted chunks from a covering index.

Next.js (from the repository root):

```
npm install
npm run dev
```

The web app listens on http://localhost:3000.

```
npm test
```

The unit tests cover the 2500-page estimate, the combined collection page cap, Britannica preset routing and unauthorized corpus ID rejection, corpus `#1` read-only protection, session-cookie restore of a saved collection, session isolation, supported upload extensions (including `.tab`), the 20-question daily cap, log verbosity filtering, `/api/crawl` validation and proxying, and ask-answer formatting for a successful rewrite and a passage fallback. Restore-route tests do not need MariaDB. Python expiry tests use MariaDB when it is reachable.

Python tests (from `services/python`):

```
python -m unittest discover -s tests
```

`tests/test_device.py` checks device selection. With no GPU it asserts the CPU fallback. When a GPU is present, it fails if autoencoder training, projection, or retrieval matrix work did not run on that GPU. GPU-only cases are skipped only when no GPU is present. The CPU path is always covered. `CORPUSFIT_DEVICE=cpu` forces CPU even if a GPU is visible.

Python service (from `services/python`):

```
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
playwright install chromium
python -m corpusfit
```

On Unix, activate with `source .venv/bin/activate`. You can also install from `services/python/pyproject.toml` with `pip install -e ".[browser]"` followed by `playwright install chromium`.

`playwright install chromium` enables headless Chromium rendering for `/crawl` so JavaScript-rendered pages and dynamically injected `<a href>` links are extracted from the live DOM. If Playwright or Chromium is unavailable at runtime, `/crawl` automatically falls back to the built-in HTML parser and reports `html-fallback` in the response and developer log. All seed URLs, crawled links, and redirects are validated against SSRF rules (`http://` and `https://` only; DNS is resolved and loopback, private, link-local, multicast, CGNAT, and reserved addresses are blocked).

The crawl limit (`maxPages`, `max_pages` on the Python service) counts pages of text at 3,000 characters per page, with at least one page per web page. It defaults to 10 and accepts up to 2500, and it never exceeds the pages left in the user's 2500-page allowance. The crawler stops before adding a web page that would go over that limit. Same-domain crawls follow links up to 2500 levels deep. The total crawl timeout is 3 seconds per text page requested, with a 45-second minimum and a 7,500-second maximum. `/api/crawl` holds the request open until the crawl finishes, so a reverse proxy needs a read timeout above 7,500 seconds for full-size crawls.

`pip install torch` does not install the same build on every OS. The current PyPI Windows wheel is CPU-only (`2.16.0+cpu`, `torch.version.cuda` is unset). The current PyPI Linux wheel is CUDA-capable (`2.16.0+cu132`). `pip install -r requirements.txt` follows that default, so Linux gets a CUDA-capable Torch and Windows gets a CPU Torch.

On Windows, `pip install -r requirements.txt` is the CPU install and is enough when there is no GPU. When `nvidia-smi` shows a GPU, replace Torch with the CUDA 13.2 wheel after the requirements install:

```
pip install --upgrade torch --index-url https://download.pytorch.org/whl/cu132
```

That CUDA wheel still runs on CPU if CUDA later turns out to be unusable. Confirm the build with:

```
python -c "import torch; print(torch.__version__, torch.version.cuda, torch.cuda.is_available())"
```

A Windows GPU install should print a `+cu132` version. If the NVIDIA driver is older than CUDA 13.2, use the matching index from the PyTorch install selector instead of `cu132`.

The service listens on http://127.0.0.1:8000 and exposes `/health`, `/embed`, `/train`, `/project`, `/pages`, `/crawl`, `/collections/build`, `/collections/increment`, `/collections/clear`, `/page-usage`, `/ask`, and `/retrieve`. `/health` reports the selected compute device, the configured chat model, and Claude status. Until a third-party embedding model is configured, `/embed` returns deterministic stub vectors for local pipeline checks. The web train path calls local Qwen embeddings when that service is reachable. After retrieval, the web ask path rewrites the answer with Claude when configured, or with the local chat model when Ollama lists that model. Local Qwen stays on Ollama at `http://127.0.0.1:11434`; CorpusFit does not reimplement those embeddings or the chat model. If that process already uses the GPU, legacy autoencoder projection and in-process matrix work still use CUDA when Torch can allocate on it.

Device selection probes Torch CUDA first, then CuPy if that library is already installed. If no GPU is present, or Torch cannot use a CUDA runtime, the service logs the choice and uses NumPy on CPU. A GPU is not required. `CORPUSFIT_DEVICE=cpu` keeps the CPU path even when a GPU is visible.

Chunk and embed cleaned Markdown with local Qwen and MariaDB:

```
python -m corpusfit.ingest path\to\document.md
```

CLI ingest starts a new corpus for each document. Chunking splits cleaned Markdown into offline token windows with 25% overlap. Every `--document-type` (`narrative` [default], `web_page`, `analytical`) uses 128 tokens / 32 overlap unless `--max-tokens` is set. The training routes train every new user document at 128 tokens with 32-token overlap. Collections already stored with 512-token or retired 256-token chunks keep those chunks and remain searchable and incrementally trainable. `chunks.metadata` stores each chunk's `index`, `offset` (`start_char`), `end_char`, and `token_count` relative to the cleaned Markdown. The training page appends later documents to the same `corpus_id`.

Fit collection PCA-256 projections and populate `chunks.vector_256`. This also refits collections previously fitted with an autoencoder:

```
# Refit corpus 1 (Britannica)
python -m corpusfit.fit --corpus-id 1

# Verify whether saved {corpus_id}.npz matches stored chunks.vector_256 (read-only)
python -m corpusfit.fit --corpus-id 1 --verify-256

# Re-embed stored chunks.body with the current provider (Voyage voyage-4-large / 1024-d)
# into chunks.vector_full CFV1 float32 blobs. Resume-safe: skips rows that already
# have vector_full. Does not delete the corpus, change chunk text, or overwrite
# vector_1500 / vector_256 / vector_32. Allowed for corpus id 1.
python -m corpusfit.fit --corpus-id 1 --reembed
```

`--reembed` requires `--corpus-id` and cannot be combined with `--stage` or `--verify-256`. It uses the active provider's paid-rate batch size (Voyage default 128) and retries HTTP 429. If `chunks.vector_full` is missing, the command fails with a clear error instead of writing 1024-d values into `vector_1500`. After a successful re-embed, refit with `python -m corpusfit.fit --corpus-id 1` so `{corpus_id}.npz` matches the new 1024-d width.

Projections are saved under `services/python/var/encoders/{corpus_id}.npz`. Each corpus is fitted on its own embeddings only. The 32-d stage is no longer trained. `--stage both` is accepted and fits only PCA-256, and `--stage 32` is rejected. Refitting removes that corpus's stale `.train.npz` and `.32*.npz` files.

Retrieve passages for a question against one fitted corpus:

```
python -m corpusfit.retrieve --corpus-id 1 --question "What is a piston?"
```

The question is chunked with the same rules as documents, embedded with the active provider (Voyage AI or local Qwen), and projected through `{corpus_id}.npz`. Live retrieval depends on the corpus's fitted chunk count (`TIERED_CHUNK_THRESHOLD = 10,000`, overridable via `CORPUSFIT_TIERED_CHUNK_THRESHOLD`):

- **Corpora with `> 10,000` chunks**: take the 200 chunks with the highest PCA-256 cosine from vectors kept in the Python process, with no cutoff, and re-rank them by full-vector cosine. The 256-d matrix is loaded once per corpus (corpus `#1` is loaded when the Python service starts) and dropped after that corpus is trained, incrementally trained, cleared, or expired.
- **Corpora with `<= 10,000` chunks**: score every full vector exactly.

The training panel shows which of these applies. Before training, `/chunk-counts` counts the chunks of each uploaded document at 128 tokens, and the estimate assumes that size. After training, the panel shows the actual chunk count.

Both keep 5 to 8 hits via the steepest consecutive dropoff.

Collections still fitted with a legacy autoencoder keep the previous cascade until they are refit. Above 10,000 chunks that is 32-d (`>= 0.90`, `CORPUSFIT_COARSE_COSINE_MIN`) then 256-d (`>= 0.75`, `CORPUSFIT_TIERED_MANIFOLD_COSINE_MIN`) then full vectors, falling back to 256-d (`>= 0.45`, `CORPUSFIT_MANIFOLD_COSINE_MIN`) when the 32-d stage is unavailable. At or below 10,000 chunks it is 256-d (`>= 0.45`) then full vectors.

Both paths score all full-vector candidates in one batched matrix multiply on the CPU, keeping each candidate's best cosine against any question chunk.

The retrieve CLI prints those passages and stage counts. The web ask path surfaces the active retrieval path, per-stage candidate counts, and any fallback notice in the Developer Log, and rewrites the answer with Claude or local Qwen chat when available.

Score retrieval with synthetic known-item questions built from stored chunks:

```
python -m corpusfit.known_item --corpus-id 1
```

Each eligible chunk becomes a question whose relevant set is that chunk id. Neighboring chunks are not treated as relevant. `k` is the same dropoff `keep_count` retrieval already uses. Recall@k and Hit Rate@k are logged per `corpus_id`. `--generate-only` prints the questions without retrieval.
