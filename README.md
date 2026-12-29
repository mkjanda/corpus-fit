# CorpusFit

Per-collection embedding compression for document question-answering.

CorpusFit lets a user upload a document collection, train a collection-specific autoencoder, and ask questions against those pages. Each collection is embedded, then fitted with its own bottleneck autoencoder that projects the original high-dimensional embeddings onto a lower-dimensional non-linear manifold. Retrieval uses the reduced vectors for speed and re-ranks with the original embeddings for precision.

The intended default collection is the 1911 Encyclopædia Britannica. That encoder and index are not shipped in this repository. User collections are trained independently and never mixed with Britannica or with another session.

## Features

- Training page at `/`: upload documents or fetch/crawl webpages, train a collection, ask questions against your own documents or **The Encyclopedia Britannica (1911)** (`corpus_id = 1`, ready immediately with no upload required), and read a rewritten answer plus the retrieved passages
- User collections from PDF, Word (`.docx`), Markdown, plain text, tab-delimited (`.tab`) files, and fetched/crawled webpages (Playwright headless Chromium DOM extraction with HTML fallback, same-domain BFS link crawling, and SSRF protection)
- Incremental addition to a trained user collection fine-tunes that collection only
- Two-stage retrieval: 256-dimensional manifold search followed by full-dimension re-ranking (`1024-d` with Voyage `voyage-4-large` by default, or `1500-d` with local Qwen)
- On-screen developer log with selectable verbosity (`error`, `warn`, `info`, `debug`) and color-coded levels
- Session identity via a long-lived httpOnly cookie
- Reloading the training page with that cookie restores the session’s saved collection from MariaDB
- User collections expire two weeks after last access and are then deleted; The Encyclopedia Britannica (1911) (`corpus_id = 1`) never expires
- 20 questions per day per session
- 200 pages of uploaded documents per collection, including documents already trained

When `VOYAGE_API_KEY` is configured (in the environment or repo-root `.env.local`), CorpusFit embeds corpus chunks (`input_type="document"`) and search questions (`input_type="query"`) with Voyage AI's `voyage-4-large` model (`1024-d` by default, configurable via `VOYAGE_EMBED_MODEL` and `VOYAGE_OUTPUT_DIMENSION`). When `VOYAGE_API_KEY` is unset (or `CORPUSFIT_EMBED_PROVIDER=qwen`), embeddings use local Qwen (`QWEN_EMBED_MODEL`, default `qwen3-embedding:latest`, `1500-d`), with deterministic stub vectors if Ollama is down. After retrieval, the ask path writes the answer with Claude when `CLAUDE_API_KEY` is configured (default `claude-sonnet-5-6`), and otherwise with local Qwen chat (`QWEN_CHAT_MODEL`, default `qwen3:14b`) when Ollama is reachable. Both use the same prompt. The chat model is not used for embeddings. Retrieved passages stay available under the answer. If the answer model is unavailable, the answer falls back to the re-ranked passages and says so. **The Encyclopedia Britannica (1911)** (`corpus_id = 1`) is selectable as a read-only query source when populated in MariaDB with its encoder (`1.npz`), and is unconditionally protected from user overwrites, appends, deletions, and session pruning. Highlighted answer spans and optional display name or PIN are not implemented on this branch.

## Architecture

```
documents → clean → chunk → embed (Voyage 1024-d / Qwen 1500-d)
                              ↓
                    train collection autoencoder
                              ↓
                    project → store 256-d vectors
                              ↓
question → embed → project → 256-d nearest neighbors
                              ↓
                    re-rank with full-dimension cosine
                              ↓
                    top passages
                              ↓
                    Claude or local Qwen chat rewrite
                    (fallback: show passages)
```

The autoencoder is a small feed-forward bottleneck network (`1024 → 768 → 512 → 256` for default Voyage `1024-d` embeddings, `2048 → 1024 → 512 → 256` for `2048-d`, or `1500 → 1024 → 512 → 256` for local Qwen `1500-d`) trained with reconstruction loss on the collection’s own embeddings. The non-linear bottleneck preserves nearest-neighbor structure more faithfully than a linear projection of the same rank for many document sets. The encoder is retained; the decoder is discarded after training. Every user collection receives its own encoder trained only on its embeddings, and saved `.npz` encoders record their input width automatically.

Reduced vectors (`chunks.vector_256`) and original full embeddings (`chunks.vector_full` for Voyage / non-1500-d widths, `chunks.vector_1500` for 1500-d Qwen) are both stored. At query time the 256-d index supplies candidates; the original full-dimension vectors re-rank them.

## Training page

The home page is the training and question interface. It shows live status for the Python service, Claude (when configured), local Qwen, MariaDB, and the daily question count. On laptop and desktop widths (960px and wider), upload and training sit in the left column (2/5 width, 40%) and asking and answers sit in the right column (3/5 width, 60%). On narrower phone screens, those sections stay in a single-column stack.

Upload PDF, Word, Markdown, text, or `.tab` files with the file button or drag-and-drop area—or enter an `http://`/`https://` webpage URL to extract readable Markdown and optionally crawl same-domain links (enabled by default with a configurable max-pages cap). Crawled pages stage as `.md` documents with `# Title` and `Source:` headers, support per-document **Narrative** (default, 128-token chunks), **Web Page** (256-token chunks), or **Analytical** (512-token chunks, all with 25% overlap) radios, can be removed before training, and count toward the same 200-page limit. Progress messages stream while the run converts, embeds, trains, and projects. After a successful train, ask questions against your collection—or switch the **Source** selector in `03 Ask a question` to **The Encyclopedia Britannica (1911)** (`corpus #1`) to ask immediately without uploading or training documents. When Claude is configured, the **Model** selector in `03 Ask a question` picks the Claude model for the next question. The answer panel shows the active source badge, the model that wrote the answer, the rewritten answer when chat is available, and lists the retrieved passages inside a bounded scrollable container so long answers stay readable without pushing the developer log out of view.

PDF page counts are read from the file. Word, Markdown, plain text, and `.tab` files do not carry a reliable printed page count, so those files are estimated at 3,000 characters per page. The page and the train endpoints both enforce a 200-page collection limit. That limit covers the whole collection, including documents that were already trained.

Each browser session may ask 20 questions per UTC day. The count is stored on the server under `var/question-quota.json`, keyed by the session cookie, and mirrored in `localStorage` so a reload keeps the same remaining count. A question is counted only after retrieval succeeds.

## Incremental training

After a collection has been trained, new documents can be added and trained again without rebuilding the collection from scratch. Changing the file list does not silently clear a finished collection. Trained documents stay in the collection; only files that have not been trained yet can be removed.

New documents are converted, chunked, and embedded, then stored under the existing `corpus_id`. Documents and chunks that were already in the collection stay.

Incremental training continues from the saved autoencoder weights for that corpus. It fine-tunes on the new chunk vectors plus a replay sample of the existing vectors, then saves the updated encoder. If the encoder changes, every chunk in that corpus is re-projected to 256 dimensions so retrieval stays consistent. Query-time ranking, the 0.45 manifold filter, and the dropoff cutoff are unchanged.

## Developer log

The interface includes a developer log that records uploads, webpage crawls (engine used: headless Chromium vs HTML fallback, pages extracted, same-domain links discovered and followed, skipped URLs or budget stops), removals, page-limit checks, training progress, incremental training, retrieval steps, question counts, timings, and errors. Training records the reconstruction loss from comparing the forward-pass input matrix with the decoder reconstruction. A question records the nearest-neighbor 256-d candidate count and each kept hit's 256-d and 1500-d scores. On laptop and desktop widths (`960px` and wider), the log stays open in a bottom dock sized so 8–12 entries remain visible alongside the two-column workspace while long answers and cited passages scroll inside the answer panel. On phone widths (`<= 700px`), the log collapses by default into a compact bottom bar with a live latest-entry preview and expands into a scrollable drawer on demand. Verbosity is selectable (`error`, `warn`, `info`, `debug`). Choosing a level shows that level and every stricter one. Entries are color-coded by level. The log can be cleared.

### Training and retrieval statistics

`services/python/corpusfit/metrics.py` records read-only statistics and writes them to the `corpusfit.metrics` logger. The same statistics appear in the developer log and in the `corpusfit.fit` and `corpusfit.retrieve` CLI output.

- **Training** reports the run configuration, per-epoch and final variance explained, the PCA ceiling at the same rank, relative weight change, dead and active ReLU units, how much the projected vectors share one direction, neighbor-preservation recall@10 and @100, and training and projection time. A warning is shown when variance explained is below 80% of PCA's or neighbor recall@100 is below 0.9.
- **Retrieval** reports each filter's pass fraction, stage timings, 256-d score spread, each kept hit's margin above the 256-d cutoff and its rank in the 256-d ordering, the rank correlation between 256-d and full-vector scores, full-vector score percentiles, the keep cutoff, nonzero 256-d units in the question, and separate retrieval and answer times. A warning is shown when a filter stage returns nothing or a kept hit ranks in the bottom 10% of the 256-d candidates.

Training statistics use fixed-size samples. They contain only aggregate numbers and configuration, and they do not change training or retrieval results.

## Stack

- Next.js (React) frontend and API routes
- Python service for page counts, ingest, training, projection, and retrieval. Linux `pip install torch` installs a CUDA-capable wheel. Windows `pip install torch` installs a CPU-only wheel, so a Windows NVIDIA GPU needs the CUDA Torch index. A usable CUDA GPU is used for autoencoder training, projection, and the in-process 256-d retrieval filter; otherwise those steps stay on CPU. Full-vector retrieval scoring always runs as one batched CPU matrix multiply
- MariaDB for corpus, document, and chunk rows, including full-dimension embeddings (`chunks.vector_full` / `chunks.vector_1500`) and `256-d` manifold vectors (`chunks.vector_256`)
- Voyage AI (`https://api.voyageai.com/v1/embeddings`) when `VOYAGE_API_KEY` is configured: defaults to `voyage-4-large` (`1024-d`, Matryoshka `256`/`512`/`1024`/`2048`), sending `input_type="document"` for corpus chunks and `input_type="query"` for questions, with token- and item-bounded batching plus retry/backoff on HTTP 429/5xx
- Claude (`https://api.anthropic.com/v1/messages`) when `CLAUDE_API_KEY` is configured: writes the answer from the retrieved passages. Supported models are `claude-sonnet-5-6` (default), `claude-opus-5-6`, `claude-haiku-5-5`, and `claude-fable-5-2`
- Local Qwen at `http://127.0.0.1:11434`: answer rewrite with `QWEN_CHAT_MODEL` (default `qwen3:14b`) when Claude is not configured and fallback embeddings with `QWEN_EMBED_MODEL` (default `qwen3-embedding:latest`, `1500-d`) when Voyage is not configured. Chat and local Qwen embeddings stay on that local Ollama host and port. If neither Voyage nor local Qwen is available, the web train and ask paths use deterministic stub vectors and say so. If chat is unreachable, ask falls back to the retrieved passages

## Identity and limits

No accounts. A long random token is stored in an httpOnly cookie (`corpusfit_session`) on first use and identifies the browser session. Collections belong to that session. A later `GET` that includes the cookie loads that session’s corpus from MariaDB and restores documents, page counts, training readiness, and ask readiness. Reloading the page does not create a new empty corpus. One session cannot load another session’s corpus. Britannica remains the read-only preset query source (`corpus_id = 1`) and is never treated as the user’s session collection.

User collections expire two weeks after `corpus.last_access`, not two weeks after the corpus was created. Asking a question, training, or restoring the collection refreshes `last_access`. A non-Britannica corpus is deleted only when `last_access` is more than 14 days old. Expired corpora and their documents, chunks, and encoder files are deleted. Corpus `#1` never expires and is never deleted, pruned, claimed, overwritten, or reassigned by session cleanup. Search engines are discouraged; the instance is linked only from the author’s résumé, LinkedIn, and GitHub profile.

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
- `CLAUDE_MODEL`: default Claude model, `claude-sonnet-5-6` when unset. Allowed values are `claude-sonnet-5-6`, `claude-opus-5-6`, `claude-haiku-5-5`, and `claude-fable-5-2`. The UI **Model** selector overrides it for each question, and the server rejects any other model
- `CLAUDE_WORKSPACE_ID`: optional Claude workspace ID, required only for an organization-scoped API key
- `CLAUDE_TIMEOUT_SECONDS`: per-request Claude timeout in seconds, default `300` (`0` disables)
- `LLM_API_URL` and `LLM_API_KEY`: unused legacy placeholders
- `QWEN_EMBED_MODEL`: local fallback embedding model, default `qwen3-embedding:latest`
- `QWEN_CHAT_MODEL`: local chat model for the answer rewrite when `CLAUDE_API_KEY` is unset, default `qwen3:14b`
- `QWEN_EMBED_TIMEOUT_SECONDS`: per-batch Ollama embedding request timeout in seconds, default `600` (`0` disables)
- `QWEN_EMBED_BATCH_SIZE`: chunks sent per Ollama `/v1/embeddings` request, default `8` (`1` for strict single-chunk requests)
- `QWEN_CHAT_TIMEOUT_SECONDS`: Ollama chat rewrite request timeout in seconds, default `600` (`0` disables)

The Python service reads these settings from the process environment, then from repo-root `.env.local`, then from `.env`. A process environment value wins over the file. Local Qwen stays on `http://127.0.0.1:11434` (CorpusFit refuses any non-local host or non-11434 port for Qwen). Voyage requests go only to `https://api.voyageai.com/v1/embeddings`, and Claude requests go only to `https://api.anthropic.com/v1/messages`.

Apply `db_schema/schema.sql` to MariaDB 11.7 or later when initializing a fresh database. Existing databases created from an earlier schema are migrated automatically on first ingest via `ALTER TABLE documents ADD COLUMN IF NOT EXISTS page_count ...` and `ALTER TABLE chunks ADD COLUMN IF NOT EXISTS vector_full MEDIUMBLOB` (instant metadata-only DDL in MariaDB InnoDB), or you can run `ALTER TABLE chunks ADD COLUMN IF NOT EXISTS vector_full MEDIUMBLOB;` manually.

Next.js (from the repository root):

```
npm install
npm run dev
```

The web app listens on http://localhost:3000.

```
npm test
```

The unit tests cover the 200-page estimate, the combined collection page cap, Britannica preset routing and unauthorized corpus ID rejection, corpus `#1` read-only protection, session-cookie restore of a saved collection, session isolation, supported upload extensions (including `.tab`), the 20-question daily cap, log verbosity filtering, `/api/crawl` validation and proxying, and ask-answer formatting for a successful rewrite and a passage fallback. Restore-route tests do not need MariaDB. Python expiry tests use MariaDB when it is reachable.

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

The service listens on http://127.0.0.1:8000 and exposes `/health`, `/embed`, `/train`, `/project`, `/pages`, `/crawl`, `/collections/build`, `/collections/increment`, `/ask`, and `/retrieve`. `/health` reports the selected compute device, the configured chat model, and Claude status. Until a third-party embedding model is configured, `/embed` returns deterministic stub vectors for local pipeline checks. The web train path calls local Qwen embeddings when that service is reachable. After retrieval, the web ask path rewrites the answer with Claude when configured, or with the local chat model when Ollama lists that model. Local Qwen stays on Ollama at `http://127.0.0.1:11434`; CorpusFit does not reimplement those embeddings or the chat model. If that process already uses the GPU, autoencoder training, projection, and in-process matrix work still use CUDA when Torch can allocate on it.

Device selection probes Torch CUDA first, then CuPy if that library is already installed. If no GPU is present, or Torch cannot use a CUDA runtime, the service logs the choice and uses NumPy on CPU. A GPU is not required. `CORPUSFIT_DEVICE=cpu` keeps the CPU path even when a GPU is visible.

Chunk and embed cleaned Markdown with local Qwen and MariaDB:

```
python -m corpusfit.ingest path\to\document.md
```

CLI ingest starts a new corpus for each document. Chunking splits cleaned Markdown into offline token windows with 25% overlap (`--document-type narrative` [default] for 128 tokens / 32 overlap, `--document-type web_page` for 256 tokens / 64 overlap, `--document-type analytical` for 512 tokens / 128 overlap). `chunks.metadata` stores each chunk's `index`, `offset` (`start_char`), `end_char`, and `token_count` relative to the cleaned Markdown. The training page appends later documents to the same `corpus_id`.

Train collection autoencoders and populate `chunks.vector_256` and/or the staged `256 → 128 → 64 → 32` stepdown `chunks.vector_32`:

```
# Backfill chunks.vector_32 directly from existing chunks.vector_256 (does not modify vector_256)
python -m corpusfit.fit --stage 32
python -m corpusfit.fit --corpus-id 1 --stage 32

# Verify whether saved {corpus_id}.npz matches stored chunks.vector_256 (read-only)
python -m corpusfit.fit --corpus-id 1 --verify-256

# Recalculate chunks.vector_256 only (default when --stage is omitted)
python -m corpusfit.fit --stage 256
python -m corpusfit.fit --corpus-id 1

# Recalculate chunks.vector_256 and then chunks.vector_32
python -m corpusfit.fit --corpus-id 1 --stage both

# Re-embed stored chunks.body with the current provider (Voyage voyage-4-large / 1024-d)
# into chunks.vector_full CFV1 float32 blobs. Resume-safe: skips rows that already
# have vector_full. Does not delete the corpus, change chunk text, or overwrite
# vector_1500 / vector_256 / vector_32. Allowed for corpus id 1.
python -m corpusfit.fit --corpus-id 1 --reembed
```

`--reembed` requires `--corpus-id` and cannot be combined with `--stage` or `--verify-256`. It uses the active provider's paid-rate batch size (Voyage default 128) and retries HTTP 429. If `chunks.vector_full` is missing, the command fails with a clear error instead of writing 1024-d values into `vector_1500`. After a successful re-embed, retrain with `--stage both` so `{corpus_id}.npz` matches the new 1024-d width.

The 256-d network (`D → ... → 256`, e.g. `1500 → 1024 → 512 → 256` or `1024 → 768 → 512 → 256`) and the staged 32-d stepdown (`256 → 128 → 64 → 32`, with internal L2-normalization of `vector_256` inputs and a signed linear 32-d bottleneck) are trained with reconstruction loss. Encoders and checkpoints are saved under `services/python/var/encoders` (`{corpus_id}.npz` / `{corpus_id}.train.npz` and `{corpus_id}.32.npz` / `{corpus_id}.32.train.npz`). Each corpus is fitted on its own embeddings only. New web builds and incremental trains automatically populate both `vector_256` and `vector_32`.

Retrieve passages for a question against one fitted corpus:

```
python -m corpusfit.retrieve --corpus-id 1 --question "What is a piston?"
```

The question is chunked with the same rules as documents, embedded with the active provider (Voyage AI or local Qwen), and projected through `{corpus_id}.npz` (and `{corpus_id}.32.npz` when the tiered 32-d cascade activates). Live retrieval uses a tiered cosine cascade keyed on the corpus's fitted chunk count (`TIERED_CHUNK_THRESHOLD = 10,000`, overridable via `CORPUSFIT_TIERED_CHUNK_THRESHOLD`):

- **Corpora with `> 10,000` chunks**:
  1. **32-d stage** (`chunks.vector_32`): filter candidates with cosine similarity `>= 0.90` (MariaDB `VEC_DISTANCE_COSINE <= 0.10`, overridable via `CORPUSFIT_COARSE_COSINE_MIN`).
  2. **256-d stage** (`chunks.vector_256`): evaluate those survivors and keep candidates with cosine similarity `>= 0.75` (`VEC_DISTANCE_COSINE <= 0.25`, overridable via `CORPUSFIT_TIERED_MANIFOLD_COSINE_MIN`).
  3. **Full-vector stage** (`chunks.vector_full` or legacy `chunks.vector_1500`): score and rank passing candidates by full-vector cosine similarity, then keep 5 to 8 hits via the steepest consecutive dropoff.
  - If a `> 10,000`-chunk corpus does not yet have `{corpus_id}.32.npz` or fully populated `chunks.vector_32`, retrieval logs a warning and falls back gracefully to the 256-d (`>= 0.45`) → full-vector path.
- **Corpora with `<= 10,000` chunks**:
  1. Skip the 32-d stage.
  2. **256-d stage** (`chunks.vector_256`): filter candidates with cosine similarity `>= 0.45` (`VEC_DISTANCE_COSINE <= 0.55`, overridable via `CORPUSFIT_MANIFOLD_COSINE_MIN`).
  3. **Full-vector stage** (`chunks.vector_full` or legacy `chunks.vector_1500`): score and rank passing candidates and apply the 5-to-8 dropoff cutoff.

Both paths score all full-vector candidates in one batched matrix multiply on the CPU, keeping each candidate's best cosine against any question chunk.

The retrieve CLI prints those passages and stage counts. The web ask path surfaces the active retrieval path, per-stage candidate counts, and any fallback notice in the Developer Log, and rewrites the answer with Claude or local Qwen chat when available.

Score retrieval with synthetic known-item questions built from stored chunks:

```
python -m corpusfit.known_item --corpus-id 1
```

Each eligible chunk becomes a question whose relevant set is that chunk id. Neighboring chunks are not treated as relevant. `k` is the same dropoff `keep_count` retrieval already uses. Recall@k and Hit Rate@k are logged per `corpus_id`. `--generate-only` prints the questions without retrieval.
