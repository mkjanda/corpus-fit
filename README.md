# CorpusFit

Per-collection embedding compression for document question-answering.

CorpusFit lets a user upload a document collection, train a collection-specific autoencoder, and ask questions against those pages. Each collection is embedded, then fitted with its own bottleneck autoencoder that projects the original high-dimensional embeddings onto a lower-dimensional non-linear manifold. Retrieval uses the reduced vectors for speed and re-ranks with the original embeddings for precision.

The intended default collection is the 1911 Encyclopædia Britannica. That encoder and index are not shipped in this repository. User collections are trained independently and never mixed with Britannica or with another session.

## Features

- Training page at `/`: upload documents or fetch/crawl webpages, train a collection, ask questions, and read a rewritten answer plus the retrieved passages
- User collections from PDF, Word (`.docx`), Markdown, plain text, tab-delimited (`.tab`) files, and fetched/crawled webpages (Playwright headless Chromium DOM extraction with HTML fallback, same-domain BFS link crawling, and SSRF protection)
- Incremental addition to a trained user collection fine-tunes that collection only
- Two-stage retrieval: 256-dimensional manifold search followed by 1500-dimensional re-ranking
- On-screen developer log with selectable verbosity (`error`, `warn`, `info`, `debug`) and color-coded levels
- Session identity via a long-lived httpOnly cookie
- 20 questions per day per session
- 50 pages of uploaded documents per collection, including documents already trained

After retrieval, the ask path rewrites the answer with local Qwen chat when Ollama is reachable. The default chat model is `qwen3:14b` (`QWEN_CHAT_MODEL`). Embeddings still use `QWEN_EMBED_MODEL`, default `qwen3-embedding:latest`. The chat model is not used for embeddings. Retrieved passages stay available under the answer. If Ollama or the chat model is unavailable, the answer falls back to the re-ranked passages and says so. Britannica search, highlighted answer spans, and optional display name or PIN are not implemented on this branch.

## Architecture

```
documents → clean → chunk → embed (1500-d)
                              ↓
                    train collection autoencoder
                              ↓
                    project → store 256-d vectors
                              ↓
question → embed → project → 256-d nearest neighbors
                              ↓
                    re-rank with 1500-d cosine
                              ↓
                    top passages
                              ↓
                    local Qwen chat rewrite
                    (fallback: show passages)
```

The autoencoder is a small feed-forward network (1500 → 1024 → 512 → 256) trained with reconstruction loss on the collection’s own embeddings. The non-linear bottleneck preserves nearest-neighbor structure more faithfully than a linear projection of the same rank for many document sets. The encoder is retained; the decoder is discarded after training. Every user collection receives its own encoder trained only on its embeddings.

Reduced vectors and original embeddings are both stored. At query time the 256-d index supplies candidates; the original 1500-d vectors re-rank them.

## Training page

The home page is the training and question interface. It shows live status for the Python service, local Qwen, MariaDB, and the daily question count. On laptop and desktop widths (960px and wider), upload and training sit in the left column (2/5 width, 40%) and asking and answers sit in the right column (3/5 width, 60%). On narrower phone screens, those sections stay in a single-column stack.

Upload PDF, Word, Markdown, text, or `.tab` files with the file button or drag-and-drop area—or enter an `http://`/`https://` webpage URL to extract readable Markdown and optionally crawl same-domain links (enabled by default with a configurable max-pages cap). Crawled pages stage as `.md` documents with `# Title` and `Source:` headers, support per-document **Narrative** (default, 128-token chunks), **Web Page** (256-token chunks), or **Analytical** (512-token chunks, all with 25% overlap) radios, can be removed before training, and count toward the same 50-page limit. Progress messages stream while the run converts, embeds, trains, and projects. After a successful train, ask questions against that collection. The answer panel shows the local Qwen rewrite when chat is available and lists the retrieved passages inside a bounded scrollable container so long answers stay readable without pushing the developer log out of view.

PDF page counts are read from the file. Word, Markdown, plain text, and `.tab` files do not carry a reliable printed page count, so those files are estimated at 3,000 characters per page. The page and the train endpoints both enforce a 50-page collection limit. That limit covers the whole collection, including documents that were already trained.

Each browser session may ask 20 questions per UTC day. The count is stored on the server under `var/question-quota.json`, keyed by the session cookie, and mirrored in `localStorage` so a reload keeps the same remaining count. A question is counted only after retrieval succeeds.

## Incremental training

After a collection has been trained, new documents can be added and trained again without rebuilding the collection from scratch. Changing the file list does not silently clear a finished collection. Trained documents stay in the collection; only files that have not been trained yet can be removed.

New documents are converted, chunked, and embedded, then stored under the existing `corpus_id`. Documents and chunks that were already in the collection stay.

Incremental training continues from the saved autoencoder weights for that corpus. It fine-tunes on the new chunk vectors plus a replay sample of the existing vectors, then saves the updated encoder. If the encoder changes, every chunk in that corpus is re-projected to 256 dimensions so retrieval stays consistent. Query-time ranking, the 0.45 manifold filter, and the dropoff cutoff are unchanged.

## Developer log

The interface includes a developer log that records uploads, webpage crawls (engine used: headless Chromium vs HTML fallback, pages extracted, same-domain links discovered and followed, skipped URLs or budget stops), removals, page-limit checks, training progress, incremental training, retrieval steps, question counts, timings, and errors. Training records the reconstruction loss from comparing the forward-pass input matrix with the decoder reconstruction. A question records the nearest-neighbor 256-d candidate count and each kept hit's 256-d and 1500-d scores. On laptop and desktop widths (`960px` and wider), the log stays open in a bottom dock sized so 8–12 entries remain visible alongside the two-column workspace while long answers and cited passages scroll inside the answer panel. On phone widths (`<= 700px`), the log collapses by default into a compact bottom bar with a live latest-entry preview and expands into a scrollable drawer on demand. Verbosity is selectable (`error`, `warn`, `info`, `debug`). Choosing a level shows that level and every stricter one. Entries are color-coded by level. The log can be cleared.

## Stack

- Next.js (React) frontend and API routes
- Python service for page counts, ingest, training, projection, and retrieval. Linux `pip install torch` installs a CUDA-capable wheel. Windows `pip install torch` installs a CPU-only wheel, so a Windows NVIDIA GPU needs the CUDA Torch index. A usable CUDA GPU is used for autoencoder training, projection, and retrieval matrix work; otherwise those steps stay on CPU
- MariaDB for corpus, document, and chunk rows, including 1500-d and 256-d vectors
- Local Qwen at `http://127.0.0.1:11434`: embeddings with `QWEN_EMBED_MODEL` (default `qwen3-embedding:latest`) and answer rewrite with `QWEN_CHAT_MODEL` (default `qwen3:14b`). Chat and embeddings stay on that local Ollama host and port. If embeddings are unreachable, the web train and ask paths use deterministic stub vectors and say so. If chat is unreachable, ask falls back to the retrieved passages

## Identity and limits

No accounts. A long random token is stored in an httpOnly cookie on first use and identifies the browser session. Collections belong to that session. Search engines are discouraged; the instance is linked only from the author’s résumé, LinkedIn, and GitHub profile.

## Status

Résumé project. User-collection training, incremental training, webpage URL extraction and same-domain crawling, retrieval, local Qwen answer rewrite, the training page, and the synthetic known-item evaluator are implemented on this branch. The Britannica encoder and index and third-party language-model answers are not included.

## Setup

Britannica encoder weights, the Britannica index, and model credentials are not included.

Copy `.env.example` to `.env.local` and fill in local values. Do not commit secrets. Credentials and local service URLs belong in `.env.local`:

- `DATABASE_URL`: MariaDB connection for `corpus_fit`
- `PYTHON_SERVICE_URL`: Python service URL, default `http://127.0.0.1:8000`
- `PYTHON_SERVICE_TIMEOUT_MS`: Next.js `undici` headers/body timeout in milliseconds for Python service requests, default `0` (unlimited so long-running embedding and training streams do not hit Node's 5-minute `UND_ERR_BODY_TIMEOUT`)
- `CORPUSFIT_STREAM_HEARTBEAT_SECONDS`: interval in seconds between NDJSON keep-alive heartbeats emitted by `/collections/build` and `/collections/increment` while embedding or training runs silently, default `15` (`0` disables)
- `CORPUSFIT_DOCUMENT_MARKDOWN_MAX_BYTES`: max UTF-8 byte length stored in `documents.markdown` before truncating cleanly to a bounded preview (default `4194304` / 4 MiB, hard-capped at 15 MiB to stay under MariaDB's 16 MiB `MEDIUMTEXT` and default `max_allowed_packet` limits; every chunk is still stored in full in `chunks.body`)
- `EMBEDDING_API_URL` and `EMBEDDING_API_KEY`: unused until a third-party embedding client is added
- `LLM_API_URL` and `LLM_API_KEY`: unused; the rewrite uses local Ollama instead of a third-party language-model API
- `QWEN_EMBED_MODEL`: local embedding model, default `qwen3-embedding:latest`
- `QWEN_CHAT_MODEL`: local chat model for the answer rewrite, default `qwen3:14b`
- `QWEN_EMBED_TIMEOUT_SECONDS`: per-batch Ollama embedding request timeout in seconds, default `600` (`0` disables)
- `QWEN_EMBED_BATCH_SIZE`: chunks sent per Ollama `/v1/embeddings` request, default `8` (`1` for strict single-chunk requests)
- `QWEN_CHAT_TIMEOUT_SECONDS`: Ollama chat rewrite request timeout in seconds, default `600` (`0` disables)

The Python service also reads `DATABASE_URL`, `QWEN_EMBED_MODEL`, `QWEN_CHAT_MODEL`, `QWEN_EMBED_TIMEOUT_SECONDS`, `QWEN_EMBED_BATCH_SIZE`, `QWEN_CHAT_TIMEOUT_SECONDS`, `CORPUSFIT_STREAM_HEARTBEAT_SECONDS`, and `CORPUSFIT_DOCUMENT_MARKDOWN_MAX_BYTES` from the process environment, then from repo-root `.env.local`, then from `.env`. A process environment value wins over the file. If neither the environment nor the files set a Qwen model key, the defaults remain `qwen3-embedding:latest` and `qwen3:14b`. Put those keys in `.env.local` on a Linux deployment and restart the Python service. Local Qwen is expected at `http://127.0.0.1:11434` and does not use those API key fields. CorpusFit refuses to send embedding or chat data to a non-local host, and it refuses any Qwen URL whose port is not 11434.

Apply `db_schema/schema.sql` to MariaDB 11.7 or later when a database is available. That schema includes `documents.page_count`, which incremental training uses for the combined 50-page limit.

Next.js (from the repository root):

```
npm install
npm run dev
```

The web app listens on http://localhost:3000.

```
npm test
```

The unit tests cover the 50-page estimate, the combined collection page cap, supported upload extensions (including `.tab`), the 20-question daily cap, log verbosity filtering, `/api/crawl` validation and proxying, and ask-answer formatting for a successful rewrite and a passage fallback. They do not need MariaDB.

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

The service listens on http://127.0.0.1:8000 and exposes `/health`, `/embed`, `/train`, `/project`, `/pages`, `/crawl`, `/collections/build`, `/collections/increment`, and `/retrieve`. `/health` reports the selected compute device and the configured chat model. Until a third-party embedding model is configured, `/embed` returns deterministic stub vectors for local pipeline checks. The web train path calls local Qwen embeddings when that service is reachable. After retrieval, the web ask path rewrites the answer with the local chat model when Ollama lists that model. Local Qwen stays on Ollama at `http://127.0.0.1:11434`; CorpusFit does not reimplement those embeddings or the chat model. If that process already uses the GPU, autoencoder training, projection, and in-process matrix work still use CUDA when Torch can allocate on it.

Device selection probes Torch CUDA first, then CuPy if that library is already installed. If no GPU is present, or Torch cannot use a CUDA runtime, the service logs the choice and uses NumPy on CPU. A GPU is not required. `CORPUSFIT_DEVICE=cpu` keeps the CPU path even when a GPU is visible.

Chunk and embed cleaned Markdown with local Qwen and MariaDB:

```
python -m corpusfit.ingest path\to\document.md
```

CLI ingest starts a new corpus for each document. Chunking splits cleaned Markdown into offline token windows with 25% overlap (`--document-type narrative` [default] for 128 tokens / 32 overlap, `--document-type web_page` for 256 tokens / 64 overlap, `--document-type analytical` for 512 tokens / 128 overlap). `chunks.metadata` stores each chunk's `index`, `offset` (`start_char`), `end_char`, and `token_count` relative to the cleaned Markdown. The training page appends later documents to the same `corpus_id`.

Train a collection autoencoder on `chunks.vector_1500`, project the rows onto the 256-d manifold, and write `chunks.vector_256`:

```
python -m corpusfit.fit
python -m corpusfit.fit --corpus-id 1
```

The network is 1500 → 1024 → 512 → 256 and is trained with reconstruction loss. The encoder is saved under `services/python/var/encoders`; the decoder is discarded after training. A training checkpoint is kept beside the encoder so a later incremental run can continue from the same weights. Each corpus is fitted on its own embeddings only. After an incremental train, if the encoder changed, every chunk in that corpus is re-projected to 256-d.

Retrieve passages for a question against one fitted corpus:

```
python -m corpusfit.retrieve --corpus-id 1 --question "What is a piston?"
```

The question is chunked with the same rules as documents, embedded with local Qwen, and projected with that corpus encoder. Corpus chunks whose 256-d cosine similarity is greater than 0.45 are re-ranked on their 1500-d vectors. The top 5 to 8 hits are kept, and the cutoff is the steepest consecutive similarity drop in that window. The retrieve CLI prints those passages. The web ask path then rewrites the answer from the question and those passages when local Qwen chat is available.

Score retrieval with synthetic known-item questions built from stored chunks:

```
python -m corpusfit.known_item --corpus-id 1
```

Each eligible chunk becomes a question whose relevant set is that chunk id. Neighboring chunks are not treated as relevant. `k` is the same dropoff `keep_count` retrieval already uses. Recall@k and Hit Rate@k are logged per `corpus_id`. `--generate-only` prints the questions without retrieval.
