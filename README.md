# CorpusFit

Per-collection embedding compression for document question-answering.

CorpusFit lets a user upload a document collection, train a collection-specific autoencoder, and ask questions against those pages. Each collection is embedded, then fitted with its own bottleneck autoencoder that projects the original high-dimensional embeddings onto a lower-dimensional non-linear manifold. Retrieval uses the reduced vectors for speed and re-ranks with the original embeddings for precision.

The intended default collection is the 1911 Encyclopædia Britannica. That encoder and index are not shipped in this repository. User collections are trained independently and never mixed with Britannica or with another session.

## Features

- Training page at `/`: upload documents, train a collection, ask questions, and read retrieved passages
- User collections from PDF, Word (`.docx`), Markdown, and plain text
- Incremental addition to a trained user collection fine-tunes that collection only
- Two-stage retrieval: 256-dimensional manifold search followed by 1500-dimensional re-ranking
- On-screen developer log with selectable verbosity (`error`, `warn`, `info`, `debug`) and color-coded levels
- Session identity via a long-lived httpOnly cookie
- 20 questions per day per session
- 50 pages of uploaded documents per collection, including documents already trained

A language-model rewrite is not configured. The answer panel shows the re-ranked passages. URL ingestion, Britannica search, highlighted answer spans, and optional display name or PIN are not implemented on this branch.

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
                    top passages shown as the answer
```

The autoencoder is a small feed-forward network (1500 → 1024 → 512 → 256) trained with reconstruction loss on the collection’s own embeddings. The non-linear bottleneck preserves nearest-neighbor structure more faithfully than a linear projection of the same rank for many document sets. The encoder is retained; the decoder is discarded after training. Every user collection receives its own encoder trained only on its embeddings.

Reduced vectors and original embeddings are both stored. At query time the 256-d index supplies candidates; the original 1500-d vectors re-rank them.

## Training page

The home page is the training and question interface. It shows live status for the Python service, local Qwen, MariaDB, and the daily question count.

Upload PDF, Word, Markdown, or text files with the file button or drag-and-drop area, remove files that are not yet trained, then train. Progress messages stream while the run converts, embeds, trains, and projects. After a successful train, ask questions against that collection.

PDF page counts are read from the file. Word, Markdown, and plain text do not carry a reliable printed page count, so those files are estimated at 3,000 characters per page. The page and the train endpoints both enforce a 50-page collection limit. That limit covers the whole collection, including documents that were already trained.

Each browser session may ask 20 questions per UTC day. The count is stored on the server under `var/question-quota.json`, keyed by the session cookie, and mirrored in `localStorage` so a reload keeps the same remaining count. A question is counted only after retrieval succeeds.

## Incremental training

After a collection has been trained, new documents can be added and trained again without rebuilding the collection from scratch. Changing the file list does not silently clear a finished collection. Trained documents stay in the collection; only files that have not been trained yet can be removed.

New documents are converted, chunked, and embedded, then stored under the existing `corpus_id`. Documents and chunks that were already in the collection stay.

Incremental training continues from the saved autoencoder weights for that corpus. It fine-tunes on the new chunk vectors plus a replay sample of the existing vectors, then saves the updated encoder. If the encoder changes, every chunk in that corpus is re-projected to 256 dimensions so retrieval stays consistent. Query-time ranking, the 0.75 manifold filter, and the dropoff cutoff are unchanged.

## Developer log

The interface includes a developer log that records uploads, removals, page-limit checks, training progress, incremental training, retrieval steps, question counts, timings, and errors. Verbosity is selectable (`error`, `warn`, `info`, `debug`). Choosing a level shows that level and every stricter one. Entries are color-coded by level. The log can be cleared.

## Stack

- Next.js (React) frontend and API routes
- Python service for page counts, ingest, training, projection, and retrieval. Linux `pip install torch` installs a CUDA-capable wheel. Windows `pip install torch` installs a CPU-only wheel, so a Windows NVIDIA GPU needs the CUDA Torch index. A usable CUDA GPU is used for autoencoder training, projection, and retrieval matrix work; otherwise those steps stay on CPU
- MariaDB for corpus, document, and chunk rows, including 1500-d and 256-d vectors
- Local Qwen embeddings at `http://127.0.0.1:11434` when that service is reachable; otherwise the web train and ask paths use deterministic stub vectors and say so

## Identity and limits

No accounts. A long random token is stored in an httpOnly cookie on first use and identifies the browser session. Collections belong to that session. Search engines are discouraged; the instance is linked only from the author’s résumé, LinkedIn, and GitHub profile.

## Status

Résumé project. User-collection training, incremental training, retrieval, the training page, and the synthetic known-item evaluator are implemented on this branch. The Britannica encoder and index, third-party language-model answers, and URL collection builds are not included.

## Setup

Britannica encoder weights, the Britannica index, and model credentials are not included.

Copy `.env.example` to `.env.local` and fill in local values. Do not commit secrets. Credentials and local service URLs belong in `.env.local`:

- `DATABASE_URL`: MariaDB connection for `corpus_fit`
- `PYTHON_SERVICE_URL`: Python service URL, default `http://127.0.0.1:8000`
- `EMBEDDING_API_URL` and `EMBEDDING_API_KEY`: unused until a third-party embedding client is added
- `LLM_API_URL` and `LLM_API_KEY`: unused until a language-model rewrite is added

The Python ingest path also reads `DATABASE_URL` from the environment or from `.env.local`. Local Qwen is expected at `http://127.0.0.1:11434` and does not use those API key fields.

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

The unit tests cover the 50-page estimate, the combined collection page cap, the 20-question daily cap, and log verbosity filtering. They do not need MariaDB.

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
python -m corpusfit
```

On Unix, activate with `source .venv/bin/activate`.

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

The service listens on http://127.0.0.1:8000 and exposes `/health`, `/embed`, `/train`, `/project`, `/pages`, `/collections/build`, `/collections/increment`, and `/retrieve`. `/health` reports the selected compute device. Until a third-party embedding model is configured, `/embed` returns deterministic stub vectors for local pipeline checks. The web train and ask paths call local Qwen when it is reachable. Local Qwen stays on Ollama at `http://127.0.0.1:11434`; CorpusFit does not reimplement those embeddings. If that process already uses the GPU, autoencoder training, projection, and in-process matrix work still use CUDA when Torch can allocate on it.

Device selection probes Torch CUDA first, then CuPy if that library is already installed. If no GPU is present, or Torch cannot use a CUDA runtime, the service logs the choice and uses NumPy on CPU. A GPU is not required. `CORPUSFIT_DEVICE=cpu` keeps the CPU path even when a GPU is visible.

Chunk and embed cleaned Markdown with local Qwen and MariaDB:

```
python -m corpusfit.ingest path\to\document.md
```

CLI ingest starts a new corpus for each document. `chunks.metadata` stores the chunk start offset in the cleaned Markdown. The training page appends later documents to the same `corpus_id`.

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

The question is chunked with the same rules as documents, embedded with local Qwen, and projected with that corpus encoder. Corpus chunks whose 256-d cosine similarity is greater than 0.75 are re-ranked on their 1500-d vectors. The top 5 to 8 hits are kept, and the cutoff is the steepest consecutive similarity drop in that window.

Score retrieval with synthetic known-item questions built from stored chunks:

```
python -m corpusfit.known_item --corpus-id 1
```

Each eligible chunk becomes a question whose relevant set is that chunk id. Neighboring chunks are not treated as relevant. `k` is the same dropoff `keep_count` retrieval already uses. Recall@k and Hit Rate@k are logged per `corpus_id`. `--generate-only` prints the questions without retrieval.
