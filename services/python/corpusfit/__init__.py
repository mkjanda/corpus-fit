"""CorpusFit Python service: embed, train, and project collection vectors."""

EMBEDDING_DIM = 1500
MANIFOLD_DIM = 256
HIDDEN_DIMS = (1024, 512)
COARSE_DIM = 32
STEPDOWN_32_HIDDEN_DIMS = (128, 64)

BRITANNICA_CORPUS_ID = 1
BRITANNICA_CORPUS_LABEL = "The Encyclopedia Britannica (1911)"
PROTECTED_CORPUS_IDS = frozenset({BRITANNICA_CORPUS_ID})
CORPUS_SOURCE_USER = "user"
CORPUS_SOURCE_BRITANNICA = "britannica"
VALID_CORPUS_SOURCES = frozenset({CORPUS_SOURCE_USER, CORPUS_SOURCE_BRITANNICA})

# PCA-256 retrieval: corpora above this size take PCA_CANDIDATE_LIMIT
# candidates before full-vector reranking; smaller ones search full vectors.
LARGE_CORPUS_CHUNK_THRESHOLD = 10_000
PCA_CANDIDATE_LIMIT = 200
