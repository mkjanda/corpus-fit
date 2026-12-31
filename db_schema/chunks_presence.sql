-- Covering presence flags for retrieval counts.
-- Safe to run on an existing corpus_fit database:
--   sudo mariadb corpus_fit < db_schema/chunks_presence.sql
--
-- chunks_document stores document_id and the chunk id only. NULL checks on
-- vector_256 and vector_32 therefore read each clustered row. These virtual
-- columns and chunks_document_present let the per-question count stay on a
-- secondary index while still excluding rows whose vectors are NULL.
--
-- Adding the virtual columns is metadata-only. Building the index reads the
-- chunks table once.

ALTER TABLE chunks
  ADD COLUMN IF NOT EXISTS vector_256_present TINYINT(1)
    AS (vector_256 IS NOT NULL) VIRTUAL,
  ADD COLUMN IF NOT EXISTS vector_32_present TINYINT(1)
    AS (vector_32 IS NOT NULL) VIRTUAL;

CREATE INDEX IF NOT EXISTS chunks_document_present
  ON chunks (document_id, vector_256_present, vector_32_present);
