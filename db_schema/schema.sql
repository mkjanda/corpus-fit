-- MariaDB 12.3.4 schema for corpus_fit.
-- Creates empty corpus, documents, and chunks tables. Does not insert rows.

DROP DATABASE IF EXISTS corpus_fit;

CREATE DATABASE corpus_fit
  CHARACTER SET utf8mb4
  COLLATE utf8mb4_unicode_ci;

USE corpus_fit;

CREATE TABLE corpus (
  id BIGINT UNSIGNED NOT NULL AUTO_INCREMENT,
  session_id VARCHAR(255),
  last_access DATETIME,
  PRIMARY KEY (id)
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_unicode_ci;

CREATE TABLE documents (
  id BIGINT UNSIGNED NOT NULL AUTO_INCREMENT,
  filename VARCHAR(512) NOT NULL,
  corpus_id BIGINT UNSIGNED NOT NULL,
  markdown MEDIUMTEXT NOT NULL,
  page_count INT UNSIGNED NOT NULL DEFAULT 0,
  PRIMARY KEY (id),
  CONSTRAINT documents_corpus
    FOREIGN KEY (corpus_id)
    REFERENCES corpus (id)
    ON DELETE CASCADE
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_unicode_ci;

CREATE TABLE chunks (
  id BIGINT UNSIGNED NOT NULL AUTO_INCREMENT,
  document_id BIGINT UNSIGNED NOT NULL,
  body MEDIUMTEXT,
  vector_1500 VECTOR(1500),
  vector_full MEDIUMBLOB,
  vector_256 VECTOR(256),
  vector_32 VECTOR(32),
  metadata JSON,
  PRIMARY KEY (id),
  CONSTRAINT chunks_document
    FOREIGN KEY (document_id)
    REFERENCES documents (id)
    ON DELETE CASCADE
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_unicode_ci;
