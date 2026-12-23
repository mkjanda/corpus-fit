-- MariaDB 12.3.4 schema for corpus_fit.
-- Creates empty corpus and chunks tables. Does not insert rows.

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

CREATE TABLE chunks (
  id BIGINT UNSIGNED NOT NULL AUTO_INCREMENT,
  corpus_id BIGINT UNSIGNED NOT NULL,
  body MEDIUMTEXT,
  vector_1500 VECTOR(1500),
  vector_256 VECTOR(256),
  metadata MEDIUMTEXT,
  PRIMARY KEY (id),
  CONSTRAINT chunks_corpus
    FOREIGN KEY (corpus_id)
    REFERENCES corpus (id)
    ON DELETE CASCADE
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_unicode_ci;