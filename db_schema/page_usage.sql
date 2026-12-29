-- Per-user page usage, kept independently of corpus rows.
-- Safe to run on an existing corpus_fit database:
--   sudo mariadb corpus_fit < db_schema/page_usage.sql
CREATE TABLE IF NOT EXISTS page_usage (
  usage_key CHAR(64) CHARACTER SET ascii NOT NULL,
  pages_used INT UNSIGNED NOT NULL DEFAULT 0,
  last_activity DATETIME NOT NULL,
  PRIMARY KEY (usage_key),
  KEY page_usage_last_activity (last_activity)
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_unicode_ci;
