-- rag_kb 建表脚本。幂等：重复执行不丢数据。
-- 由 src/db.init_schema() 逐段执行，段落之间用分号分隔。

CREATE TABLE IF NOT EXISTS session (
  id            BIGINT UNSIGNED AUTO_INCREMENT PRIMARY KEY,
  public_id     CHAR(36)     NOT NULL UNIQUE COMMENT 'UUID，前端 localStorage 持有',
  title         VARCHAR(120) NOT NULL DEFAULT '' COMMENT '首问截断 40 字',
  message_count INT          NOT NULL DEFAULT 0,
  created_at    DATETIME(3)  NOT NULL DEFAULT CURRENT_TIMESTAMP(3),
  updated_at    DATETIME(3)  NOT NULL DEFAULT CURRENT_TIMESTAMP(3) ON UPDATE CURRENT_TIMESTAMP(3),
  KEY idx_updated (updated_at)
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_0900_ai_ci;

CREATE TABLE IF NOT EXISTS message (
  id              BIGINT UNSIGNED AUTO_INCREMENT PRIMARY KEY,
  session_id      BIGINT UNSIGNED NOT NULL,
  role            ENUM('user','assistant') NOT NULL,
  content         MEDIUMTEXT  NOT NULL,
  retrieval_query VARCHAR(2048) NULL COMMENT '指代拼接后的实际检索式',
  cited_chunk_ids JSON        NULL,
  latency_ms      INT         NULL,
  refused         TINYINT(1)  NULL,
  citation_valid  TINYINT(1)  NULL,
  created_at      DATETIME(3) NOT NULL DEFAULT CURRENT_TIMESTAMP(3),
  KEY idx_session (session_id, id),
  CONSTRAINT fk_msg_session FOREIGN KEY (session_id)
    REFERENCES session(id) ON DELETE CASCADE
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_0900_ai_ci;

CREATE TABLE IF NOT EXISTS document (
  doc_id       VARCHAR(255) NOT NULL PRIMARY KEY COMMENT '沿用 corpus.jsonl 的 doc_id',
  site         VARCHAR(64)  NOT NULL,
  url          VARCHAR(768) NOT NULL,
  page_title   VARCHAR(255) NOT NULL DEFAULT '',
  version      VARCHAR(32)  NOT NULL DEFAULT '',
  format       VARCHAR(16)  NOT NULL DEFAULT 'html',
  source_file  VARCHAR(128) NOT NULL DEFAULT '' COMMENT '溯源：原始文件名',
  source_path  VARCHAR(255) NOT NULL DEFAULT '' COMMENT '溯源：raw 下的相对路径',
  section      VARCHAR(128) NOT NULL DEFAULT '' COMMENT '溯源：栏目标识',
  site_known   TINYINT(1)   NOT NULL DEFAULT 1,
  content_hash CHAR(64)     NOT NULL COMMENT '正文 sha256，没变就跳过重切+重嵌',
  chunk_count  INT          NOT NULL DEFAULT 0,
  status       TINYINT      NOT NULL DEFAULT 1,
  crawled_at   DATETIME(3)  NOT NULL DEFAULT CURRENT_TIMESTAMP(3),
  KEY idx_site (site)
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_0900_ai_ci;

CREATE TABLE IF NOT EXISTS chunk (
  chunk_id   VARCHAR(300) NOT NULL PRIMARY KEY,
  doc_id     VARCHAR(255) NOT NULL,
  ord        INT          NOT NULL COMMENT '文档内序号，chunk_id 尾号就是它',
  title_path VARCHAR(512) NOT NULL DEFAULT '',
  text       MEDIUMTEXT   NOT NULL,
  text_hash  CHAR(64)     NOT NULL COMMENT '块级 sha256，单块变了只重嵌这一块',
  char_len   INT          NOT NULL,
  has_code   TINYINT(1)   NOT NULL DEFAULT 0,
  vector_row INT          NULL COMMENT 'embeddings.npy 的行号，对齐锚点',
  KEY idx_doc (doc_id, ord),
  CONSTRAINT fk_chunk_doc FOREIGN KEY (doc_id)
    REFERENCES document(doc_id) ON DELETE CASCADE
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_0900_ai_ci;

CREATE TABLE IF NOT EXISTS query_log (
  id              BIGINT UNSIGNED AUTO_INCREMENT PRIMARY KEY,
  session_id      BIGINT UNSIGNED NULL,
  query           VARCHAR(2048) NOT NULL,
  retrieval_query VARCHAR(2048) NOT NULL,
  n_requested     TINYINT NOT NULL DEFAULT 5,
  hit_chunk_ids   JSON    NOT NULL,
  top1_score      FLOAT   NULL,
  retrieve_ms     INT     NULL,
  generate_ms     INT     NULL,
  total_ms        INT     NULL,
  refused         TINYINT(1) NULL,
  citation_valid  TINYINT(1) NULL,
  created_at      DATETIME(3) NOT NULL DEFAULT CURRENT_TIMESTAMP(3),
  KEY idx_time (created_at),
  KEY idx_sess (session_id)
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_0900_ai_ci;
