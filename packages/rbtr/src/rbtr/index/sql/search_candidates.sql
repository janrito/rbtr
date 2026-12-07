-- sqlfluff:templater:placeholder:tokenised_query:'q'
-- sqlfluff:templater:placeholder:lexical_n:50
-- sqlfluff:templater:placeholder:semantic_n:50
-- A search's candidates in one project file, each scored on every channel.
-- Every chunk is scored once: its BM25 for the query and its best cosine
-- over `_qvecs`.  The candidates are the rows (a chunk at a path) the
-- snapshots in `_snapshot_refs` hold that rank in the best `$lexical_n` by
-- BM25 or the best `$semantic_n` by cosine, or whose chunk `_named` names.
-- Each row carries both scores (null when the chunk has none of the query's
-- terms, or no embedding), which channels chose it, and its chunk's inbound
-- edges weighted by kind (`_edge_weights`).  Ties at a channel's cut-off
-- are broken by chunk id, then path, so the same search picks the same rows.
WITH located AS (
  SELECT
    c.id,
    fs.repo_id,
    fs.file_path
  FROM chunks AS c
  INNER JOIN file_snapshots AS fs
    ON
      c.blob_sha = fs.blob_sha
      AND c.file_language = fs.detected_language
  INNER JOIN _snapshot_refs AS rr
    ON fs.repo_id = rr.repo_id AND fs.snapshot_sha = rr.snapshot_sha
),

keyword AS (
  SELECT
    chunks.id,
    fts_main_chunks.match_bm25(chunks.id, $tokenised_query) AS lexical
  FROM chunks
),

meaning AS (
  SELECT
    c.id,
    MAX(LIST_COSINE_SIMILARITY(c.embedding, q.vec)) AS semantic
  FROM chunks AS c
  CROSS JOIN _qvecs AS q
  WHERE c.embedding IS NOT NULL
  GROUP BY c.id
),

scored AS (
  SELECT
    l.id,
    l.repo_id,
    l.file_path,
    k.lexical,
    m.semantic
  FROM located AS l
  LEFT JOIN keyword AS k
    ON l.id = k.id
  LEFT JOIN meaning AS m
    ON l.id = m.id
),

by_keyword AS (
  SELECT
    id,
    repo_id,
    file_path
  FROM scored
  WHERE lexical IS NOT NULL
  ORDER BY lexical DESC, id ASC, file_path ASC
  LIMIT $lexical_n
),

by_meaning AS (
  SELECT
    id,
    repo_id,
    file_path
  FROM scored
  WHERE semantic IS NOT NULL
  ORDER BY semantic DESC, id ASC, file_path ASC
  LIMIT $semantic_n
),

chosen AS (
  SELECT
    s.id,
    s.repo_id,
    s.file_path,
    s.lexical,
    s.semantic,
    bk.id IS NOT NULL AS by_keyword,
    bm.id IS NOT NULL AS by_meaning,
    n.value IS NOT NULL AS named
  FROM scored AS s
  LEFT JOIN by_keyword AS bk
    ON s.id = bk.id AND s.repo_id = bk.repo_id AND s.file_path = bk.file_path
  LEFT JOIN by_meaning AS bm
    ON s.id = bm.id AND s.repo_id = bm.repo_id AND s.file_path = bm.file_path
  LEFT JOIN _named AS n
    ON s.id = n.value
  WHERE bk.id IS NOT NULL OR bm.id IS NOT NULL OR n.value IS NOT NULL
),

degrees AS (
  SELECT
    e.target_id AS id,
    SUM(w.weight) AS degree
  FROM edges AS e
  INNER JOIN _snapshot_refs AS rr
    ON e.repo_id = rr.repo_id AND e.snapshot_sha = rr.snapshot_sha
  INNER JOIN _edge_weights AS w
    ON CAST(e.kind AS VARCHAR) = w.kind
  WHERE e.target_id IN (SELECT chosen.id FROM chosen)
  GROUP BY e.target_id
)

SELECT
  c.id,
  ch.repo_id,
  c.blob_sha,
  ch.file_path,
  c.kind,
  c.name,
  c.scope,
  c.language,
  c.file_language,
  c.content,
  c.line_start,
  c.line_end,
  c.start_byte,
  c.end_byte,
  c.metadata,
  ch.lexical,
  ch.semantic,
  ch.by_keyword,
  ch.by_meaning,
  ch.named,
  CASE
    WHEN c.embedding IS NULL THEN 'none'
    WHEN c.embedding_truncated THEN 'truncated'
    ELSE 'full'
  END AS embedding_state,
  COALESCE(d.degree, 0) AS degree
FROM chosen AS ch
INNER JOIN chunks AS c
  ON ch.id = c.id
LEFT JOIN degrees AS d
  ON ch.id = d.id
