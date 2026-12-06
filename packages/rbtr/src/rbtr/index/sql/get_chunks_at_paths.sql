-- The chunks `_chunk_paths` names, each at its path, in the snapshots
-- `_snapshot_refs` names.
SELECT
  cp.id,
  cp.repo_id,
  c.blob_sha,
  cp.file_path,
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
  CASE
    WHEN c.embedding IS NULL THEN 'none'
    WHEN c.embedding_truncated THEN 'truncated'
    ELSE 'full'
  END AS embedding_state
FROM _chunk_paths AS cp
INNER JOIN file_snapshots AS fs
  ON cp.repo_id = fs.repo_id AND cp.file_path = fs.file_path
INNER JOIN _snapshot_refs AS rr
  ON fs.repo_id = rr.repo_id AND fs.snapshot_sha = rr.snapshot_sha
INNER JOIN chunks AS c
  ON
    cp.id = c.id
    AND fs.blob_sha = c.blob_sha
    AND fs.detected_language = c.file_language
