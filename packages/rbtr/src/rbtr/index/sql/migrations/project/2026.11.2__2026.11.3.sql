-- An edge's key becomes one 128-bit fingerprint of its seven columns, in
-- place of the seven columns themselves: DuckDB removes a deleted row from
-- the key's index when the transaction commits, and a seven-column text
-- key made dropping a snapshot's edges slow.  Every edge is kept.  DuckDB
-- changes no table's key, so `edges` is made again.
CREATE TABLE edges_by_fingerprint (
  edge_id UHUGEINT NOT NULL,
  repo_id INTEGER NOT NULL,
  source_id TEXT NOT NULL,
  target_id TEXT NOT NULL,
  kind TEXT NOT NULL,
  snapshot_sha TEXT NOT NULL,
  source_path TEXT NOT NULL,
  target_path TEXT NOT NULL,
  PRIMARY KEY (edge_id)
);

-- The expression of `insert_edges.sql`.
INSERT INTO edges_by_fingerprint
SELECT
  (
    '0x'
    || left(
      sha256(
        concat_ws(
          chr(31),
          repo_id,
          source_id,
          target_id,
          kind,
          snapshot_sha,
          source_path,
          target_path
        )
      ),
      32
    )
  )::UHUGEINT AS edge_id,
  repo_id,
  source_id,
  target_id,
  kind,
  snapshot_sha,
  source_path,
  target_path
FROM edges;

DROP TABLE edges;

ALTER TABLE edges_by_fingerprint RENAME TO edges;
