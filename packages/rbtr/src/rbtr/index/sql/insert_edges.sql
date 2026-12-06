INSERT INTO edges
SELECT
  -- The first 128 bits of the sha256 of the edge's seven columns, joined
  -- by the unit separator; `2026.11.2__2026.11.3.sql` computes the same.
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
FROM _stg
ON CONFLICT DO NOTHING
