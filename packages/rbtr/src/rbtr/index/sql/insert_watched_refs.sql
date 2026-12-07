INSERT INTO watched_refs (repo_id, ref)
SELECT
  $repo_id,
  r.value
FROM _ref_names AS r
ON CONFLICT (repo_id, ref) DO NOTHING
