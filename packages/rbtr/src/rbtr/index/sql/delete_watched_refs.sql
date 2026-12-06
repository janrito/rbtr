DELETE FROM watched_refs
WHERE
  repo_id = $repo_id
  AND ref IN (SELECT r.value FROM _ref_names AS r)
