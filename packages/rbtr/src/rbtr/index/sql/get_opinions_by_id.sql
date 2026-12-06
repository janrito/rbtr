-- The opinions whose id is in `_opinion_ids`, whatever their state.
SELECT
  id,
  language,
  statement,
  example,
  origin,
  repo_path,
  state,
  superseded_by,
  created_at
FROM opinions
WHERE id IN (SELECT named.value FROM _opinion_ids AS named)
ORDER BY created_at, id
