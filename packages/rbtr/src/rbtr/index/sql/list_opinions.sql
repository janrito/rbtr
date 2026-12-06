-- sqlfluff:templater:placeholder:language:'python'
-- The opinions in one of `_states`, of `$language` when it is not
-- null, oldest first.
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
WHERE
  state IN (SELECT s.value FROM _states AS s)
  AND ($language::TEXT IS NULL OR language = $language::TEXT)
ORDER BY created_at, id
