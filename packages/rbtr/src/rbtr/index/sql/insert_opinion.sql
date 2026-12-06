-- sqlfluff:templater:placeholder:language:'python'
-- sqlfluff:templater:placeholder:statement:'o'
-- sqlfluff:templater:placeholder:example:'-x'
-- Record an opinion and return its id: the first 16 hex digits of the
-- sha256 of its language, statement and example, joined by the unit separator.
-- One already recorded keeps its row, origin, repo and state; the conflict's
-- update sets a column to the value it holds (the id hashes the language),
-- so that `RETURNING` gives the stored id, which `DO NOTHING` would not.
INSERT INTO opinions (id, language, statement, example, origin, repo_path)
VALUES (
  left(sha256(concat_ws(chr(31), $language, $statement, $example)), 16),
  $language,
  $statement,
  $example,
  $origin,
  $repo_path
)
ON CONFLICT (id) DO UPDATE SET language = excluded.language
RETURNING id
