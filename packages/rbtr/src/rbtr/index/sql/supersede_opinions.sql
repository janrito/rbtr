-- sqlfluff:templater:placeholder:by:'p'
-- Mark each opinion in `_opinion_ids` as replaced by the opinion `$by`.
UPDATE opinions
SET
  state = 'superseded',
  superseded_by = $by
WHERE id IN (SELECT named.value FROM _opinion_ids AS named)
