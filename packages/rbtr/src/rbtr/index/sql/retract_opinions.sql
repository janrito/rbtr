-- Withdraw each opinion in `_opinion_ids`; a retracted one names no
-- successor.
UPDATE opinions
SET
  state = 'retracted',
  superseded_by = NULL
WHERE id IN (SELECT named.value FROM _opinion_ids AS named)
