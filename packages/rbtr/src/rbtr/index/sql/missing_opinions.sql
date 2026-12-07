-- Each id in `_opinion_ids` no opinion has.
SELECT named.value AS id
FROM _opinion_ids AS named
ANTI JOIN opinions AS p
  ON named.value = p.id
ORDER BY id
