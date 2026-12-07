-- sqlfluff:templater:placeholder:by:'p'
-- sqlfluff:templater:placeholder:language:'python'
-- Each id in `_opinion_ids` that the opinion `$by`, of `$language`, may not
-- supersede, and why: an opinion replaces only another live one of its
-- own language.
SELECT
  found.id,
  found.problem
FROM (
  SELECT
    named.value AS id,
    CASE
      WHEN named.value = $by THEN 'cannot supersede itself'
      WHEN p.id IS NULL THEN 'does not exist'
      WHEN p.state <> 'live' THEN 'is ' || p.state || ', not live'
      WHEN
        p.language <> $language
        THEN 'is ' || p.language || ', not ' || $language
    END AS problem
  FROM _opinion_ids AS named
  LEFT JOIN opinions AS p
    ON named.value = p.id
) AS found
WHERE found.problem IS NOT NULL
ORDER BY found.id
