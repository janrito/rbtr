-- sqlfluff:templater:placeholder:steps:8
-- sqlfluff:templater:placeholder:request:'load config'
-- Every chunk a request names, at each path, with how well: 1 exact,
-- 2 case-insensitive, 3 prefix, 4 substring (`ILIKE`, so `_` and `%` in a
-- needle are wildcards), 5 every word of $request, when it has two or more,
-- in the name.  The request
-- is read as each row of `_readings`: a needle, and where a chunk named by it
-- may sit: anywhere (no scope), in a scope ending with `scope` (no file), or
-- in a file with exactly `scope`.  A class a place admits also admits its
-- bases' members, followed through `inherits` edges at most $steps times.
-- The best tier counts.
WITH RECURSIVE words AS (
  SELECT DISTINCT w.word
  FROM
    unnest(regexp_split_to_array(trim(lower($request)), '\s+')) AS w (word)
  WHERE len(regexp_split_to_array(trim(lower($request)), '\s+')) > 1
),

located AS (
  SELECT
    c.id,
    fs.repo_id,
    fs.snapshot_sha,
    fs.file_path,
    c.kind,
    c.name,
    c.scope
  FROM chunks AS c
  INNER JOIN file_snapshots AS fs
    ON
      c.blob_sha = fs.blob_sha
      AND c.file_language = fs.detected_language
  INNER JOIN _snapshot_refs AS rr
    ON fs.repo_id = rr.repo_id AND fs.snapshot_sha = rr.snapshot_sha
),

placed_classes AS (
  SELECT DISTINCT
    l.repo_id,
    l.snapshot_sha,
    l.file_path,
    l.id
  FROM located AS l
  INNER JOIN _readings AS p
    ON
      p.scope IS NOT NULL
      AND (
        (
          p.file_path IS NULL
          AND (
            l.scope || '::' || l.name = p.scope
            OR (l.name = p.scope AND l.scope = '')
            OR ends_with(l.scope || '::' || l.name, '::' || p.scope)
          )
        )
        OR (
          l.repo_id = p.repo_id
          AND l.file_path = p.file_path
          AND (
            l.scope || '::' || l.name = p.scope
            OR (l.name = p.scope AND l.scope = '')
          )
        )
      )
  WHERE l.kind = 'class'
),

bases AS (
  SELECT
    repo_id,
    snapshot_sha,
    file_path,
    id,
    0 AS distance
  FROM placed_classes
  UNION
  SELECT
    b.repo_id,
    b.snapshot_sha,
    e.target_path AS file_path,
    e.target_id AS id,
    b.distance + 1 AS distance
  FROM bases AS b
  INNER JOIN edges AS e
    ON
      b.repo_id = e.repo_id
      AND b.snapshot_sha = e.snapshot_sha
      AND b.id = e.source_id
      AND b.file_path = e.source_path
      AND e.kind = 'inherits'
  WHERE b.distance < $steps
),

placed_readings AS (
  SELECT
    p.needle,
    p.repo_id,
    p.file_path,
    p.scope
  FROM _readings AS p
  UNION
  SELECT DISTINCT
    q.needle,
    b.repo_id,
    b.file_path,
    CASE
      WHEN c.scope = '' THEN c.name
      ELSE c.scope || '::' || c.name
    END AS scope
  FROM bases AS b
  INNER JOIN chunks AS c ON b.id = c.id
  INNER JOIN _readings AS q ON q.scope IS NOT NULL
  WHERE b.distance > 0
),

by_reading AS (
  SELECT
    l.id,
    l.repo_id,
    l.file_path,
    CASE
      WHEN l.name = r.needle THEN 1
      WHEN l.name ILIKE r.needle THEN 2
      WHEN l.name ILIKE r.needle || '%' THEN 3
      ELSE 4
    END AS tier
  FROM located AS l
  INNER JOIN placed_readings AS r
    ON
      l.name ILIKE '%' || r.needle || '%'
      AND (
        r.scope IS NULL
        OR (
          r.file_path IS NULL
          AND (l.scope = r.scope OR ends_with(l.scope, '::' || r.scope))
        )
        OR (
          l.repo_id = r.repo_id
          AND l.file_path = r.file_path
          AND l.scope = r.scope
        )
      )
),

by_words AS (
  SELECT
    l.id,
    l.repo_id,
    l.file_path,
    5 AS tier
  FROM located AS l
  INNER JOIN words AS w ON contains(lower(l.name), w.word)
  GROUP BY l.id, l.repo_id, l.file_path
  HAVING count(DISTINCT w.word) = (SELECT count(*) FROM words)
)

SELECT
  t.id,
  t.repo_id,
  t.file_path,
  min(t.tier) AS name_tier
FROM (
  SELECT
    br.id,
    br.repo_id,
    br.file_path,
    br.tier
  FROM by_reading AS br
  UNION ALL
  SELECT
    bw.id,
    bw.repo_id,
    bw.file_path,
    bw.tier
  FROM by_words AS bw
) AS t
GROUP BY t.id, t.repo_id, t.file_path
