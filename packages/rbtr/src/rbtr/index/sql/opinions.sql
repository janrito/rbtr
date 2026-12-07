-- The opinion file: opinions about code, each recorded by its author.
-- It lives in `opinions.duckdb` beside the registry.  Its rows are
-- authored, not derived from git, so it is migrated in place and never
-- replaced.  See ARCHITECTURE.md "The opinion file".
CREATE TABLE IF NOT EXISTS meta (
  key TEXT PRIMARY KEY,
  value TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS opinions (
  -- sha256 (first 16 hex) of language, statement and example
  -- (`opinion_id`): recording the same opinion twice is one row.
  id TEXT NOT NULL,
  language TEXT NOT NULL,
  -- The opinion in its author's words.
  statement TEXT NOT NULL,
  -- A diff whose `-` lines show code objected to and whose `+` lines
  -- show the code preferred.
  example TEXT NOT NULL,
  -- What it responded to: feedback on the agent's work, a review, or
  -- nothing (stated directly).
  origin TEXT NOT NULL,
  -- The repo it was recorded in; null outside one.
  repo_path TEXT,
  state TEXT NOT NULL DEFAULT 'live',
  superseded_by TEXT,
  -- When it was recorded, in UTC without a zone, as every rbtr timestamp is.
  created_at TIMESTAMP NOT NULL DEFAULT (now() AT TIME ZONE 'UTC'),
  PRIMARY KEY (id),
  CONSTRAINT known_state CHECK (state IN ('live', 'superseded', 'retracted')),
  CONSTRAINT known_origin CHECK (origin IN ('feedback', 'review', 'stated')),
  -- A superseded opinion names the one that replaced it; no other does.
  CONSTRAINT superseded_names_its_successor CHECK (
    (state = 'superseded') = (superseded_by IS NOT NULL)
  )
);
