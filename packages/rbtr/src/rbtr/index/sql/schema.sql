-- One project's data file.  `meta` holds the schema version this file was
-- migrated to (each file records its own; the registry's records the
-- registry's), and the embedding model and format version its vectors
-- were made with.
CREATE TABLE IF NOT EXISTS meta (
  key TEXT PRIMARY KEY,
  value TEXT NOT NULL
);

-- `repo_id` has no DEFAULT.  Every write sets it explicitly, and a default
-- would let a write that forgot to file its rows under an unrelated repo
-- instead of failing.
CREATE TABLE IF NOT EXISTS file_snapshots (
  repo_id INTEGER NOT NULL,
  snapshot_sha TEXT NOT NULL,
  file_path TEXT NOT NULL,
  blob_sha TEXT NOT NULL,
  detected_language TEXT NOT NULL DEFAULT '',
  PRIMARY KEY (repo_id, snapshot_sha, file_path)
);

CREATE TABLE IF NOT EXISTS chunks (
  -- Content-addressed store: `id` is a sha256 (first 16 hex) of
  -- (blob_sha, file_language, start_byte, end_byte): one span of a blob
  -- read as one language is one row, whatever its kind and name, and is
  -- location-independent.  Identical content at several paths, or in
  -- several checkouts of the project, is one row here; where it lives is
  -- entirely `file_snapshots`, joined on blob_sha + file_language =
  -- detected_language.  See ARCHITECTURE.md "Content-addressed chunks".
  id TEXT NOT NULL,
  blob_sha TEXT NOT NULL,
  kind TEXT NOT NULL,
  name TEXT NOT NULL,
  scope TEXT NOT NULL DEFAULT '',
  -- The chunk's own language; `file_language` is the language the
  -- file was extracted as.  A python fence in a markdown document
  -- has language='python', file_language='markdown'.
  language TEXT NOT NULL DEFAULT '',
  file_language TEXT NOT NULL DEFAULT '',
  extraction_serial INTEGER NOT NULL DEFAULT 1,
  content TEXT NOT NULL,
  content_tokens TEXT NOT NULL DEFAULT '',
  name_tokens TEXT NOT NULL DEFAULT '',
  -- `content` is the blob's text from `start_byte` to `end_byte`.
  start_byte BIGINT NOT NULL,
  end_byte BIGINT NOT NULL,
  line_start INTEGER NOT NULL,
  line_end INTEGER NOT NULL,
  -- What the chunk's role carries beyond kind and name: a fragment's
  -- syntax node types; the calls and bases a definition, class,
  -- statement or fragment writes (`refs`, each with the edge it makes);
  -- the imports the chunk makes (`imports`, empty when it makes none: a
  -- key or a section can import too), each with its text, module, names,
  -- target language and bindings.
  metadata STRUCT(
    -- Diagnostic: rbtr-eval's index report reads it to find syntax no
    -- query captures; search and the edge graph do not.
    node_types TEXT[],
    refs STRUCT(kind TEXT, lookup TEXT, path TEXT[], type TEXT[])[],
    imports STRUCT(
      text TEXT,
      module TEXT,
      names TEXT,
      language_hint TEXT,
      bindings STRUCT(name TEXT, local TEXT)[]
    )[]
  ) NOT NULL,
  -- Variable-length embedding vector; dimension is determined by
  -- the model (see ARCHITECTURE.md "Embedding column").
  embedding FLOAT[] DEFAULT NULL,
  embedding_truncated BOOLEAN NOT NULL DEFAULT FALSE,
  PRIMARY KEY (id),
  -- A span ends on or after the byte and the line it starts on.
  CONSTRAINT chunk_span CHECK (
    end_byte >= start_byte
    AND line_end >= line_start
  ),
  -- Truncation describes an embedding that exists.
  CONSTRAINT truncation_needs_embedding CHECK (
    embedding IS NOT NULL
    OR NOT embedding_truncated
  )
);

CREATE TABLE IF NOT EXISTS edges (
  -- An edge relates content at a location to content at a location:
  -- chunks are content-addressed, so a duplicated file's import chunk
  -- is one row in `chunks` but imports a different sibling from each
  -- of its paths.  The paths are therefore part of what an edge is.
  -- `edge_id` is the first 128 bits of the sha256 of the seven columns
  -- below, computed by `insert_edges.sql`: one narrow key, which a
  -- deleted snapshot's rows leave quickly (ARCHITECTURE.md, "Edges are
  -- keyed by a fingerprint").
  edge_id UHUGEINT NOT NULL,
  repo_id INTEGER NOT NULL,
  source_id TEXT NOT NULL,
  target_id TEXT NOT NULL,
  kind TEXT NOT NULL,
  snapshot_sha TEXT NOT NULL,
  source_path TEXT NOT NULL,
  target_path TEXT NOT NULL,
  PRIMARY KEY (edge_id)
);

CREATE TABLE IF NOT EXISTS indexed_snapshots (
  repo_id INTEGER NOT NULL,
  snapshot_sha TEXT NOT NULL,
  indexed_at TIMESTAMP NOT NULL DEFAULT current_timestamp,
  PRIMARY KEY (repo_id, snapshot_sha)
);

CREATE TABLE IF NOT EXISTS watched_refs (
  repo_id INTEGER NOT NULL,
  ref TEXT NOT NULL,
  PRIMARY KEY (repo_id, ref)
);

CREATE INDEX IF NOT EXISTS idx_chunks_blob
ON chunks (blob_sha, file_language);

CREATE INDEX IF NOT EXISTS idx_snapshots_repo_commit
ON file_snapshots (repo_id, snapshot_sha);
