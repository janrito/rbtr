-- An edge's key column is `id`, as every other table names its own key.
-- The rename keeps the primary key and every row.
ALTER TABLE edges RENAME COLUMN edge_id TO id;
