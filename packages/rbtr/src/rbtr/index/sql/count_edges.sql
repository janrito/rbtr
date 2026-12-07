SELECT count(*) AS n
FROM edges
WHERE repo_id = $repo_id AND snapshot_sha = $snapshot_sha;
