setup: setup-py setup-js

setup-ci: setup-ci-py setup-ci-js

# The llama.cpp backend extras conflict, so each sync picks at most one.
setup-py:
    uv sync --all-packages --all-extras --no-extra cpu --no-extra vulkan --no-extra cuda --group debug

setup-ci-py:
    uv sync --frozen --all-packages --all-extras --no-extra vulkan --no-extra cuda

setup-js:
    npm install

setup-ci-js:
    npm ci

[default]
check: schema-check validate-graphql lint typecheck test test-ts

ci: schema-check validate-graphql lint typecheck test-cov test-ts

fmt: fmt-py fmt-ts fmt-sql fmt-md

lint: lint-py lint-imports lint-ts lint-sql lint-md lint-docs

fmt-py:
    uv run ruff check --fix
    uv run ruff format

lint-py:
    uv run ruff check
    uv run ruff format --check

lint-imports:
    uv run lint-imports

fmt-sql:
    uv run sqlfluff fix .

lint-sql:
    uv run sqlfluff lint .

# Every README/ARCHITECTURE must be linked from the root README, which
# is the only index of them there is.
lint-docs:
    @for f in $(find packages demo -name README.md -o -name ARCHITECTURE.md \
        | grep -v -e node_modules -e 'eval/data/repos'); do \
        grep -q "$f" README.md || { echo "not linked from README.md: $f"; exit 1; }; \
    done

fmt-md *FILES:
    uv run rumdl check --fix {{ if FILES == "" { "." } else { FILES } }}

lint-md *FILES:
    uv run rumdl check {{ if FILES == "" { "." } else { FILES } }}

fmt-ts:
    npm exec -- oxfmt --write
    npm exec -- oxlint --fix

lint-ts:
    npm exec -- oxfmt --check
    npm exec -- oxlint --deny-warnings

typecheck: typecheck-py typecheck-ts

typecheck-py:
    uv run mypy

typecheck-ts:
    npm exec -- tsc -p packages/pi-rbtr --noEmit

# Regenerate the pi-rbtr TypeScript protocol types and their JSON
# Schema from the Python models (via `rbtr schema-dump`).  The
# generated files are committed, so CI (and local `just check`) runs this before

# `git diff --exit-code` fails on any drift.
schema-check:
    cd packages/pi-rbtr && node scripts/gen-types.ts
    git diff --exit-code packages/pi-rbtr/extensions/rbtr/generated/protocol.ts packages/pi-rbtr/extensions/rbtr/generated/schemas.ts

# graphql stays at ^16: graphql 17 rejects GitHub's public schema because
# eight fields deprecate an interface field that is not deprecated. Validation
# checks the schema before reading queries, so graphql-inspector fails on all of them.
validate-graphql:
    curl -sf "https://docs.github.com/public/fpt/schema.docs.graphql" -o /tmp/github-schema.graphql
    npm exec -- graphql-inspector validate \
        "skills/review-github-pr/queries/*.graphql" \
        /tmp/github-schema.graphql

test: test-py test-ts

test-py:
    uv run pytest

test-ts:
    cd packages/pi-rbtr && uv run npm exec -- vitest run

test-cov:
    uv run pytest --cov --cov-report=term --cov-report=markdown-append:cov-append.md

# Regenerate the committed language-extraction snapshots after an
# intended extraction change. Review the diff before committing.
# Each language plugin owns its sample suite under
# packages/rbtr-lang-*/.../tests/test_samples.py.
snapshots:
    uv run pytest --snapshot-update packages/*/src/*/tests/test_samples.py

build: build-py build-ext

build-py:
    uv build --all-packages --out-dir dist

build-ext:
    mkdir -p dist
    npm pack ./packages/pi-rbtr --pack-destination dist
    npm pack ./skills/review-github-pr --pack-destination dist

# Editable-install all CLI tools so they're available globally.
install-tools:
    uv tool install -eU packages/rbtr

# Requires `uv sync --group debug`.
dead-code:
    uv run --group debug vulture

# Run the rbtr-eval pipeline (clone -> extract -> merge -> measure).

# Run a single stage with `cd packages/rbtr-eval && uv run dvc repro <stage>`.
eval *FLAGS:
    cd packages/rbtr-eval && uv run {{ FLAGS }} dvc repro

# Record all demo tapes (requires `brew install vhs`).
demo:
    for tape in demo/*.tape; do vhs "$tape"; done

# Record a single demo tape.
demo-one tape:
    vhs {{ tape }}

# Render every architecture diagram to PNG (requires the draw.io desktop app).
diagrams:
    for f in packages/rbtr/docs/diagrams/*.drawio; do drawio -x -f png -s 2 -o "${f%.drawio}.png" "$f"; done

# Get the current version from pyproject.toml

current_version := `uvx bump-my-version show current_version`
is_dev := if current_version =~ '.*dev.*' { 'true' } else { 'false' }

# Cut a release. Pre-release and stable share the bump/branch/push process;
# they differ only in trigger:
#   pre-release — push a pre-release-* branch; the push builds and publishes a
#                 dev pre-release. Not merged; a throwaway test build.
#   release     — open a release-* PR; merging it tags the merge commit on
#                 main and publishes the stable release.

[group('release')]
bump-pre-release *FLAGS:
    #!/usr/bin/env sh
    set -x -e
    if [ '{{ is_dev }}' = 'true' ]; then
      # 2026.2.1-dev0 -> 2026.2.1-dev1
      uvx bump-my-version bump pre_release {{ FLAGS }}
    else
      # 2026.2.0 -> 2026.2.1-dev0
      uvx bump-my-version bump num {{ FLAGS }}
    fi

[group('release')]
bump-release *FLAGS:
    #!/usr/bin/env sh
    set -x -e
    # Can we get a stable version by bumping just the pre_label?
    # This will fail when pre_label bumping cannot be done (already stable),
    # and will include "dev" if it is bumping the calver section.
    NEXT=$(uvx bump-my-version show --increment pre_label new_version 2>/dev/null || echo 'invalid')
    if echo "$NEXT" | grep -qvE 'dev|invalid'; then
      # 2026.2.1-dev0 -> 2026.2.1
      uvx bump-my-version bump pre_label {{ FLAGS }}
    else
      # 2026.2.0 -> 2026.2.1
      # or 2026.2.0-dev0 -> 2026.2.1
      uvx bump-my-version bump num {{ FLAGS }}
      uvx bump-my-version bump pre_label --allow-dirty {{ FLAGS }}
    fi

[private]
_branch-and-push prefix:
    #!/usr/bin/env sh
    set -x -e
    # Re-read version from disk — just variables are evaluated at
    # load time, before the bump modifies pyproject.toml.
    NEW_VERSION=$(uvx bump-my-version show current_version)
    git switch -c "{{ prefix }}-v${NEW_VERSION}"
    git add -A
    git commit -m "v${NEW_VERSION}"
    git push -u origin HEAD

[group('release')]
pre-release *FLAGS: (bump-pre-release FLAGS) (_branch-and-push "pre-release")

[group('release')]
release *FLAGS: (bump-release FLAGS) (_branch-and-push "release")
    gh pr create --fill
