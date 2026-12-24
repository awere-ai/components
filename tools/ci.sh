#!/usr/bin/env bash
set -euo pipefail

# Run from the repository root whatever the caller's directory.
cd "$(dirname "$0")/.."
work="$PWD/build/ci"
export XDG_CACHE_HOME="$work/cache"
export AWERE_IMAGE_STORE="${AWERE_IMAGE_STORE:-$work/images}"
export TMPDIR="$work/tmp"
export PYTHONDONTWRITEBYTECODE=1
mkdir -p "$XDG_CACHE_HOME" "$TMPDIR"
projects=(messages llm-agent chat-room)

case "${1:-}" in
    build)
        rm -rf "$work/releases"
        awere-sdk pack messages -o "$work/releases/messages"
        for project in llm-agent chat-room; do
            schemas=(completion envelope prompt)
            if [[ $project == llm-agent ]]; then
                schemas+=(message tool tool-call tool-result)
            fi
            (
                cd "$project"
                for schema in "${schemas[@]}"; do
                    awere-sdk schema sync "awere-ai.messages.$schema@1.0" \
                        --from "$work/releases/messages" --cache "$work/schemas"
                done
                awere-sdk pack --cache "$work/schemas" -o "$work/releases/$project"
            )
        done
        ;;
    digests)
        for project in "${projects[@]}"; do
            result=$(awere release check "$work/releases/$project")
            echo "$result"
            python - "$project" "$result" <<'PY'
import re
import sys
from pathlib import Path

project, output = sys.argv[1:]
name = f"awere-ai.{project}"
pattern = r"sha256:[0-9a-f]{64}"
expected = [
    digest
    for row in Path("README.md").read_text().splitlines()
    if row.startswith(f"| `{name}` |")
    for digest in re.findall(pattern, row)
]
if len(expected) != 1:
    sys.exit(f"Expected one release digest for {name} in README.md")
if re.findall(pattern, output) != expected:
    sys.exit(f"{name} digest mismatch: README.md expects {expected[0]}, got {output}")
PY
        done
        ;;
    test)
        for project in "${projects[@]}"; do
            (cd "$project" && python -B -m pytest)
        done
        python -B -m pytest examples/llm
        ;;
    *)
        echo "Usage: tools/ci.sh {build|digests|test}" >&2
        exit 2
        ;;
esac
