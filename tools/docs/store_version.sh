#!/usr/bin/env bash
# Commit one built version of the documentation to the gh-pages branch, and push it. Used by .github/workflows/docs.yml.
# Usage: store_version.sh HTML_FOLDER VERSION
set -euo pipefail

html=$(realpath "$1")
version=$2
tool=$(realpath "$(dirname "$0")/docs_versions.py")
site=$(mktemp -d)

# The credentials of actions/checkout belong to this checkout, so work from here with a second worktree
git worktree add --detach --no-checkout "$site" >/dev/null
trap 'git worktree remove --force "$site"' EXIT

for attempt in 1 2 3 4 5; do
  if git ls-remote --exit-code --heads origin gh-pages >/dev/null; then
    git fetch --depth=1 origin gh-pages
    git -C "$site" checkout --quiet --force --detach "$(git rev-parse FETCH_HEAD)"
  else
    # The first version: start an empty branch
    git -C "$site" checkout --quiet --orphan "gh-pages-new-$attempt"
    git -C "$site" rm -r --force --quiet .
  fi
  python "$tool" publish "$html" "$site" "$version"
  git -C "$site" add --all --force
  if git -C "$site" diff --cached --quiet; then
    echo "Nothing changed."
    exit 0
  fi
  git -C "$site" -c user.name="github-actions[bot]" -c user.email="github-actions[bot]@users.noreply.github.com" \
    commit --quiet -m "Documentation of $version"
  if git -C "$site" push origin HEAD:refs/heads/gh-pages; then
    exit 0
  fi
  echo "Another version was stored at the same time. Trying again ($attempt)."
  sleep $((attempt * 3))
done
echo "Could not store the documentation of $version." >&2
exit 1
