#!/bin/sh
# Lists covered files that changed since the SYNC commits, and the model elements each one feeds.
# Usage: drift.sh <gitlab-checkout> [ai-gateway-checkout]   (the second defaults to this repository)
# Compares the working tree, so uncommitted changes count.
# A SYNC commit the checkout lacks is fetched from origin: first DRIFT_FETCH_REF if set, then the refs SYNC lists in
# GITLAB_SYNC_FETCH or AIGW_SYNC_FETCH, in order, then the commit itself.
# Exit 0: nothing covered changed. Exit 1: read the list. Exit 2: covered.txt, a checkout, a SYNC commit or a covered
# path is missing, so some rows could not be checked.
set -u
here=$(cd "$(dirname "$0")" && pwd)
gitlab=${1:-}
aigw=${2:-$(git -C "$here" rev-parse --show-toplevel)}
. "$here/SYNC"
changed=0
skipped=0
rows=0
ready=""
connector_version() { awk '/^name = "gitlab-cloud-connector"$/ { getline; print; exit }'; }
not_checked() { echo "NOT CHECKED  $1"; exit 2; }
has_commit() { git -C "$1" cat-file -e "$2^{commit}" 2>/dev/null; }
fetch_sync() {
  for ref in ${DRIFT_FETCH_REF:-} $(echo "$3" | tr ',' ' ') "$2"; do
    git -C "$1" fetch -q origin "$ref" 2>/dev/null && has_commit "$1" "$2" && return 0
  done
  return 1
}
[ -r "$here/covered.txt" ] || not_checked "covered.txt is missing or can't be read"
while IFS='	' read -r repo path what element; do
  case $repo in ''|\#*) continue;; esac
  rows=$((rows + 1))
  case $repo in
    gitlab) dir=$gitlab sha=$GITLAB_SYNC refs=${GITLAB_SYNC_FETCH:-};;
    ai-gateway) dir=$aigw sha=$AIGW_SYNC refs=${AIGW_SYNC_FETCH:-};;
    *) not_checked "covered.txt names an unknown repo '$repo' (gitlab or ai-gateway)";;
  esac
  if [ -z "$dir" ]; then skipped=1; continue; fi
  case " $ready " in *" $repo "*) ;; *)
    # A bare or empty checkout, or a SYNC commit it doesn't have, would make every diff below fail quietly.
    [ "$(git -C "$dir" rev-parse --is-bare-repository 2>/dev/null)" = false ] ||
      not_checked "the $repo rows: $dir is not a git working tree"
    [ -n "$(git -C "$dir" ls-files | head -n 1)" ] || not_checked "the $repo rows: $dir has no checked-out files"
    if ! has_commit "$dir" "$sha" && ! fetch_sync "$dir" "$sha" "$refs"; then
      echo "MISSING  $repo SYNC commit $sha is not in $dir, and fetching ${DRIFT_FETCH_REF:+$DRIFT_FETCH_REF,}$refs or the commit itself from origin didn't bring it."
      echo "         The pin needs moving to the default branch: see \"Moving SYNC\" in .agents/skills/verify-boundary-freshness/SKILL.md."
      exit 2
    fi
    # git reads covered paths from the root of the checkout, so a subdirectory would match none of them.
    dir=$(git -C "$dir" rev-parse --show-toplevel) || not_checked "the $repo rows: can't find the root of $dir"
    case $repo in gitlab) gitlab=$dir;; *) aigw=$dir;; esac
    echo "Comparing $repo $(git -C "$dir" rev-parse --short=12 HEAD) in $dir with SYNC $(echo "$sha" | cut -c1-12)"
    ready="$ready $repo";;
  esac
  case $path in poetry.lock\#*)
    was=$(git -C "$dir" show "$sha:poetry.lock" 2>/dev/null | connector_version)
    now=$(connector_version 2>/dev/null < "$dir/poetry.lock")
    [ -n "$was" ] && [ -n "$now" ] || not_checked "$repo gitlab-cloud-connector version in poetry.lock (SYNC: '$was', now: '$now')"
    if [ "$was" != "$now" ]; then
      echo "CHANGED  $repo gitlab-cloud-connector: $was -> $now -> $element"; echo "         model takes: $what"; changed=1
    fi
    continue;;
  esac
  git -C "$dir" cat-file -e "$sha:$path" 2>/dev/null || not_checked "$repo $path is not in the SYNC commit: fix covered.txt"
  diff=$(git -C "$dir" diff --name-only "$sha" -- "$path") || not_checked "$repo $path: git diff failed in $dir"
  if [ -n "$diff" ]; then
    echo "CHANGED  $repo $path -> $element"; echo "         model takes: $what"; changed=1
  fi
done < "$here/covered.txt"
[ $rows -gt 0 ] || not_checked "covered.txt has no rows"
if [ $skipped = 1 ]; then
  echo "NOT CHECKED  the gitlab rows in covered.txt. Pass a gitlab checkout as the first argument."
  exit 2
fi
[ $changed = 0 ] && echo "No covered file changed since the SYNC commits."
exit $changed
