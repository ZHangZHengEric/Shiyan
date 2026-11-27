#!/usr/bin/env bash
set -euo pipefail
if (( $# != 1 )); then
  printf 'Usage: bash %s DATA_ROOT\n' "$0" >&2
  exit 2
fi
mkdir -p "$1"
data="$(cd "$1" && pwd)"
work="$data/manifests/mdn-v1"
mkdir -p "$work"
cd "$work"
exec 9>.download.lock
flock -n 9
raw="$data/raw/mdn"
mkdir -p "$raw"
learning=21973263ba859ff3477919087b488157f9d618a6
printf '%s\t%s\n' content 9274067a31863bf4ce49bd8dc3a2623e1f3f7590 translated-content 27ad40bf29d2a34f92fb128ef38293da0f97b562 learning-area "$learning" > versions.tsv
fetch() {
  local name=$1 version=$2 target="$raw/$1.tar.gz"
  if [[ ! -f "$target" ]]; then
    for i in 1 2 3; do
      if curl -fsSL --connect-timeout 10 --max-time 420 "https://codeload.github.com/mdn/$name/tar.gz/$version" -o "$target.part" && tar -tzf "$target.part" >/dev/null; then
        mv "$target.part" "$target"
        break
      fi
      sleep 4
    done
  fi
  test -s "$target"
  sha256sum "$target" > "$name.sha256"
  echo "VERIFIED $name $version $(stat -c %s "$target")"
}
pids=()
while IFS=$'\t' read -r name version; do
  fetch "$name" "$version" &
  pids+=("$!")
done < versions.tsv
for pid in "${pids[@]}"; do wait "$pid"; done
date --iso-8601=seconds > complete
