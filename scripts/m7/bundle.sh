#!/usr/bin/env bash
# Mac side: packs what the box needs → out/bundle/pokesage_m7_<date>.tar.gz + .sha256, with setup.sh beside them
# (the box's entry point; upload all three to Drive: $M7_DRIVE/bundle). The code is `git archive HEAD`, so the box
# runs exactly the committed code; the data is what the harness, the retriever's checks and training read.
set -euo pipefail
. "$(dirname "$0")/env.sh"
cd "$ROOT"
git diff --quiet HEAD -- || { echo "uncommitted changes: the bundle carries HEAD only; commit first" >&2; exit 1; }

lance=data/index/lancedb   # only the live tables base.manifest.json names, not older builds
tables=$(sed -nE 's/.*"(chunks|sections)_table": "([^"]*)".*/\2/p' $lance/base.manifest.json)
data=(data/synth/final data/eval
      data/synth/c/final/train.jsonl data/synth/c/final/val.jsonl data/synth/c/final/probe.jsonl data/synth/c/final/probe_ids  # R7-R9
      data/synth/c/final/e13_ids.json  # R8 E13's ladder steps (e13.py ids)
      data/kb/pokesage.duckdb data/cache/judge_verdicts.jsonl
      data/merged                      # entity names for the retriever, pages and dossiers for the tools
      data/index/queries               # precomputed question vectors (pre-embed appends the box's misses)
      data/index/chunk_ids.txt data/index/embeddings.npy data/index/embed_meta.json data/index/text_hashes.txt  # self-check
      $lance/base.manifest.json
      docs/gpu_runbook.md)             # git-ignored (so not in git archive), but the box follows it
[ -f docs/gpu_runbook.md ] || { echo "docs/gpu_runbook.md is missing: the box needs it" >&2; exit 1; }
for t in $tables; do data+=("$lance/$t.lance"); done

name=pokesage_m7_$(date -u +%Y%m%d)
dir=$OUT/bundle
mkdir -p "$dir"
git archive --format=tar -o "$dir/$name.tar" HEAD
git rev-parse HEAD > "$dir/GIT_SHA"   # the box has no .git; the run manifest reads the code version from here
COPYFILE_DISABLE=1 tar --no-xattrs -rf "$dir/$name.tar" -C "$dir" GIT_SHA && rm "$dir/GIT_SHA"
# COPYFILE_DISABLE / --no-xattrs: no macOS ._ files or extended attributes for Linux tar to trip over
COPYFILE_DISABLE=1 tar --no-xattrs -rf "$dir/$name.tar" --exclude .DS_Store --exclude __pycache__ "${data[@]}"
gzip -f "$dir/$name.tar"
(cd "$dir" && shasum -a 256 "$name.tar.gz" > "$name.tar.gz.sha256")
cp scripts/m7/setup.sh "$dir/"
ls -lh "$dir/$name.tar.gz"
cat "$dir/$name.tar.gz.sha256"
