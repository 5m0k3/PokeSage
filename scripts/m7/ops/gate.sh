#!/usr/bin/env bash
# Pre-rent gate (Mac, plan 22). Rent only after this prints GATE PASS and the Colab Linux gate passed on the same
# GIT_SHA. Cheap checks first:
#   1. no uncommitted changes (the bundle carries HEAD only)
#   2. the newest local bundle was built from HEAD (its GIT_SHA)
#   3. Drive holds that same bundle (sha256 file)
#   4. the whole test suite passes, the fake-box rehearsal included
#   scripts/m7/ops/gate.sh        env: M7_DRIVE, M7_OUT, GATE_SKIP_TESTS=1 (the gate's own tests)
set -euo pipefail
. "$(dirname "$0")/../env.sh"
cd "$ROOT"
fail() { echo "GATE FAIL: $*" >&2; exit 1; }
git diff --quiet HEAD -- || fail "uncommitted changes (the bundle carries HEAD only): commit, rebuild the bundle"
b=$(ls -t "$OUT"/bundle/pokesage_m7_*.tar.gz 2>/dev/null | head -1) || true
[ -n "$b" ] || fail "no bundle in $OUT/bundle: run scripts/m7/bundle.sh"
sha=$(tar -xzOf "$b" GIT_SHA 2>/dev/null) || fail "$b has no GIT_SHA"
head=$(git rev-parse HEAD)
[ "$sha" = "$head" ] || fail "$(basename "$b") was built from $sha, HEAD is $head: rebuild it (scripts/m7/bundle.sh)"
remote=$(rclone cat "$DRIVE/bundle/$(basename "$b").sha256" 2>/dev/null) || fail "Drive has no $(basename "$b").sha256: upload the bundle"
[ "$remote" = "$(cat "$b.sha256")" ] || fail "the bundle on Drive differs from $(basename "$b"): upload it again"
[ -n "${GATE_SKIP_TESTS:-}" ] || .venv/bin/pytest -q -p no:cacheprovider || fail "the test suite (fake box included)"
echo "GATE PASS: HEAD $head = $(basename "$b") on Drive. Next: the Colab Linux gate on this GIT_SHA, then rent."
