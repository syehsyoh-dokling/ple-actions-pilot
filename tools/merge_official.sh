#!/usr/bin/env bash
# Merge the per-task outputs of an official harness-eval run (official=1) into ONE entry artifacts/ folder with the
# kit's own import (kit artifacts <entry> --from <run>, the same merge eval/run.py uses), then validate it.
# Inputs: $1 = folder with the downloaded enc-<task>-gpt-oss-120b/results.tgz.enc, $2 = private harness checkout
# (same commit as the run), RESULTS_KEY in the environment. Run from the ple-kit checkout.
# Output: $RUNNER_TEMP/official.tgz.enc (entry artifacts/ + reports), encrypted with RESULTS_KEY.
set -uo pipefail
DL="$1"; HARNESS="$2"
W="$RUNNER_TEMP/merge"; rm -rf "$W"; mkdir -p "$W/runs"
cp -r "$HARNESS" "$W/entry"
( cd "$W/entry" && git init -q && git add -A && git -c user.name=eval -c user.email=eval@localhost commit -qm entry )

ok=0; bad=0
for f in "$DL"/enc-*-gpt-oss-120b/results.tgz.enc; do
  t=$(basename "$(dirname "$f")"); t=${t#enc-}; t=${t%-gpt-oss-120b}
  mkdir -p "$W/runs/$t"
  if ! openssl enc -d -aes-256-cbc -pbkdf2 -pass env:RESULTS_KEY -in "$f" | tar -xzf - -C "$W/runs/$t" out 2>/dev/null; then
    echo "$t: no outputs"; bad=$((bad+1)); continue
  fi
  if uv run python -m kit artifacts "$W/entry" --from "$W/runs/$t/out" > "$W/import-$t.log" 2>&1; then
    echo "$t: imported"; ok=$((ok+1))
  else
    echo "$t: import failed: $(tail -1 "$W/import-$t.log" | cut -c1-160)"; bad=$((bad+1))
  fi
done
echo "imported $ok task runs, $bad failed"

( cd "$W/entry" && git add -A artifacts && git -c user.name=eval -c user.email=eval@localhost commit -qm artifacts ) || true
uv run python -m kit validate "$W/entry" > "$W/validate.log" 2>&1; echo "kit validate exit $?"; tail -3 "$W/validate.log"
uv run python -m kit artifacts "$W/entry" > "$W/artifacts-review.log" 2>&1; echo "kit artifacts exit $?"; tail -15 "$W/artifacts-review.log" | cut -c1-200
python3 - "$W/entry/artifacts/manifest.json" "$W/entry" <<'PY'
import json, subprocess, sys
m = json.load(open(sys.argv[1]))
h = m.get("harness") or {}
print("manifest tasks:", len(m.get("tasks") or {}), "| model_api:", h.get("model_api"))
tree = subprocess.run(["git", "-C", sys.argv[2], "rev-parse", "HEAD~1^{tree}"], capture_output=True, text=True).stdout.strip()
print("harness tree in manifest matches entry:", h.get("tree") == tree if h.get("tree") else "no tree recorded")
PY
tar -C "$W" -czf - entry/artifacts validate.log artifacts-review.log import-*.log \
  | openssl enc -aes-256-cbc -pbkdf2 -salt -pass env:RESULTS_KEY -out "$RUNNER_TEMP/official.tgz.enc"
ls -l "$RUNNER_TEMP/official.tgz.enc"
