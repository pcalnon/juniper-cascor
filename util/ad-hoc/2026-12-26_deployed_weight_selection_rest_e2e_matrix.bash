#!/usr/bin/env bash
# Project: juniper-cascor
# Sub-Project: ad-hoc tooling
# Author: Paul Calnon
# Created: 2026-12-26
# Status: ad-hoc — pre-release acceptance for design note 2026-12-24 §11.6 (remote workers carry candidate_weight_selection)
# Retire when: juniper-cascor-model 0.2.0, juniper-cascor-worker 0.8.0 and the juniper-cascor minor that carry §11.6 are released.
# Related: util/ad-hoc/2026-12-26_deployed_weight_selection_rest_e2e.py (one case)
#
# Runs every deployed-service case, one JSON line each, into tmp/dws/matrix.jsonl of this checkout (never /tmp), and
# compares each case's final network with the local reference for its rule. Run from the checkout root.
#   W_NEW  a juniper-cascor-worker console script whose environment holds the worker and model to be released
#   W_OLD  worker 0.7.0 with juniper-cascor-model 0.1.1, the published pair
#   MAIN   a checkout of juniper-cascor main before this fix (73864214), the control that shows the defect
#   PRE    a checkout before juniper-cascor#836 (bbaeda56), which predates the setting, for the released behavior
# Usage: W_NEW=tmp/venv-rc/bin/juniper-cascor-worker bash util/ad-hoc/2026-12-26_deployed_weight_selection_rest_e2e_matrix.bash
source /opt/miniforge3/etc/profile.d/conda.sh && conda activate JuniperCascor1
export TMPDIR=$PWD/tmp
: "${W_NEW:?}" "${W_OLD:=/opt/miniforge3/envs/JuniperCascor1/bin/juniper-cascor-worker}" "${MAIN:?}" "${PRE:?}"
mkdir -p tmp/dws
: > tmp/dws/matrix.jsonl
port=18440
run() { # label selection [extra args...]
  local label=$1 selection=$2
  shift 2
  port=$((port + 1))
  timeout 900 python util/ad-hoc/2026-12-26_deployed_weight_selection_rest_e2e.py --label "$label" --selection "$selection" --port $port --out "tmp/dws/$label.json" "$@" > "tmp/dws/$label.out" 2>&1
  echo "rc=$? $label" >&2
  tail -1 "tmp/dws/$label.out" >> tmp/dws/matrix.jsonl
}
for s in best last; do
  run "local-$s" $s                                                   # the reference: no workers
  run "new2-$s" $s --worker "$W_NEW" --worker "$W_NEW"                # two new workers
  run "new2-patch-$s" $s --via-patch --worker "$W_NEW" --worker "$W_NEW"  # the rule set by PATCH /v1/training/params
  run "mixed-$s" $s --worker "$W_OLD" --worker "$W_NEW"               # worker 0.7.0 and a new worker registered together
  run "old1-$s" $s --worker "$W_OLD"                                  # worker 0.7.0 alone
  run "main-local-$s" $s --cascor-root "$MAIN"                        # controls: main before the fix
  run "main-new2-$s" $s --cascor-root "$MAIN" --worker "$W_NEW" --worker "$W_NEW"
done
run "pre-local" none --cascor-root "$PRE"                             # controls: before #836, the published worker pair
run "pre-old2" none --cascor-root "$PRE" --worker "$W_OLD" --worker "$W_OLD"
python - <<'PY'
import json
def topo(label):
    return json.load(open(f"tmp/dws/{label}.json"))["topology"]
print("local-best vs local-last, final networks DIFFER (the rules are distinguishable):", topo("local-best") != topo("local-last"))
for s in ("best", "last"):
    for case in ("new2", "new2-patch", "mixed", "old1"):
        print(f"{case}-{s} final network equals local-{s}:", topo(f"{case}-{s}") == topo(f"local-{s}"))
    print(f"main-local-{s} equals local-{s} (the fix changes no local run):", topo(f"main-local-{s}") == topo(f"local-{s}"))
    print(f"control: main-new2-{s} equals main-local-{s}:", topo(f"main-new2-{s}") == topo(f"main-local-{s}"))
print("pre-local equals local-last (the default last reproduces the earlier behavior):", topo("pre-local") == topo("local-last"))
print("control: pre-old2 equals pre-local:", topo("pre-old2") == topo("pre-local"))
PY
