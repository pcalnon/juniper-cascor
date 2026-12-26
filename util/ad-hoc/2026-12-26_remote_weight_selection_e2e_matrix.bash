#!/usr/bin/env bash
# Project: juniper-cascor
# Sub-Project: ad-hoc tooling
# Author: Paul Calnon
# Created: 2026-12-26
# Status: ad-hoc — acceptance evidence for design note 2026-12-24 §11.6 (remote workers carry candidate_weight_selection)
# Retire when: the release that carries §11.6 is out and its acceptance has been recorded.
# Related: util/ad-hoc/2026-12-26_remote_weight_selection_e2e.py (one case)
#
# Runs the cases of §11.6.4, one JSON line each, into tmp/rws/matrix.jsonl of this checkout (never /tmp), and keeps
# each case's arrays in tmp/rws/<case>.npz. Run from the checkout root. Point these at the environments under test:
#   W_NEW      a juniper-cascor-worker console script from an environment with this change's worker and model
#   W_OLD      worker 0.7.0 with juniper-cascor-model 0.1.1 (the published pair)
#   W_OLDNEWM  worker 0.7.0 with this change's juniper-cascor-model
#   S836       a checkout of juniper-cascor at #836 (ab5523b1);  PRE  a checkout before it (bbaeda56)
# Usage: bash util/ad-hoc/2026-12-26_remote_weight_selection_e2e_matrix.bash A-best A-last C1-best ...
source /opt/miniforge3/etc/profile.d/conda.sh && conda activate JuniperCascor1
export TMPDIR=$PWD/tmp JUNIPER_CASCOR_SNAPSHOTS_DIR=$PWD/tmp/snap
: "${W_NEW:?}" "${W_OLD:=/opt/miniforge3/envs/JuniperCascor1/bin/juniper-cascor-worker}" "${W_OLDNEWM:?}" "${S836:?}" "${PRE:?}"
NEW=$PWD
mkdir -p tmp/rws
port=18310
run() { # case root worker selection
  port=$((port + 1))
  timeout 280 python util/ad-hoc/2026-12-26_remote_weight_selection_e2e.py --cascor-root "$2" --worker "$3" --selection "$4" --input-scale 10 --learning-rate 0.5 --label "$1" --port $port --out "tmp/rws/$1.npz" > "tmp/rws/$1.out" 2>&1
  echo "rc=$? $1" >&2
  tail -1 "tmp/rws/$1.out" >> tmp/rws/matrix.jsonl
}
: > tmp/rws/matrix.jsonl
for c in "$@"; do
  case $c in
    A-best) run "$c" "$NEW" "$W_NEW" best ;;
    A-last) run "$c" "$NEW" "$W_NEW" last ;;
    C1-best) run "$c" "$NEW" "$W_OLD" best ;;
    C1-last) run "$c" "$NEW" "$W_OLD" last ;;
    C2-best) run "$c" "$NEW" "$W_OLDNEWM" best ;;
    C2-last) run "$c" "$NEW" "$W_OLDNEWM" last ;;
    D-new) run "$c" "$PRE" "$W_NEW" none ;;
    D-old) run "$c" "$PRE" "$W_OLD" none ;;
    E-best) run "$c" "$S836" "$W_NEW" best ;;
    E-last) run "$c" "$S836" "$W_NEW" last ;;
    *) echo "unknown case $c" >&2 ;;
  esac
done
# Remote "last" bit-identity against the published baseline (server before #836, worker 0.7.0, model 0.1.1).
python - <<'PY'
import numpy as np, os
if os.path.exists("tmp/rws/D-old.npz"):
    base = np.load("tmp/rws/D-old.npz")
    keys = sorted(k for k in base.files if k.startswith("direct_"))
    for label in ("A-last", "C1-last", "C2-last", "D-new", "E-last", "A-best"):
        if os.path.exists(f"tmp/rws/{label}.npz"):
            z = np.load(f"tmp/rws/{label}.npz")
            print(label, "remote arrays bit-identical to D-old:", all(np.array_equal(z[k], base[k]) for k in keys))
PY
