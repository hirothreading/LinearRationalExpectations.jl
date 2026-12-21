#!/bin/bash
# Runs make_fixture.m with MATLAB Dynare 7.2 in a temporary folder (batch mode, output to a log).
# Usage: [OUT_DIR=<folder for the fixture files, default: this folder>] run_fixture.sh
set -u
HERE=$(cd "$(dirname "$0")" && pwd)
DYNARE_REF=${DYNARE_REF:-/Applications/Dynare/7.2-arm64}
MATLAB=${MATLAB:-/Applications/MATLAB_R2026a.app/bin/matlab}
TMP=$(mktemp -d "${TMPDIR:-/tmp}/pencil_layout.XXXXXX")
cp "$HERE/pencil_layout.mod" "$HERE/make_fixture.m" "$TMP/"
# dyn_first_order_solver.m of Dynare 7.2 with one line added after the call to mjdgges, which logs D, E and g1
sed 's/^\(    \[ss, tt, w, sdim, dr.eigval, info1\] = mjdgges(E, D, options_.qz_criterium, options_.qz_zero_threshold);\)$/\1\
    global QZ8LOG; if iscell(QZ8LOG), QZ8LOG{end+1} = struct('"'"'E'"'"', E, '"'"'D'"'"', D, '"'"'g1'"'"', full(g1)); end/' \
    "$DYNARE_REF/matlab/stochastic_solver/dyn_first_order_solver.m" > "$TMP/dyn_first_order_solver.m"
grep -q QZ8LOG "$TMP/dyn_first_order_solver.m" || { echo "patching dyn_first_order_solver.m failed" >&2; exit 1; }
OUT_DIR=${OUT_DIR:-$HERE}
mkdir -p "$OUT_DIR"
cd "$TMP"
OUT_DIR="$OUT_DIR" "$MATLAB" -batch "addpath('$DYNARE_REF/matlab'); addpath(pwd); make_fixture" > "$TMP/run.log" 2>&1 < /dev/null
status=$?
tail -5 "$TMP/run.log"
echo "exit status $status (log $TMP/run.log)"
exit $status
