#!/usr/bin/env bash
# run_all.sh
#
# Purpose: run the whole chain for one dump of one run.
# A dump is Results/eval/<SPLIT>/epoch<NNN>/per_hit of the training run
# (SPLIT = val or test; written by training for the best epoch on val, and
# by evaluate_gradient_probe.py --per-hit). Its outputs go to
#   <RUN_DIR>/<SPLIT>/events.csv, events_meta.json   one index per split,
#                                                    shared by its epochs
#   <RUN_DIR>/<SPLIT>/epoch<NNN>/                    statistics, beta, viewer
#   1. run_build_event_index.sh    event_id -> root file and entry (checks L1, L3);
#                                  if the split folder already has the index,
#                                  only L1 is rerun for this dump
#   2. run_gradient_statistics.sh  gradient distributions and hit selection
#   3. run_beta_statistics.sh      beta histogram and (z, beta) per stage
#   4. run_gradient_hit_viewer.sh  event views (check L5)
# The run is set here, in the "Run settings" block below: run_all passes those
# values to every step as arguments. Each wrapper appends them after its own
# ARGS and argparse keeps the last value, so these override the wrappers'
# defaults. The wrappers stay unchanged and still run alone with their own
# defaults.
#
# Any run setting can be changed for one call from the environment:
#   RUN_NAME=20261113_Fisher_depth_probe ./run_all.sh
#   SPLIT=test EPOCH=50 ./run_all.sh
#   SPLIT=val EPOCH=best ./run_all.sh
#   TOP_N=10 MIN_STAGES=2 ./run_all.sh
# Stops at the first step that fails. Arguments go to the viewer, after the
# settings below, so they win, e.g.
#   ./run_all.sh --event-id 1234 --animate none
# Start at a later step when the earlier outputs are already there:
#   FROM=gradient_statistics ./run_all.sh
#   FROM=beta_statistics ./run_all.sh
#   FROM=gradient_hit_viewer ./run_all.sh
# Each step's output is also saved in LOG_DIR (default <OUT_DIR>/logs), and
# the resolved run settings in LOG_DIR/<stamp>_settings.txt.
# In the background, so you can log out (combine with FROM and arguments):
#   BACKGROUND=1 FROM=gradient_hit_viewer ./run_all.sh
# It prints the PID and how to follow or stop the run; the PID is also kept
# in LOG_DIR/run_all.pid.
#
# cyan.jo, Claude Opus5.5 (Extra), 2026-10-21
# 2026-10-23: BACKGROUND=1
# 2026-11-19: step beta_statistics (needs only the probe dump, runs before the viewer)
# 2026-11-20: one block of run settings, passed to every step as overriding arguments
# 2026-12-07 (cyan.jo, Claude Opus5.5): new Results/ layout: SPLIT and EPOCH pick
#   the dump, one analysis folder per dump; the split's files and the batch
#   size come from the dump's records (BATCH_SIZE, VAL_FRACTION removed)

set -euo pipefail

# ============================== Run settings ==============================
# Everything that changes from run to run. Each line keeps a value already
# set in the environment.
RUN_NAME=${RUN_NAME:-20261126_gradient_probe}
# Where the training ran: e2ereco_local or e2ereco_topas.
# TRAIN_BASE=${TRAIN_BASE:-/work/cjo/e2ereco_topas}
TRAIN_BASE=${TRAIN_BASE:-/work/cjo/topas_gradient_probe}
RESULTS_DIR=${RESULTS_DIR:-${TRAIN_BASE}/${RUN_NAME}/Results}
# Which dump: Results/eval/<SPLIT>/epoch<NNN>/per_hit. EPOCH is a number
# (15 or 015) or a role in Results/checkpoints/<run>_checkpoints.json
# (best, last, initial, epoch_50, ...).
SPLIT=${SPLIT:-test}
EPOCH=${EPOCH:-100}
RUN_DIR=${RUN_DIR:-/ceph/cjo/GradientProbe/runs/${RUN_NAME}}
# Dataset of the training run, its source .root files, and the converter
# that made the .djctd files.
DJCDC=${DJCDC:-/ceph/jkiesele/datasets/dice/qcd_singlejet_pt20-200_eta3_noPromptLep/merged_global_tR0p65/djc/dataCollection.djcdc}
ROOT_DIR=${ROOT_DIR:-/ceph/jkiesele/datasets/dice/qcd_singlejet_pt20-200_eta3_noPromptLep/merged_global_tR0p65}
CONVERTER=${CONVERTER:-/work/cjo/e2ereco_gradient_probe/e2ereco_gradient_probe/modules/datastructures/TrainData_DICE_cellparent.py}
# Probe stages in network order (= CSV names in the dump's grad/). YYYYMMDD
# probes block N at prop_gnN (sender gate, before the kNN aggregation).
STAGES=${STAGES:-gradient_gn1 gradient_gn2 gradient_gn3 gradient_gn4 gradient_post_output}
# Selection: the viewer's --selection is derived, so it always names the
# selection that the statistics step of this call writes.
TOP_N=${TOP_N:-20}
MIN_STAGES=${MIN_STAGES:-2}
EVENTS_PER_STAGE=${EVENTS_PER_STAGE:-30}
SELECTION=${SELECTION:-top${TOP_N}_min${MIN_STAGES}}
# ==========================================================================

# EPOCH -> three digits: the number itself, or the epoch of that checkpoint role.
resolve_epoch() {
    local epoch=$1 manifest
    if [[ ${epoch} =~ ^[0-9]+$ ]]; then
        printf '%03d\n' "$((10#${epoch}))"
        return
    fi
    for manifest in "${RESULTS_DIR}/checkpoints/${RUN_NAME}_checkpoints.json" \
                    "${RESULTS_DIR}/${RUN_NAME}_checkpoints.json"; do
        [[ -f ${manifest} ]] || continue
        python3 -c '
import json, sys
manifest, role = sys.argv[1:3]
roles = json.load(open(manifest)).get("roles", {})
if role not in roles:
    names = ", ".join("%s (epoch %s)" % (r, v["epoch"]) for r, v in roles.items())
    sys.exit("EPOCH=%s is not a role in %s; roles: %s" % (role, manifest, names))
print("%03d" % int(roles[role]["epoch"]))
' "${manifest}" "${epoch}"
        return
    done
    echo "EPOCH=${epoch}: no ${RUN_NAME}_checkpoints.json in ${RESULTS_DIR}/checkpoints; give a number." >&2
    return 1
}
# Derived; each can still be set in the environment (a BACKGROUND=1 restart
# gets them resolved).
EPOCH_TAG=${EPOCH_TAG:-epoch$(resolve_epoch "${EPOCH}")}
DUMP_DIR=${DUMP_DIR:-${RESULTS_DIR}/eval/${SPLIT}/${EPOCH_TAG}/per_hit}
INDEX_DIR=${INDEX_DIR:-${RUN_DIR}/${SPLIT}}
OUT_DIR=${OUT_DIR:-${INDEX_DIR}/${EPOCH_TAG}}
LOG_DIR=${LOG_DIR:-${OUT_DIR}/logs}
SETTINGS=(RUN_NAME RESULTS_DIR SPLIT EPOCH EPOCH_TAG DUMP_DIR RUN_DIR INDEX_DIR
          OUT_DIR LOG_DIR DJCDC ROOT_DIR CONVERTER STAGES TOP_N MIN_STAGES
          EVENTS_PER_STAGE SELECTION)

read -ra stages <<< "${STAGES}"

# Per-step overrides. Not listed here (same for every run, so they stay in the
# wrappers): --fps, --per-event-histograms. The split's files and the batch
# size are not set here either: build_event_index.py reads them from the dump.
BUILD_ARGS=(
    --djcdc     "${DJCDC}"
    --root-dir  "${ROOT_DIR}"
    --converter "${CONVERTER}"
    --dump-dir  "${DUMP_DIR}"
    --probe-csv "${DUMP_DIR}/grad/${stages[0]}.csv"
    --out-dir   "${INDEX_DIR}"
)
STATISTICS_ARGS=(
    --dump-dir   "${DUMP_DIR}"
    --out-dir    "${OUT_DIR}"
    --events-csv "${INDEX_DIR}/events.csv"
    --top-n      "${TOP_N}"
    --min-stages "${MIN_STAGES}"
)
BETA_ARGS=(
    --dump-dir "${DUMP_DIR}"
    --out-dir  "${OUT_DIR}"
    --stages   "${stages[@]}"
)
VIEWER_ARGS=(
    --run-dir          "${OUT_DIR}"
    --converter        "${CONVERTER}"
    --selection        "${SELECTION}"
    --events-per-stage "${EVENTS_PER_STAGE}"
)

SOURCE_DIR=$( cd "$( dirname "${BASH_SOURCE[0]}" )" && pwd -P )
FROM=${FROM:-build_event_index}
STAMP=$(date +%Y%m%d_%H%M%S)

STEPS=(build_event_index gradient_statistics beta_statistics gradient_hit_viewer)
if [[ ! " ${STEPS[*]} " == *" ${FROM} "* ]]; then
    echo "FROM must be one of: ${STEPS[*]}" >&2
    exit 1
fi
# Fail now rather than after the first steps when the dump is missing or incomplete.
if [[ ! -d ${DUMP_DIR}/grad ]]; then
    echo "No dump at ${DUMP_DIR} (no grad/ folder). Dumps of ${RUN_NAME}:" >&2
    ( cd "${RESULTS_DIR}/eval" 2>/dev/null && ls -d -- */epoch*/per_hit ) >&2 || true
    echo "Make it with evaluate_gradient_probe.py --split ${SPLIT} --per-hit (run_test.sh)." >&2
    exit 1
fi
if [[ ! -f ${DUMP_DIR}/meta.json ]]; then
    echo "${DUMP_DIR} has no meta.json: the dump is incomplete (still being written?)." >&2
    exit 1
fi
mkdir -p "${LOG_DIR}"

if [[ ${BACKGROUND:-0} == 1 ]]; then
    # Restart this script detached from the terminal: nohup ignores the hang-up
    # signal sent at logout; setsid gives it its own process group, so one kill
    # stops every step, container and worker process together. The resolved
    # settings are passed on, so the restart uses exactly these values.
    out="${LOG_DIR}/${STAMP}_run_all.out"
    env_settings=()
    for name in "${SETTINGS[@]}"; do env_settings+=("${name}=${!name}"); done
    env "${env_settings[@]}" BACKGROUND=0 FROM="${FROM}" \
        setsid nohup bash "${BASH_SOURCE[0]}" "$@" \
        > "${out}" 2>&1 < /dev/null &
    pid=$!
    echo "${pid}" > "${LOG_DIR}/run_all.pid"
    echo "Running ${RUN_NAME} in the background (PID ${pid}, FROM=${FROM}); you can log out."
    echo "  follow:   tail -f ${out}"
    echo "  running?  ps -o pid,etime,cmd -g ${pid}"
    echo "  stop:     kill -- -${pid}"
    exit 0
fi

# Show the settings and keep them next to the logs.
{
    for name in "${SETTINGS[@]}"; do
        printf '%-17s %s\n' "${name}" "${!name}"
    done
} | tee "${LOG_DIR}/${STAMP}_settings.txt"

# Print Python output as it happens instead of in blocks when piped to tee.
export PYTHONUNBUFFERED=1

started=0
run_step() {
    local name=$1
    shift
    if [[ ${started} == 0 && ${name} != "${FROM}" ]]; then
        echo "=== ${name} skipped (FROM=${FROM})"
        return
    fi
    started=1
    local log="${LOG_DIR}/${STAMP}_${name}.log"
    local start=${SECONDS}
    echo "=== ${name} started $(date +%H:%M:%S), log: ${log}"
    # The command with the overriding arguments, at the top of the step's log.
    if ! { echo "+ $*"; "$@"; } 2>&1 | tee "${log}"; then
        echo "=== ${name} FAILED after $(( SECONDS - start )) s, see ${log}" >&2
        exit 1
    fi
    echo "=== ${name} done in $(( SECONDS - start )) s"
}

run_step build_event_index   bash "${SOURCE_DIR}/run_build_event_index.sh"   "${BUILD_ARGS[@]}"
run_step gradient_statistics bash "${SOURCE_DIR}/run_gradient_statistics.sh" "${STATISTICS_ARGS[@]}"
run_step beta_statistics     bash "${SOURCE_DIR}/run_beta_statistics.sh"     "${BETA_ARGS[@]}"
run_step gradient_hit_viewer bash "${SOURCE_DIR}/run_gradient_hit_viewer.sh" "${VIEWER_ARGS[@]}" "$@"