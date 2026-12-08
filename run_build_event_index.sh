#!/usr/bin/env bash
# run_build_event_index.sh
#
# Purpose:
# run build_event_index.py for the 20261019_Fisher_depth_probe run inside the plotting container, which has djcdata. If uproot is in the same container, check L3 runs too; otherwise it is reported as skipped.
# Arguments given on the command line are appended to the ones below and override them
# One index per split: --out-dir is the split folder runs/<run>/<split>. The
# split's files and the batch size come from --dump-dir; another epoch of the
# same split reuses the index and only reruns check L1.
#
# cyan.jo, Claude Opus5.5 Extra, 2026-10-21
# 2026-12-07 (cyan.jo, Claude Opus5.5): new Results/ layout: --dump-dir, split folder

CONTAINER=/ceph/cjo/containers/plotting.sif
SOURCE_DIR=$( cd "$( dirname "${BASH_SOURCE[0]}" )" && pwd -P )
# PROBE_DIR=/work/cjo/e2ereco_topas/20261019_Fisher_depth_probe/Results/20261019_Fisher_depth_probe_per_hit/grad
# PROBE_DIR=/work/cjo/e2ereco_local/20261118_Fisher_depth_probe/Results/20261118_Fisher_depth_probe_per_hit/grad
# PROBE_DIR=/work/cjo/topas_gradient_probe/20261126_gradient_probe/Results/20261126_gradient_probe_per_hit/grad
RESULTS=/work/cjo/topas_gradient_probe/20261126_gradient_probe/Results
SPLIT=test
DUMP_DIR=${RESULTS}/eval/${SPLIT}/epoch015/per_hit

ARGS=(
    # --djcdc     /ceph/cjo/DICEv1_4_0_small/SingleJet_pt30_eta1p2_1p7_100k/ten_files_conversion/dataCollection.djcdc
    # --converter /work/cjo/e2ereco_bernoulli_reproduction/source/modules/datastructures/TrainData_DICE_cellparent.py
    # --root-dir  /ceph/cjo/DICEv1_4_0/SingleJet_pt30_eta1p2_1p7_100k
    # --probe-csv "${PROBE_DIR}/gradient_gn1.csv"   # any one stage: all stages list the same hits
    # --out-dir   /ceph/cjo/GradientProbe/runs/20261019_Fisher_depth_probe
    --djcdc     /ceph/jkiesele/datasets/dice/qcd_singlejet_pt20-200_eta3_noPromptLep/merged_global_tR0p65/djc/dataCollection.djcdc
    --converter /work/cjo/e2ereco_gradient_probe/e2ereco_gradient_probe/modules/datastructures/TrainData_DICE_cellparent.py
    --root-dir  /ceph/jkiesele/datasets/dice/qcd_singlejet_pt20-200_eta3_noPromptLep/merged_global_tR0p65
    --dump-dir  "${DUMP_DIR}"   # split, its files, batch size; first stage CSV for L1
    --out-dir   /ceph/cjo/GradientProbe/runs/20261126_gradient_probe/${SPLIT}
)

apptainer exec \
    -B /work \
    -B /ceph \
    --pwd "${SOURCE_DIR}" \
    "${CONTAINER}" \
    python3 build_event_index.py "${ARGS[@]}" "$@"