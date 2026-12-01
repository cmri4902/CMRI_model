#!/bin/bash
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=16
#SBATCH --job-name=cmri-model-h200-full
#SBATCH --mem=200G
#SBATCH --gres=gpu:h200:1
#SBATCH --partition=gpu
#SBATCH --time=2-00:00:00
#SBATCH --signal=B:USR1@1800
#SBATCH --output=/project/yli4/ypan/runs/h200/slurm/%x-%j.out
#SBATCH --error=/project/yli4/ypan/runs/h200/slurm/%x-%j.err
# =============================================================================
# CMRI_model — user-facing entry point: H200 general pretraining (completed historical stage; do NOT rerun without approval)
#
# The official project and model family name is CMRI_model. This is the name
# operators and documentation use. The science and the infrastructure live in
# the historical engine script
#
#     model/pretrain/scripts/pretrain_heart-h200.sh
#
# which this file execs unchanged. The engine keeps its historical file name on
# purpose: it is listed in config/general_baseline_manifest.json as a PROTECTED
# general-pretraining baseline file (or, for the continual launcher, as the one
# approved modifiable launcher), so renaming the file itself would break the
# baseline-integrity check, the recorded provenance of completed runs and the
# Uni-Core resume contract. Renaming a wrapper is safe; renaming the engine is
# not. See docs/CMRI_MODEL_NAMING_AUDIT.md.
#
# Every environment variable, argument and exit code of the engine applies here
# unchanged; this file adds nothing and overrides nothing. Submitting either
# path is equivalent: sbatch records the submitted path, and both this
# wrapper and the engine resolve the checkout from that record rather than
# from the spooled copy's own directory -- see scripts/cmri_checkout.sh.
# =============================================================================
set -eo pipefail
# >>> CMRI checkout bootstrap — DO NOT EDIT ONE COPY >>>
# sbatch runs a SPOOLED COPY of this file, so "$(dirname "${BASH_SOURCE[0]}")"
# is the Slurm spool directory, not the checkout. This block finds the real
# checkout before anything is resolved relative to it. The authoritative logic
# is scripts/cmri_checkout.sh; this is only the few lines needed to locate that
# file, and it is byte-identical in every spoolable CMRI_model script --
# tests/test_cmri_model_scripts.py reads scripts/cmri_checkout_bootstrap.inc
# and fails if any copy has drifted.
_cmri_boot="${BASH_SOURCE[0]}"
if [ -n "${SLURM_JOB_ID:-}" ] && command -v scontrol >/dev/null 2>&1; then
    _cmri_cmd="$(scontrol show job "$SLURM_JOB_ID" 2>/dev/null | sed -n 's/^ *Command=//p' | head -1)"
    _cmri_cmd="${_cmri_cmd%% *}"
    [ -n "$_cmri_cmd" ] && [ -f "$_cmri_cmd" ] && _cmri_boot="$_cmri_cmd"
fi
for _cmri_dir in "$(dirname "$_cmri_boot")" \
                 "${CMRI_MODEL_REPO:-}/model/pretrain/scripts" \
                 "${HEART_REPO:-}/model/pretrain/scripts"; do
    if [ -n "$_cmri_dir" ] && [ -f "$_cmri_dir/cmri_checkout.sh" ]; then
        # shellcheck source=cmri_checkout.sh
        . "$_cmri_dir/cmri_checkout.sh"
        break
    fi
done
if ! command -v cmri_resolve_checkout >/dev/null 2>&1; then
    echo "ERROR: cannot find scripts/cmri_checkout.sh from '${BASH_SOURCE[0]}'." >&2
    echo "       Under Slurm this file is a spooled copy; set CMRI_MODEL_REPO to" >&2
    echo "       the heart-molecular-pretraining checkout and resubmit." >&2
    exit 1
fi
cmri_resolve_checkout "${BASH_SOURCE[0]}" || exit 1
# <<< CMRI checkout bootstrap <<<

engine="$(cmri_sibling pretrain_heart-h200.sh)" || exit 1
exec bash "$engine" "$@"
