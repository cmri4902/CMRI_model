#!/bin/bash
#SBATCH --job-name=cmri-model-verify
#SBATCH --partition=gpu
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --gres=gpu:h200:1
#SBATCH --time=04:00:00
#SBATCH --output=/project/yli4/ypan/runs/h200/CMRI_model/slurm/%x-%j.out
#SBATCH --error=/project/yli4/ypan/runs/h200/CMRI_model/slurm/%x-%j.err
# =============================================================================
# CMRI_model — HPC verification driver
#
# Runs pretrain/tools/verify_cmri_model_hpc.py, which performs the nine checks
# that cannot run off the HPC. It is READ-ONLY: it never installs, upgrades,
# reinstalls or otherwise modifies the heart_gpu environment, never writes a
# checkpoint, and never submits a training job.
#
# TWO WAYS TO RUN
#
#   Login node (checks 1, 3, 4, 5, 6, 8 -- no GPU):
#       bash scripts/verify_cmri_model_hpc.sh --login
#
#   Inside an allocation (all nine checks), on the default node cmri-gpu05:
#       sbatch scripts/verify_cmri_model_hpc.sh
#   or, to apply CMRI_GPU_NODELIST / CMRI_GPU_EXCLUDE overrides safely:
#       bash scripts/verify_cmri_model_hpc.sh --submit
#   or interactively:
#       srun --partition=gpu --gres=gpu:h200:1 --cpus-per-task=8 --mem=64G \
#            --time=02:00:00 --pty bash
#       bash scripts/verify_cmri_model_hpc.sh
#
# NODE SELECTION (default cmri-gpu05; configurable)
#   The H200 CUDA diagnostic SUCCEEDED on cmri-gpu05 and FAILED on cmri-gpu04,
#   so cmri-gpu05 is the DEFAULT for this job. That is a historical
#   observation, not a permanent fact: node state changes with driver and
#   firmware updates. Check 2 runs the real fp16 matmul that failed, and the
#   report records the node it ran on -- RECHECK, do not assume the default
#   stays correct forever.
#
#   The default is applied by --submit, which uses the same resolver as the two
#   training arms (scripts/cmri_gpu_node.sh), so the arms and this job can
#   never disagree about node policy:
#
#       bash scripts/verify_cmri_model_hpc.sh --submit        # -> cmri-gpu05
#       CMRI_GPU_NODELIST=cmri-gpu07 bash ... --submit        # explicit pin
#       CMRI_GPU_EXCLUDE=cmri-gpu04  bash ... --submit        # exclude instead
#       CMRI_GPU_NODELIST=auto       bash ... --submit        # scheduler picks
#       bash scripts/verify_cmri_model_hpc.sh --print-submit  # show, submit nothing
#
#   There is deliberately no --nodelist in the #SBATCH header: a static pin
#   plus a command-line --exclude is how an unsatisfiable request gets built,
#   and Slurm answers that by leaving the job pending forever. Node selection
#   lives in exactly one place. Submitting the script directly with
#   `sbatch scripts/verify_cmri_model_hpc.sh` is still supported and lets the
#   scheduler choose; the report records whichever node it landed on.
#
# OPTIONS (all optional)
#   --submit                 resolve the GPU node and sbatch this script
#   --print-submit           print that sbatch command and exit (submits nothing)
#   --login                  login-node stage: skip the GPU-only checks
#   --lnpdb-splits PATH      enable arm B smoke-testing and the realised
#                            composition check (check 8 needs it)
#   --strict-pins            treat a dependency version difference as a
#                            FAILURE rather than a warning
#   --skip 5                 skip a check by number (e.g. the long test suites)
#   --json-out PATH          machine-readable report
#   anything else is passed straight through to the Python tool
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

here="$CMRI_SCRIPTS_DIR"
pretrain_dir="$(cd "$here/.." && pwd)"
model_root="$(cd "$pretrain_dir/.." && pwd)"
deploy_root="$(cd "$model_root/../.." && pwd)"
tool="$pretrain_dir/tools/verify_cmri_model_hpc.py"
[ -f "$tool" ] || { echo "ERROR: missing $tool" >&2; exit 1; }

stage="auto"
passthrough=()
json_out=""
do_submit=0
print_only=0
while [ "$#" -gt 0 ]; do
    case "$1" in
        --login)       stage="login" ;;
        --gpu)         stage="gpu" ;;
        --submit)      do_submit=1 ;;
        --print-submit) do_submit=1; print_only=1 ;;
        --json-out)    shift; json_out="${1:-}" ;;
        *)             passthrough+=("$1") ;;
    esac
    shift
done

# >>> --submit / --print-submit: submit THIS script with resolved node flags >>>
# There is deliberately NO --nodelist in the #SBATCH header. A static header
# pin plus a command-line --exclude would hand Slurm two node constraints, and
# an unsatisfiable pair leaves the job pending forever instead of failing. The
# node is therefore chosen in exactly one place: the resolver below.
if [ "$do_submit" = 1 ]; then
    # shellcheck source=cmri_gpu_node.sh
    . "$here/cmri_gpu_node.sh"
    cmri_resolve_gpu_node
    cmri_assert_node_satisfiable "${CMRI_GPU_NODE_EFFECTIVE:-}" "${CMRI_GPU_EXCLUDE:-}"
    sb=(sbatch)
    [ "${#CMRI_GPU_NODE_FLAGS[@]}" -gt 0 ] && sb+=("${CMRI_GPU_NODE_FLAGS[@]}")
    # Submit the path in the CHECKOUT. Using ${BASH_SOURCE[0]} here would
    # re-submit a spooled copy if --submit were ever reached from inside a
    # job, and sbatch would then record a spool path as Command=.
    sb+=("$CMRI_CHECKOUT_SELF")
    [ "${#passthrough[@]}" -gt 0 ] && sb+=("${passthrough[@]}")
    [ -n "$json_out" ] && sb+=(--json-out "$json_out")
    echo "GPU node selection: $CMRI_GPU_NODE_SOURCE"
    printf 'command:'; printf ' %q' "${sb[@]}"; printf '\n'
    if [ "$print_only" = 1 ]; then
        echo "(--print-submit: nothing was submitted)"
        exit 0
    fi
    exec "${sb[@]}"
fi

# >>> environment: activate, never install >>>
if [ "${CMRI_SKIP_ENV:-0}" != "1" ]; then
    if ! type module >/dev/null 2>&1; then
        for f in /etc/profile.d/lmod.sh /etc/profile.d/modules.sh; do
            # shellcheck disable=SC1090
            [ -f "$f" ] && . "$f"
        done
    fi
    if type module >/dev/null 2>&1; then
        module load git/2.42.0 >/dev/null 2>&1 || echo "WARNING: 'module load git/2.42.0' failed" >&2
        module load miniconda3/py311_24.1.2 >/dev/null 2>&1 \
            || echo "WARNING: 'module load miniconda3/py311_24.1.2' failed" >&2
    fi
    conda_sh="${CMRI_CONDA_SH:-/mnt/software/miniconda3/py311_24.1.2/etc/profile.d/conda.sh}"
    if [ -f "$conda_sh" ]; then
        # shellcheck disable=SC1090
        . "$conda_sh"
        conda activate "${CMRI_CONDA_ENV:-heart_gpu}" \
            || { echo "ERROR: cannot activate ${CMRI_CONDA_ENV:-heart_gpu}" >&2; exit 1; }
    else
        echo "WARNING: conda bootstrap not found at $conda_sh; using the current PATH" >&2
    fi
fi
export PYTHONNOUSERSITE=1          # ~/.local packages must never shadow heart_gpu
PY="${CMRI_PYTHON:-/home/ypan/.conda/envs/heart_gpu/bin/python}"
[ -x "$PY" ] || PY="$(command -v python)"
[ -n "$PY" ] || { echo "ERROR: no python found" >&2; exit 1; }

echo "=============================================================================="
echo " CMRI_model HPC verification"
echo "=============================================================================="
echo " host            : $(hostname)"
echo " SLURM job       : ${SLURM_JOB_ID:-<none: running directly>}"
echo " SLURM node      : ${SLURMD_NODENAME:-${SLURM_JOB_NODELIST:-<none>}}"
echo " node default    : ${CMRI_GPU_DEFAULT_NODE:-cmri-gpu05} (H200 CUDA diagnostic passed here; failed on cmri-gpu04)"
echo " node request    : nodelist=${CMRI_GPU_NODELIST:-<unset>} exclude=${CMRI_GPU_EXCLUDE:-<none>}"
echo " python          : $PY"
echo " deployment root : $deploy_root"
echo " stage           : $stage"
echo "=============================================================================="
echo

if [ -z "${SLURM_JOB_ID:-}" ] && [ "$stage" = "gpu" ]; then
    echo "WARNING: --gpu outside an allocation. Submit with sbatch, or use srun --pty." >&2
fi

if command -v nvidia-smi >/dev/null 2>&1; then
    nvidia-smi || echo "WARNING: nvidia-smi returned non-zero on $(hostname)" >&2
else
    echo "(no nvidia-smi on this host)"
fi
echo

default_json="${deploy_root}/reports/hpc/hpc_verification-$(hostname)-${SLURM_JOB_ID:-local}.json"
json_out="${json_out:-$default_json}"
mkdir -p "$(dirname "$json_out")" 2>/dev/null || true

set +e
"$PY" "$tool" --stage "$stage" \
    --model-root "$model_root" \
    --validation-dir "$deploy_root/validation" \
    --json-out "$json_out" \
    "${passthrough[@]}"
rc=$?
set -e

echo
echo "report : $json_out"
case "$rc" in
    0) echo "RESULT : all checked items passed." ;;
    1) echo "RESULT : at least one check FAILED. Nothing was repaired and the environment was"
       echo "         not modified. Read the failures above before doing anything else." ;;
    2) echo "RESULT : nothing could be checked; the environment is not usable from here." ;;
esac
echo
echo "A SKIPPED check is not a pass. Before any production submission, both the login-node"
echo "stage and the GPU stage must have run, with arm B's --lnpdb-splits supplied."
exit "$rc"
