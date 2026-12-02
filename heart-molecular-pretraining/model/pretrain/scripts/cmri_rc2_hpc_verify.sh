#!/bin/bash
# =============================================================================
# CMRI_model v0.1.0-rc2 — ONE HPC verification run, ONE report directory
#
# Everything a reviewer needs from the HPC lands in a single directory (and a
# .tar.gz of it): environment and git state, every stage's full log, pytest
# JUnit XML with full tracebacks, the verifier's JSON report, per-stage exit
# codes and durations, and summary.md.
#
# STAGES
#   --login   CPU only, run directly on the login node. Never needs a GPU.
#               L0 environment + git state
#               L1 static: py_compile, bash -n, YAML/JSON parse
#               L2 rc2 targeted tests (regressions, batch iterator, real trainer)
#               L3 the remaining previously-blocked suites + validation suite
#               L4 verify_cmri_model_hpc.py --stage login --skip 5
#                  (checks 1, 3, 4, 6, 8; check 5 IS L2+L3, not repeated)
#   --gpu     run INSIDE a GPU allocation (srun --pty, or the command printed
#             by --print-gpu-submit). Refuses to run without SLURM_JOB_ID.
#               G0 environment + nvidia-smi
#               G1 verify_cmri_model_hpc.py --stage gpu --skip 5
#                  (checks 1-4, 6-9: fp16 on the node, strict checkpoint load,
#                   both arms at batch 8 and at 448 in fp16, composition)
#   --print-gpu-submit
#             print the sbatch command for the --gpu stage (node from the
#             shared resolver, default cmri-gpu05) and exit. SUBMITS NOTHING.
#
# WHAT THIS SCRIPT NEVER DOES (asserted by tests/test_cmri_rc2_regressions.py)
#   * submit anything: it contains no sbatch/srun invocation, only prints one;
#   * start training: it never calls the arm launchers or unicore-train
#     directly (the only trainer runs are the CPU unit-test fixtures of L2,
#     2-layer models on synthetic data in a pytest temp dir);
#   * install, upgrade or modify heart_gpu; write a checkpoint outside pytest
#     temp dirs; touch the General checkpoint, datasets or training output.
#
# OPTIONS
#   --lnpdb-splits PATH   arm B composition / smoke (check 7, 8). Default: the
#                         CMRI LNPDB splits if the file exists.
#   --report-root DIR     default /project/yli4/ypan/heart_evaluation/CMRI_model/rc2_verification
#   --strict-pins         pass through to the verifier
#
# EXIT: 0 every stage passed; 1 at least one stage failed (read summary.md);
#       2 the script could not run at all.
# =============================================================================
set -uo pipefail

mode=""
lnpdb_splits="/project/yli4/ypan/lipid_library/lnpdb_heart/lmdb_full/splits.json"
report_root="${CMRI_VERIFY_REPORT_ROOT:-/project/yli4/ypan/heart_evaluation/CMRI_model/rc2_verification}"
extra=()
while [ $# -gt 0 ]; do
    case "$1" in
        --login) mode=login ;;
        --gpu) mode=gpu ;;
        --print-gpu-submit) mode=print ;;
        --lnpdb-splits) shift; lnpdb_splits="${1:-}" ;;
        --report-root) shift; report_root="${1:-}" ;;
        --strict-pins) extra+=(--strict-pins) ;;
        -h|--help) sed -n '2,45p' "$0"; exit 0 ;;
        *) echo "unknown option: $1" >&2; exit 2 ;;
    esac
    shift
done
[ -n "$mode" ] || { echo "choose --login, --gpu or --print-gpu-submit" >&2; exit 2; }

here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
pretrain_dir="$(dirname "$here")"
model_root="$(dirname "$pretrain_dir")"
package_root="$(dirname "$model_root")"
deploy_root="$(dirname "$package_root")"
self="$here/$(basename "${BASH_SOURCE[0]}")"

# ------------------------------------------------------------ print-only mode
if [ "$mode" = print ]; then
    # shellcheck source=cmri_gpu_node.sh
    . "$here/cmri_gpu_node.sh"
    cmri_resolve_gpu_node
    cmri_assert_node_satisfiable "${CMRI_GPU_NODE_EFFECTIVE:-}" "${CMRI_GPU_EXCLUDE:-}"
    cmd=(sbatch --job-name=cmri-rc2-verify --partition=gpu --nodes=1 --ntasks-per-node=1
         --cpus-per-task=8 --mem=64G --gres=gpu:h200:1 --time=04:00:00
         "--output=/project/yli4/ypan/runs/h200/CMRI_model/slurm/%x-%j.out"
         "--error=/project/yli4/ypan/runs/h200/CMRI_model/slurm/%x-%j.err")
    [ "${#CMRI_GPU_NODE_FLAGS[@]}" -gt 0 ] && cmd+=(${CMRI_GPU_NODE_FLAGS[@]+"${CMRI_GPU_NODE_FLAGS[@]}"})
    inner="bash $(printf '%q' "$self") --gpu --report-root $(printf '%q' "$report_root")"
    [ -n "$lnpdb_splits" ] && inner+=" --lnpdb-splits $(printf '%q' "$lnpdb_splits")"
    cmd+=(--wrap "$inner")
    echo "GPU node selection: ${CMRI_GPU_NODE_SOURCE:-default}"
    echo "Run this yourself to submit the GPU verification stage (nothing was submitted):"
    printf ' %q' "${cmd[@]}"; printf '\n'
    exit 0
fi

if [ "$mode" = gpu ] && [ -z "${SLURM_JOB_ID:-}" ]; then
    echo "--gpu must run inside a Slurm allocation (use --print-gpu-submit, or srun --pty)" >&2
    exit 2
fi

# ------------------------------------------------------------ environment
if ! type module >/dev/null 2>&1; then
    for f in /etc/profile.d/lmod.sh /etc/profile.d/modules.sh; do
        # shellcheck disable=SC1090
        [ -f "$f" ] && . "$f"
    done
fi
if type module >/dev/null 2>&1; then
    module load git/2.42.0 >/dev/null 2>&1 || echo "WARNING: module load git/2.42.0 failed" >&2
    module load miniconda3/py311_24.1.2 >/dev/null 2>&1 || echo "WARNING: module load miniconda3 failed" >&2
fi
conda_sh="${CMRI_CONDA_SH:-/mnt/software/miniconda3/py311_24.1.2/etc/profile.d/conda.sh}"
if [ -f "$conda_sh" ]; then
    # shellcheck disable=SC1090
    . "$conda_sh"
    conda activate "${CMRI_CONDA_ENV:-heart_gpu}" || { echo "cannot activate heart_gpu" >&2; exit 2; }
fi
export PYTHONNOUSERSITE=1
PY="${CMRI_PYTHON:-/home/ypan/.conda/envs/heart_gpu/bin/python}"
[ -x "$PY" ] || PY="$(command -v python)"
[ -n "$PY" ] || { echo "no python" >&2; exit 2; }
UNICORE_SRC="${CMRI_UNICORE_SRC:-/home/ypan/heart_liver/model_train/third_party/Uni-Core}"

stamp="$(date -u +%Y%m%dT%H%M%SZ)"
report="$report_root/${stamp}-${mode}-$(hostname -s)${SLURM_JOB_ID:+-job$SLURM_JOB_ID}"
mkdir -p "$report/logs" "$report/junit" || { echo "cannot create $report" >&2; exit 2; }
summary_rows=()
any_fail=0

run_stage() {           # run_stage ID "description" command...
    local id="$1" desc="$2"; shift 2
    local log="$report/logs/$id.log" t0 rc
    t0=$(date +%s)
    echo ">>> [$id] $desc"
    { echo "# $desc"; printf '# command:'; printf ' %q' "$@"; printf '\n# started %s\n\n' "$(date -u)"; } > "$log"
    "$@" >> "$log" 2>&1
    rc=$?
    printf '\n# exit code %d, %ds\n' "$rc" "$(( $(date +%s) - t0 ))" >> "$log"
    summary_rows+=("| $id | $desc | $rc | $(( $(date +%s) - t0 ))s | logs/$id.log |")
    [ "$rc" -eq 0 ] || any_fail=1
    echo "    exit $rc ($(( $(date +%s) - t0 ))s)"
    return 0
}

pytest_stage() {        # pytest_stage ID "description" CWD paths...
    local id="$1" desc="$2" cwd="$3"; shift 3
    run_stage "$id" "$desc" bash -c 'cd "$1" && shift && exec "$@"' _ "$cwd" \
        "$PY" -m pytest -p no:cacheprovider -rA \
        --tb=long --durations=25 --junitxml="$report/junit/$id.xml" "$@"
}

capture_env() {
    {
        echo "date_utc: $(date -u)"; echo "host: $(hostname)"; uname -a
        echo "slurm_job: ${SLURM_JOB_ID:-<none>} node: ${SLURMD_NODENAME:-<none>}"
        echo "python: $PY"; echo "conda_prefix: ${CONDA_PREFIX:-<none>}"
        type module >/dev/null 2>&1 && module list 2>&1
        "$PY" - <<'PYEOF'
import importlib, platform
print("python_version:", platform.python_version())
for m in ("torch", "numpy", "rdkit", "lmdb", "scipy", "yaml", "pytest", "unicore"):
    try:
        mod = importlib.import_module(m)
        print("%-8s %s %s" % (m, getattr(mod, "__version__", "?"), getattr(mod, "__file__", "")))
    except Exception as exc:
        print("%-8s IMPORT FAILED: %r" % (m, exc))
try:
    import torch
    print("torch_cuda_build:", torch.version.cuda, "cuda_available:", torch.cuda.is_available())
    if torch.cuda.is_available():
        print("gpu:", torch.cuda.get_device_name(0))
except Exception as exc:
    print("torch details failed:", exc)
PYEOF
        echo "unicore_src: $UNICORE_SRC"
        git -C "$UNICORE_SRC" rev-parse HEAD 2>&1
        echo "--- CMRI_model checkout"
        git -C "$deploy_root" rev-parse HEAD 2>&1
        git -C "$deploy_root" describe --tags --always 2>&1
        echo "--- git status --porcelain (must be empty for a clean rc2 verification)"
        git -C "$deploy_root" status --porcelain 2>&1
        command -v nvidia-smi >/dev/null 2>&1 && nvidia-smi 2>&1
    } > "$report/environment.txt" 2>&1
}

capture_env
run_stage L0-git-clean "deployment tree is clean (no leftover HPC debug patch)" \
    bash -c "test -z \"\$(git -C '$deploy_root' status --porcelain)\""

lnpdb_args=()
[ -n "$lnpdb_splits" ] && [ -f "$lnpdb_splits" ] && lnpdb_args=(--lnpdb-splits "$lnpdb_splits")
export PYTHONPATH="$UNICORE_SRC${PYTHONPATH:+:$PYTHONPATH}"

if [ "$mode" = login ]; then
    run_stage L1-static "py_compile + bash -n + config parse" bash -c "
        set -e
        cd '$deploy_root'
        git ls-files '*.py' | grep -v '^publication/' | xargs -d '\n' '$PY' -m py_compile
        for f in \$(git ls-files 'heart-molecular-pretraining/model/pretrain/scripts/*.sh'); do bash -n \"\$f\"; done
        '$PY' -c 'import yaml,json; yaml.safe_load(open(\"config/cmri_model_paths.yaml\")); json.load(open(\"heart-molecular-pretraining/config/general_baseline_manifest.json\"))'
        echo static OK"
    pytest_stage L2-rc2-targeted "rc2 regressions + real batch iterator + real trainer (CPU)" \
        "$pretrain_dir" tests/test_cmri_rc2_regressions.py \
        tests/integration/test_cmri_arm_batch_composition.py \
        tests/integration/test_cmri_arm_trainer_e2e.py
    blocked=$("$PY" -c "
import sys; sys.path.insert(0, '$pretrain_dir/tools')
import verify_cmri_model_hpc as v
skip = {'tests/test_cmri_rc2_regressions.py'}
print(' '.join(m for m in v.BLOCKED_TEST_MODULES if m not in skip))")
    # shellcheck disable=SC2086
    pytest_stage L3a-pretrain-suites "previously-blocked pretrain suites (incl. all of tests/integration)" \
        "$pretrain_dir" $blocked --ignore=tests/integration/test_cmri_arm_trainer_e2e.py \
        --ignore=tests/integration/test_cmri_arm_batch_composition.py
    pytest_stage L3b-pretrain-rest "remaining pretrain tests" "$pretrain_dir" tests \
        $(for m in $blocked tests/test_cmri_rc2_regressions.py; do printf -- '--ignore=%s ' "$m"; done)
    pytest_stage L3c-validation "validation suite" "$deploy_root/validation" tests
    run_stage L4-verifier-login "verify_cmri_model_hpc.py --stage login --skip 5" \
        "$PY" "$pretrain_dir/tools/verify_cmri_model_hpc.py" --stage login --skip 5 \
        --model-root "$model_root" --validation-dir "$deploy_root/validation" \
        --json-out "$report/verifier_login.json" ${lnpdb_args[@]+"${lnpdb_args[@]}"} ${extra[@]+"${extra[@]}"}
else
    run_stage G1-verifier-gpu "verify_cmri_model_hpc.py --stage gpu --skip 5" \
        "$PY" "$pretrain_dir/tools/verify_cmri_model_hpc.py" --stage gpu --skip 5 \
        --model-root "$model_root" --validation-dir "$deploy_root/validation" \
        --json-out "$report/verifier_gpu.json" ${lnpdb_args[@]+"${lnpdb_args[@]}"} ${extra[@]+"${extra[@]}"}
fi

{
    echo "# CMRI_model rc2 HPC verification — $mode stage"
    echo
    echo "report: \`$report\`  "
    echo "checkout: \`$(git -C "$deploy_root" describe --tags --always 2>/dev/null)\` ($(git -C "$deploy_root" rev-parse HEAD 2>/dev/null))  "
    echo "host: $(hostname)  job: ${SLURM_JOB_ID:-none}"
    echo
    echo "| stage | description | exit | time | log |"
    echo "|---|---|---|---|---|"
    printf '%s\n' "${summary_rows[@]}"
    echo
    echo "A non-zero exit is a failure; a SKIPPED test is not a pass. Nothing was submitted,"
    echo "trained, installed or repaired by this script."
    echo
    echo "## pytest outcome lines"
    for x in "$report"/logs/L*.log; do
        [ -f "$x" ] || continue
        echo "### $(basename "$x")"; echo '```'
        grep -E "^(FAILED|ERROR|SKIPPED|XFAIL|XPASS)|^=+ .*(passed|failed|error|skipped).* =+$" "$x" | head -200
        echo '```'
    done
    for j in "$report"/verifier_*.json; do
        [ -f "$j" ] || continue
        echo "### $(basename "$j")"; echo '```'
        "$PY" -c "import json,sys; d=json.load(open(sys.argv[1]))
for c in d.get('checks', []): print('%-8s %s. %s' % (c.get('status'), c.get('check'), c.get('name')))" "$j" 2>&1
        echo '```'
    done
} > "$report/summary.md"

tar -czf "$report.tar.gz" -C "$(dirname "$report")" "$(basename "$report")" 2>/dev/null
echo
echo "summary : $report/summary.md"
echo "archive : $report.tar.gz"
[ "$any_fail" -eq 0 ] && echo "RESULT  : every stage passed" || echo "RESULT  : at least one stage FAILED"
exit "$any_fail"
