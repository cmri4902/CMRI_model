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
