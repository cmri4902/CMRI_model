#!/bin/bash
# =============================================================================
# CMRI_model — checkout resolution for scripts that Slurm may spool
#
# THE PROBLEM
#
#   sbatch does not execute the file you hand it. It copies the script into the
#   Slurm spool directory and runs that copy, so inside the job
#
#       "$(dirname "${BASH_SOURCE[0]}")"
#
#   is something like /var/spool/slurmd/job01234/slurm_script -- NOT the
#   checkout. Every sibling file resolved that way is missing, and the script
#   dies with "engine script not found" (exit 1) after the allocation has
#   already been granted.
#
# THE RESOLUTION, in precedence order
#
#   1. CMRI_MODEL_REPO   explicit override, validated (never trusted blindly)
#   2. HEART_REPO        the historical variable, validated the same way
#   3. scontrol Command= the path that was SUBMITTED, which Slurm records
#   4. BASH_SOURCE[0]    correct whenever the script is run directly
#
#   Every candidate must satisfy cmri_is_checkout() before it is accepted, and
#   a candidate that does not is skipped rather than used -- so a stale
#   HEART_REPO in a terminal cannot silently redirect a job to another tree.
#   If an explicitly SET override is invalid, that is an error, not a fallback:
#   an operator who names a tree is entitled to a failure rather than a
#   different tree.
#
# This mirrors heart_find_repo() in scripts/heart_lib.sh, the historical
# engine's Slurm-aware resolver, deliberately: same scontrol parse, same
# "validate before accepting" rule. It exists separately only because the
# wrappers must locate a checkout BEFORE they can source anything from it.
#
# Sets, on success:
#   CMRI_REPO_ROOT       absolute path of the heart-molecular-pretraining tree
#   CMRI_SCRIPTS_DIR     $CMRI_REPO_ROOT/model/pretrain/scripts
#   CMRI_CHECKOUT_SELF   best-known path of the calling script in that tree
#   CMRI_CHECKOUT_SOURCE one-line human-readable provenance, for logs
# =============================================================================

# A checkout is identified by structure, not by name: these four must all be
# present. Checking only "model/unimol" would accept the Uni-Core third_party
# tree or a half-copied directory.
cmri_is_checkout() {
    [ -n "${1:-}" ] || return 1
    [ -d "$1/model/unimol" ] || return 1
    [ -d "$1/model/pretrain/scripts" ] || return 1
    [ -d "$1/model/pretrain/tools" ] || return 1
    [ -f "$1/model/pretrain/scripts/heart_lib.sh" ] || return 1
    return 0
}

# Climb from .../model/pretrain/scripts/x.sh to the checkout root.
cmri_checkout_from_script() {
    local p="${1:-}" d
    [ -n "$p" ] || return 1
    d="$(cd "$(dirname "$p")/../../.." 2>/dev/null && pwd)" || return 1
    cmri_is_checkout "$d" || return 1
    printf '%s' "$d"
}

# The path that was submitted to sbatch, as Slurm recorded it. Empty when not
# under Slurm, when scontrol is unavailable, or when the record is unusable.
cmri_submitted_script() {
    local cmd
    [ -n "${SLURM_JOB_ID:-}" ] || return 1
    command -v scontrol >/dev/null 2>&1 || return 1
    cmd="$(scontrol show job "$SLURM_JOB_ID" 2>/dev/null | sed -n 's/^ *Command=//p' | head -1)"
    # scontrol prints "Command=/path/script.sh arg1 arg2"; keep the path.
    cmd="${cmd%% *}"
    [ -n "$cmd" ] && [ -f "$cmd" ] || return 1
    printf '%s' "$cmd"
}

cmri_resolve_checkout() {
    local fallback="${1:-${BASH_SOURCE[0]}}" root="" submitted="" src=""

    # 1 + 2. Explicit overrides. SET-but-invalid is fatal: see the header.
    local var val
    for var in CMRI_MODEL_REPO HEART_REPO; do
        eval "val=\${$var:-}"
        if [ -n "$val" ]; then
            if cmri_is_checkout "$val"; then
                root="$(cd "$val" && pwd)"
                src="explicit $var=$root"
                break
            fi
            echo "ERROR: $var=$val is not a CMRI_model checkout (no model/unimol + model/pretrain/{scripts,tools})" >&2
            return 1
        fi
    done

    # 3. The submitted path, which survives spooling.
    if [ -z "$root" ] && submitted="$(cmri_submitted_script)"; then
        if root="$(cmri_checkout_from_script "$submitted")"; then
            src="scontrol Command= of job ${SLURM_JOB_ID} ($submitted)"
        else
            root=""
        fi
    fi

    # 4. This file's own location: right whenever nothing spooled it.
    if [ -z "$root" ]; then
        if root="$(cmri_checkout_from_script "$fallback")"; then
            src="script path $fallback"
        else
            root=""
        fi
    fi

    if [ -z "$root" ]; then
        echo "ERROR: cannot locate the CMRI_model checkout." >&2
        echo "       script path    : $fallback" >&2
        echo "       SLURM_JOB_ID   : ${SLURM_JOB_ID:-<none>}" >&2
        echo "       scontrol Command=: ${submitted:-<unavailable>}" >&2
        echo "       Under Slurm the running script is a SPOOLED COPY, so its own" >&2
        echo "       directory is not the checkout. Set CMRI_MODEL_REPO to the" >&2
        echo "       heart-molecular-pretraining directory and resubmit." >&2
        return 1
    fi

    CMRI_REPO_ROOT="$root"
    CMRI_SCRIPTS_DIR="$root/model/pretrain/scripts"
    CMRI_CHECKOUT_SOURCE="$src"
    # Best-known path of the caller inside the resolved tree.
    local base
    base="$(basename "$fallback")"
    if [ -f "$CMRI_SCRIPTS_DIR/$base" ]; then
        CMRI_CHECKOUT_SELF="$CMRI_SCRIPTS_DIR/$base"
    else
        CMRI_CHECKOUT_SELF="$fallback"
    fi
    export CMRI_REPO_ROOT CMRI_SCRIPTS_DIR CMRI_CHECKOUT_SELF CMRI_CHECKOUT_SOURCE
    return 0
}

# Resolve a sibling script, with a clear error naming the resolution used.
cmri_sibling() {
    local name="${1:?cmri_sibling needs a file name}" p
    [ -n "${CMRI_SCRIPTS_DIR:-}" ] || { echo "ERROR: cmri_resolve_checkout was not called" >&2; return 1; }
    p="$CMRI_SCRIPTS_DIR/$name"
    [ -f "$p" ] || {
        echo "ERROR: $name not found at $p" >&2
        echo "       checkout resolved from: ${CMRI_CHECKOUT_SOURCE:-<unknown>}" >&2
        return 1
    }
    printf '%s' "$p"
}

# `bash cmri_checkout.sh --print` reports what it resolved; used by the tests
# and useful when diagnosing a job that failed to find its own tree.
if [ "${BASH_SOURCE[0]}" = "${0}" ] && [ "${1:-}" = "--print" ]; then
    cmri_resolve_checkout "${BASH_SOURCE[0]}" || exit 1
    echo "CMRI_REPO_ROOT=$CMRI_REPO_ROOT"
    echo "CMRI_SCRIPTS_DIR=$CMRI_SCRIPTS_DIR"
    echo "CMRI_CHECKOUT_SELF=$CMRI_CHECKOUT_SELF"
    echo "CMRI_CHECKOUT_SOURCE=$CMRI_CHECKOUT_SOURCE"
fi
