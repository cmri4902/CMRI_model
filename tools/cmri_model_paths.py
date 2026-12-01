#!/usr/bin/env python3
"""CMRI_model: resolve the HPC path contract for a clone.

A clone of this repository holds no data, no checkpoints and no run outputs.
Every script reaches them through `config/cmri_model_paths.yaml`, overridable
per entry by the CMRI_* environment variable that entry names, or wholesale by
`CMRI_MODEL_PATHS=<other yaml>`.

    python tools/cmri_model_paths.py                # print the resolved contract
    python tools/cmri_model_paths.py --check        # + existence / permissions
    python tools/cmri_model_paths.py --shell        # export lines for a shell
    python tools/cmri_model_paths.py --get general_checkpoint

As a library:

    from cmri_model_paths import load
    paths = load()
    ckpt = paths["general_checkpoint"]

Nothing is created and nothing is written. `--check` only reads.
"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

DEFAULT_CONFIG = Path(__file__).resolve().parent.parent / "config" / "cmri_model_paths.yaml"


def _config_path():
    override = os.environ.get("CMRI_MODEL_PATHS")
    return Path(override) if override else DEFAULT_CONFIG


def _load_yaml(path):
    try:
        import yaml
    except ImportError:
        raise SystemExit("ERROR: PyYAML is required to read %s. In heart_gpu it is already "
                         "installed; otherwise pass the values through the CMRI_* environment "
                         "variables instead." % path)
    with open(path, encoding="utf-8") as fh:
        return yaml.safe_load(fh)


def load(config=None):
    """{name: resolved value} for every entry under `paths`, env overrides applied."""
    path = Path(config) if config else _config_path()
    if not path.is_file():
        raise SystemExit("ERROR: path contract not found: %s" % path)
    cfg = _load_yaml(path)
    out = {}
    for name, entry in (cfg.get("paths") or {}).items():
        value = entry.get("value")
        env = entry.get("env")
        if env and os.environ.get(env):
            value = os.environ[env]
        out[name] = value
    return out


def describe(config=None):
    path = Path(config) if config else _config_path()
    cfg = _load_yaml(path)
    rows = []
    for name, entry in (cfg.get("paths") or {}).items():
        env = entry.get("env")
        overridden = bool(env and os.environ.get(env))
        rows.append({
            "name": name,
            "value": os.environ[env] if overridden else entry.get("value"),
            "default": entry.get("value"),
            "env": env,
            "overridden": overridden,
            "access": entry.get("access", "unspecified"),
            "note": entry.get("note"),
        })
    return cfg, rows, path


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=None)
    ap.add_argument("--check", action="store_true",
                    help="report existence, type and writability of every path (read-only)")
    ap.add_argument("--shell", action="store_true", help="print shell export lines")
    ap.add_argument("--get", default=None, metavar="NAME", help="print one resolved value")
    ns = ap.parse_args(argv)

    cfg, rows, path = describe(ns.config)

    if ns.get:
        match = next((r for r in rows if r["name"] == ns.get), None)
        if match is None:
            raise SystemExit("ERROR: no path named %r (have: %s)"
                             % (ns.get, ", ".join(r["name"] for r in rows)))
        print(match["value"])
        return 0

    if ns.shell:
        for r in rows:
            if r["env"]:
                print("export %s=%s" % (r["env"], r["value"]))
        return 0

    print("CMRI_model path contract")
    print("  config  : %s%s" % (path, "  (CMRI_MODEL_PATHS override)"
                                if os.environ.get("CMRI_MODEL_PATHS") else ""))
    print("  project : %s" % cfg.get("project"))
    print("\n  models:")
    for key, m in (cfg.get("models") or {}).items():
        print("    %-8s %-24s run name %s" % (key, m.get("display_name"), m.get("run_name")))
    print("\n  %-32s %-10s %-4s %s" % ("name", "access", "env?", "value"))
    print("  " + "-" * 110)
    for r in rows:
        print("  %-32s %-10s %-4s %s" % (r["name"], r["access"],
                                         "SET" if r["overridden"] else "-", r["value"]))

    rc = 0
    if ns.check:
        print("\n  existence / permission check (read-only):")
        for r in rows:
            value = r["value"]
            if not value:
                print("    %-32s NO VALUE" % r["name"])
                rc = 1
                continue
            exists = os.path.exists(value)
            kind = ("dir" if os.path.isdir(value) else "file") if exists else "-"
            readable = os.access(value, os.R_OK) if exists else False
            writable = os.access(value, os.W_OK) if exists else False
            status = []
            if not exists:
                status.append("MISSING")
            else:
                if not readable:
                    status.append("NOT READABLE")
                if r["access"] == "read-only" and writable:
                    status.append("writable but declared read-only")
                if r["access"] == "read-write" and not writable:
                    status.append("NOT WRITABLE")
            print("    %-32s %-5s %s" % (r["name"], kind, ", ".join(status) or "ok"))
            if "MISSING" in status or "NOT READABLE" in status or "NOT WRITABLE" in status:
                rc = 1
        print("\n  A MISSING path is expected off the HPC: this clone deliberately contains no")
        print("  data, checkpoints or run outputs. Run --check on a CMRI login node.")
    return rc


if __name__ == "__main__":
    sys.exit(main())
