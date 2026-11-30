#!/usr/bin/env python3
"""Reconstruct the isolated gfx936 benchmarks from the archived plugin sources."""

import argparse
from pathlib import Path
import shutil
import subprocess
import tempfile


ROOT = Path(__file__).resolve().parent
PLUGIN = ROOT.parents[1] / "plugin/source/hcu_sglang/layers/attention/linear"
PATCHES = ROOT / "patches"
HARNESS = ROOT / "harness"


def copy_plugin(path):
    (path / "csrc").mkdir(parents=True)
    (path / "__init__.py").touch()
    for name in ("gdn_log4_front.py", "gdn_log4_native.py", "csrc/gdn_log4.hip"):
        shutil.copyfile(PLUGIN / name, path / name)


def apply_patch(directory, name):
    subprocess.run(
        ["patch", "--batch", "--forward", "-p1", "-i", str(PATCHES / name)],
        cwd=directory,
        check=True,
    )


def prepare(out):
    qk = out / "qk-prenorm"
    decay = out / "decay-prenorm"
    cta = out / "cta-triton"

    copy_plugin(qk / "baseline")
    shutil.copytree(qk / "baseline", qk / "candidate")
    apply_patch(qk / "candidate", "0001-qk-prenorm.patch")
    shutil.copyfile(HARNESS / "bench_qk.py", qk / "bench.py")

    shutil.copytree(qk / "candidate", decay / "baseline")
    shutil.copytree(decay / "baseline", decay / "candidate")
    apply_patch(decay / "candidate", "0002-decay-prenorm.patch")
    shutil.copyfile(HARNESS / "bench_decay.py", decay / "bench.py")

    shutil.copytree(decay / "candidate", cta / "hip16")
    shutil.copytree(cta / "hip16", cta / "hip32")
    apply_patch(cta / "hip32", "0003-hip32.patch")
    for name in (
        "bench.py", "bench_hip.py", "triton_update.py", "triton_gluon.py",
        "tune.py", "probe_perf.py", "rank_triton.py", "summarize_all.py", "parse_pmc.py",
    ):
        shutil.copyfile(HARNESS / name, cta / name)

    for experiment in (qk, decay, cta):
        (experiment / "results").mkdir()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True, help="New workspace directory")
    args = parser.parse_args()
    target = args.out.resolve()
    if target.exists():
        parser.error(f"output directory already exists: {target}")
    target.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".verify4-", dir=target.parent) as temp:
        staged = Path(temp) / "workspace"
        prepare(staged)
        staged.rename(target)
    print(target)


if __name__ == "__main__":
    main()
