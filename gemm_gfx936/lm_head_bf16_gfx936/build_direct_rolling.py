"""Build and audit raw-X rolling BF16 LM-head code objects."""

import argparse
import json
import os
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

from .audit import dtk_tool, dump_isa
from .build import audit_rolling
from .direct_rolling import _BUILD, catalog
from .kernels.rolling_asm import render


def assemble(source, prefix, dtk):
    asm, obj, image = (prefix.with_suffix(ext) for ext in (".s", ".o", ".hsaco"))
    asm.write_text(source)
    subprocess.run([
        dtk_tool(dtk, "llvm-mc"),
        "--save-temp-labels", "-triple=amdgcn-amd-amdhsa",
        "-mcpu=gfx936", "-mattr=+sramecc", "-filetype=obj",
        str(asm), "-o", str(obj),
    ], check=True)
    subprocess.run([
        dtk_tool(dtk, "ld.lld"), "-shared", str(obj), "-o", str(image),
    ], check=True)
    return image


def memory_only(source):
    result = []
    removed = 0
    for line in source.splitlines():
        if line.lstrip().startswith("v_mmac_f32_16x16x16_bf16 "):
            removed += 1
        else:
            result.append(line)
    if not removed:
        raise RuntimeError("Raw rolling source does not contain BF16 MMAC")
    return "\n".join(result) + "\n", removed


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dtk-root", type=Path, default=os.environ.get("DTKROOT") or "/opt/dtk")
    parser.add_argument("--memory-probe", action="store_true")
    args = parser.parse_args()
    dtk = args.dtk_root.resolve()

    _BUILD.mkdir(parents=True, exist_ok=True)
    records = {"compute": {}, "memory_probe": {}}
    with TemporaryDirectory(prefix="raw-", dir=_BUILD) as tmp:
        pending = Path(tmp)
        for candidate in catalog().values():
            stem = candidate.stem
            if stem in records["compute"]:
                continue
            prefix = pending / stem
            source = render(candidate.config)
            image = assemble(source, prefix, dtk)
            item = audit_rolling(image, prefix, candidate.config, dtk)
            item["route_names"] = [row.name for row in catalog().values() if row.stem == stem]
            records["compute"][stem] = item
            if args.memory_probe:
                probe, removed = memory_only(source)
                probe_prefix = pending / f"{stem}-memory"
                probe_image = assemble(probe, probe_prefix, dtk)
                probe_item = dump_isa(probe_image, "rolling_mmac", probe_prefix, dtk)
                if probe_item["resources"] != item["resources"]:
                    raise RuntimeError(f"Memory probe resources changed for {stem}")
                probe_item["removed_mmac_instructions"] = removed
                records["memory_probe"][stem] = probe_item
            print(
                f"Audited {stem}: LDS={candidate.config.lds}, "
                f"VGPR={candidate.config.vgprs}, xt={candidate.config.xt}",
                flush=True,
            )
        for path in pending.iterdir():
            if path.suffix != ".o":
                path.replace(_BUILD / path.name)
    manifest = _BUILD / "audit.json.tmp"
    manifest.write_text(json.dumps(records, indent=2) + "\n")
    manifest.replace(_BUILD / "audit.json")
    print(f"Built and audited {len(records['compute'])} raw rolling code objects", flush=True)


if __name__ == "__main__":
    main()
