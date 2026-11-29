"""Build and audit grouped raw-X rolling BF16 LM-head code objects."""

import argparse
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory

from .audit import dump_isa
from .build import audit_rolling
from .build_direct_rolling import assemble, memory_only
from .direct_rolling_2d import _BUILD, catalog, render_tiled


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dtk-root", type=Path, default=os.environ.get("DTKROOT") or "/opt/dtk")
    parser.add_argument("--memory-probe", action="store_true")
    args = parser.parse_args()
    dtk = args.dtk_root.resolve()
    _BUILD.mkdir(parents=True, exist_ok=True)
    records = {"compute": {}, "memory_probe": {}}
    with TemporaryDirectory(prefix="raw-2d-", dir=_BUILD) as tmp:
        pending = Path(tmp)
        for route in catalog().values():
            stem = route.stem
            if stem in records["compute"]:
                continue
            prefix = pending / stem
            source = render_tiled(route.config)
            image = assemble(source, prefix, dtk)
            item = audit_rolling(image, prefix, route.config, dtk)
            item["route_names"] = [candidate.name for candidate in catalog().values() if candidate.stem == stem]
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
                f"Audited grouped {stem}: LDS={route.config.lds}, VGPR={route.config.vgprs}",
                flush=True,
            )
        for path in pending.iterdir():
            if path.suffix != ".o":
                path.replace(_BUILD / path.name)
    manifest = _BUILD / "audit.json.tmp"
    manifest.write_text(json.dumps(records, indent=2) + "\n")
    manifest.replace(_BUILD / "audit.json")
    print(f"Built and audited {len(records['compute'])} grouped raw rolling code objects")


if __name__ == "__main__":
    main()
