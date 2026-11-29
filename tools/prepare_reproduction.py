"""Copy the public code and optionally the verified aggregates into a fresh worktree."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from shutil import copyfile

from verify_release import ROOT, require, verification


def prepare(destination, with_results):
    verification()
    destination = destination.resolve()
    require(not destination.is_relative_to(ROOT), "Use a worktree outside the publication checkout")
    destination.mkdir(parents=True, exist_ok=True)
    require(not any(destination.iterdir()), "Choose a new or empty destination")

    def place(source, target):
        path = destination / target
        path.parent.mkdir(parents=True, exist_ok=True)
        copyfile(ROOT / source, path)

    scripts = json.loads((ROOT / "protocols/DATA_LOCK.json").read_bytes())["reproduction_layout"]
    for source, target in scripts["code"].items():
        place(source, target)
    if with_results:
        for source, target in scripts["aggregates"].items():
            place(source, target)
    print(f"Prepared {destination} with {'code and audited aggregate tables' if with_results else 'code and protocol receipts'}")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--destination", type=Path, required=True)
    p.add_argument("--with-results", action="store_true")
    a = p.parse_args()
    prepare(a.destination, a.with_results)
