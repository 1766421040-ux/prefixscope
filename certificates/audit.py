"""Audit public data. A normal run re-derives all observable bounds and
interprets the pinned upstream arrays. Use collect.py to rerun the backend.
"""
from __future__ import annotations

import argparse
from collections import Counter
from fractions import Fraction
import json
from pathlib import Path

from collect import HERE, NAMES, SLOTS, PAGE, ROOT, plan, load, observe_file, sha, encode
from decision import analyze

LEVELS = tuple(Fraction(i, 100) for i in range(10, 81, 10))
GAINS = tuple(Fraction(i, 100) for i in (1, 2, 5, 10, 15))
REPORT = HERE / "results.json"
DEFAULT = HERE / "counts"


def rollup(items):
    count = {}
    for key in ("levels", "gain", "gain_from_totals"):
        groups = [panel for row in items for panel in
                  (list(row[key].values()) if key == "levels" else [row[key]])]
        statuses = Counter(t["status"] for g in groups for t in g["targets"].values())
        count[key] = {x: statuses[x] for x in ("guaranteed", "impossible", "both", "open")}
    return count


def audit(names, folder):
    protocol = plan()
    physical = json.loads((ROOT / "reports" / "pool.json").read_text("utf-8"))
    result = {"schema": "prefixscope/physical-certificates-v1",
              "protocol": protocol, "source": "vLLM 0.9.2, serial single-group metadata",
              "capacities": list(SLOTS), "rows": {}}
    for name in names:
        receipt = load(folder, name)
        if receipt["plan"] != protocol:
            raise ValueError("wrong protocol")
        masked = observe_file(name)
        row = analyze(masked, PAGE, SLOTS, LEVELS, GAINS, receipt=receipt)
        row["receipt_sha256"] = sha(encode(receipt))
        if name in NAMES[:4]:
            for cap in SLOTS:
                before = physical["rows"][f"{name}-{cap}"]["hit_tokens"]
                current = row["levels"][str(cap)]
                if [x*PAGE for x in current["bound_pages"]] != [before["lo512"], before["hi512"]]:
                    raise ValueError("original physical bounds changed")
                if any(x["status"] not in ("guaranteed", "impossible", "both", "open")
                       for x in current["targets"].values()):
                    raise ValueError("invalid decision")
        result["rows"][name] = row
        print(name, "levels", [g["witness_pages"] for g in row["levels"].values()],
              "gain", row["gain"]["witness_pages"], flush=True)
    if tuple(names) == NAMES:
        full = list(result["rows"].values())
        result["counts"] = {"qwen": rollup(full[:4]), "mooncake": rollup(full[4:6]),
                            "mooncake_reversed": rollup(full[6:])}
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--folder", type=Path, default=DEFAULT, help="directory of reference arrays")
    p.add_argument("--only", choices=NAMES, nargs="+", default=NAMES)
    p.add_argument("--out", type=Path, help="new output JSON instead of comparison")
    a = p.parse_args()
    result = audit(a.only, a.folder)
    if a.out:
        with a.out.open("x", encoding="utf-8") as f:
            f.write(json.dumps(result, ensure_ascii=False, indent=2) + "\n")
    else:
        saved = json.loads(REPORT.read_text("utf-8"))
        if tuple(a.only) != NAMES:
            saved["rows"] = {n: saved["rows"][n] for n in a.only}
            del saved["counts"]
        if result != saved:
            raise ValueError("decision report does not match the archive")
    if "counts" in result:
        print(json.dumps(result["counts"], indent=2))
    print("OK", len(result["rows"]), "observations")


if __name__ == "__main__":
    main()
