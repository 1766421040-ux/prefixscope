"""One self-contained display from the exact decision tree and the physical receipts."""
from __future__ import annotations
import argparse
import json
from collect import ROOT, HERE, NAMES
from prefixscope import read_trace
from tiny import solve


def example():
    a, b = [read_trace(ROOT / "examples" / f"{name}.jsonl", 1).coarsen(2)
            for name in ("pta", "ptb")]
    if a != b:
        raise ValueError("coarse observations differ")
    r = solve(a, 1, 6, "1/2", questions=True, show=True, reference=True)
    if r["queries"]["worst_case"] != 4 or r["possible_hit_pages"] != [5,7,8,9]:
        raise ValueError("short-example decision table drifted")
    return r


def write_or_check(path, data, check):
    if check:
        if path.read_bytes() != data:
            raise ValueError(f"stale file: {path.name}")
    else:
        path.write_bytes(data)


def pack(obj):
    return json.dumps(obj, sort_keys=True, separators=(",", ":")).replace("<", r"\u003c")


def render(check=False):
    raw = example()
    write_or_check(HERE/"tiny.json", (json.dumps(raw, indent=2)+"\n").encode(), check)
    report = json.loads((HERE/"results.json").read_text("utf-8"))
    extra = json.loads((HERE/"gap-results.json").read_text("utf-8"))
    report["append"] = extra["rows"]
    if set(report["rows"]) != set(NAMES) or set(report["append"]) != set(NAMES):
        raise ValueError("missing receipts")
    source = (HERE/"viewer.html").read_text("utf-8")
    page = (source.replace("@@TREE@@", pack(raw)).replace("@@REPORT@@", pack(report)))
    write_or_check(ROOT / "reports" / "decisions.html", page.encode(), check)
    print("Verified" if check else "Wrote", len(raw["table"]), "toy patterns and",
          len(report["rows"]), "coarse observations.")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--check", action="store_true")
    render(p.parse_args().check)
