"""Report additional paired examples without replacing the first two streams."""
from __future__ import annotations
import argparse
from fractions import Fraction
from copy import deepcopy
import json
from pathlib import Path

from collect import HERE, NAMES, PAGE, SLOTS, load, observe_file, sha, encode
from decision import bands, checked_array, panel
from gap import gap_tape, gap_plan
from audit import GAINS, LEVELS, REPORT, rollup

EXTRA = HERE / "gap-results.json"


def combine(obs, row, data):
    fine, stats = gap_tape(obs, PAGE, SLOTS)
    if (data["plan"] != gap_plan() or data["path"] != sha(fine.canonical_bytes())
            or data["observation"] != sha(obs.canonical_bytes()) or data["stats"] != stats
            or row["observation_sha256"] != data["observation"]
            or set(data["hits"]) != set(map(str, SLOTS))):
        raise ValueError("input, protocol, or synthetic path changed")
    limits = bands(obs, PAGE, SLOTS)
    streams = []
    out = deepcopy(row)
    out["path_sha256"].append(data["path"])
    out["gap_receipt_sha256"] = sha(encode(data))
    out["gap_stats"] = stats
    out["constructions"] = ["split_early", "share_31", "reuse_after_gap"]
    del out["shares"]
    for cap, (lo,hi) in zip(SLOTS,limits):
        now = checked_array(data["hits"][str(cap)],len(obs.rows))
        if any(not a <= x <= b for a,x,b in zip(lo,now,hi,strict=True)):
            raise ValueError("out of bounds")
        streams.append(now)
        old = row["levels"][str(cap)]
        if old["bound_pages"] != [sum(lo),sum(hi)]:
            raise ValueError("range changed")
        out["levels"][str(cap)] = panel(old["bound_pages"],old["witness_pages"]+[sum(now)],
                                         LEVELS,obs.tokens,PAGE)
    delta = sum(streams[1])-sum(streams[0])
    if any(not 0 <= y-x <= SLOTS[1]-SLOTS[0] for x,y in zip(*streams,strict=True)):
        raise ValueError("invalid paired expansion")
    changed = []
    for key in ("gain", "gain_from_totals"):
        old = row[key]
        out[key] = panel(old["bound_pages"],old["witness_pages"]+[delta],GAINS,obs.tokens,PAGE)
        for t,v in out[key]["targets"].items():
            earlier = old["targets"][t]["status"]
            if v["status"] != earlier:
                if (earlier,v["status"]) != ("open","both"):
                    raise ValueError("an earlier certificate must not change")
                if key == "gain":
                    changed.append(t)
    out["new_gain_witnesses"] = changed
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--folder",type=Path,default=HERE/"gap-counts")
    p.add_argument("--out",type=Path,help="write to a new file instead of comparing")
    p.add_argument("--only",nargs="+",choices=NAMES,default=NAMES)
    a = p.parse_args()
    first = json.loads(REPORT.read_text("utf-8"))
    joined = {"schema":"prefixscope/physical-certificates-v2", "plan":gap_plan(),
              "base":sha(encode(first)), "capacities":list(SLOTS), "rows":{}}
    for name in a.only:
        obs, data = observe_file(name), load(a.folder,name)
        row = combine(obs,first["rows"][name],data)
        joined["rows"][name] = row
        print(name, "paired pages", row["gain"]["witness_pages"], "newly opposed targets",
              [int(100*Fraction(k)) for k in row["new_gain_witnesses"]], flush=True)
    if tuple(a.only) == NAMES:
        full = [joined["rows"][name] for name in NAMES]
        joined["counts"] = {"qwen":rollup(full[:4]),"mooncake":rollup(full[4:6]),
                            "mooncake_reversed":rollup(full[6:])}
    if a.out:
        with a.out.open("x",encoding="utf-8") as f:
            f.write(json.dumps(joined,ensure_ascii=False,indent=2)+"\n")
    else:
        expected = json.loads(EXTRA.read_text("utf-8"))
        if tuple(a.only) != NAMES:
            expected["rows"] = {n:expected["rows"][n] for n in a.only}
            del expected["counts"]
        if joined != expected:
            raise ValueError("gap report differs")
    if "counts" in joined:
        print(json.dumps(joined["counts"],indent=2))
    print("OK",len(joined["rows"]),"augmented receipts")


if __name__ == "__main__":
    main()
