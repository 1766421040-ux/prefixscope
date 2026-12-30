"""Build an offline explorer. Check exact integer samples and inverse queries."""
from __future__ import annotations

import argparse
from bisect import bisect_left
from collections import Counter
import gzip
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from prefixscope import required_hits
from tools.checkpoints import BLOCK, FIXED, SOURCES
from tools.evaluate import (BAILIAN, CAPS, EXPAND, GOALS, MODEL, MOON, PAGE, POINTS,
                            SIZES, encode, read, restore)

# Include all six capacities in the prespecified grid. Interpolation between
# the plotted points is purely visual; all displayed decisions are exact.
CHART = sorted(set(CAPS + [round(2**(k/4)) for k in range(24,89)]))


def arrays(text):
    """Walk canonical nested JSON one curve at a time to limit peak memory."""
    decode = json.JSONDecoder().raw_decode
    if not text.startswith("{"):
        raise ValueError("unexpected JSON")
    i = 1
    while True:
        name, i = decode(text,i)
        if text[i:i+2] != ":{":
            raise ValueError("unexpected key")
        i += 2
        while True:
            method,i = decode(text,i)
            if text[i] != ":":
                raise ValueError("malformed curve file")
            points,i = decode(text,i+1)
            yield name, method, points
            del points
            if text[i] == "}":
                i += 1
                break
            if text[i] != ",":
                raise ValueError("unexpected curve separator")
            i += 1
        if text[i:] == "}":
            return
        if text[i] != ",":
            raise ValueError("unexpected key separator")
        i += 1


def sample(path, report):
    with gzip.open(path,"rb") as f:
        raw = f.read()
    if hashlib.sha256(raw).hexdigest() != report["curves_sha256"]:
        raise ValueError("full curve digest differs")
    text = raw.decode("ascii")
    del raw
    rows = {r["key"]:r for r in report["rows"]}
    series = {key:{} for key in rows}
    for key,m,points in arrays(text):
        row = rows[key]
        curve = restore(points)
        samples = [PAGE*curve.at(c) for c in CHART]
        item = {"sample":samples,"infinite":PAGE*curve.counts[-1]}
        if m in ("native","high","low"):
            inverse = []
            for g in range(1,101):
                need = required_hits(f"{g}/100",row["tokens"],PAGE)
                minimum = curve.first(need)
                if minimum is not None:
                    if not curve.at(minimum-1) < need <= curve.at(minimum):
                        raise AssertionError((key,m,g,minimum))
                elif curve.counts[-1] >= need:
                    raise AssertionError("reachable target omitted")
                inverse.append(minimum)
            item["first"] = inverse
        series[key][m] = item
        del curve,points
    return {"basis":report["curves_sha256"],"capacities":CHART,"by_key":series}


def verdict(lo,hi,n,t):
    return "yes" if 100*lo >= n*t else "no" if 100*hi < n*t else "unknown"


def page_tokens(value, limit):
    return type(value) is int and 0 <= value <= limit and value % PAGE == 0


def check_samples(row, item):
    """Samples bracket the first capacity. Full curves also test its predecessor."""
    n, key = row["tokens"], row["key"]
    values = {m: v["sample"] + [v["infinite"]] for m, v in item.items()}
    for label, points in values.items():
        if (len(points) != len(CHART)+1 or not all(page_tokens(v,n) for v in points)
                or points != sorted(points)):
            raise ValueError(f"invalid samples: {key}/{label}")
        if label != "drop" and any(not a <= v <= b for a,v,b in
                                   zip(values["low"], points, values["high"])):
            raise ValueError(f"incompatible sample: {key}/{label}")
        if label not in ("low", "high", "native"):
            continue
        inverse = item[label].get("first")
        if not isinstance(inverse, list) or len(inverse) != 100:
            raise ValueError(f"expected 100 inverse targets: {key}/{label}")
        previous = 1
        for t, first in enumerate(inverse, 1):
            if (first is None) != (100*points[-1] < n*t):
                raise ValueError(f"inconsistent reachability: {key}/{label}/{t}")
            if first is None:
                continue
            if type(first) is not int or not previous <= first <= n//PAGE:
                raise ValueError(f"invalid inverse: {key}/{label}/{t}")
            j = bisect_left(CHART, first)
            # points[-1] is the infinite-capacity value if first exceeds the chart.
            if (j and 100*points[j-1] >= n*t) or 100*points[j] < n*t:
                raise ValueError(f"inconsistent inverse: {key}/{label}/{t}")
            previous = first


def check_grid(row, item):
    """Recompute all displayed classification counts from the six hit tables."""
    key, n = row["key"], row["tokens"]
    if [p["capacity"] for p in row["table"]] != CAPS:
        raise ValueError(f"incomplete or reordered capacity table: {key}")
    counts = Counter(requests=row["requests"])
    if "native" in item:
        counts["rank_comparisons"] = item["native"]["infinite"] // PAGE
    for point in row["table"]:
        j = CHART.index(point["capacity"])
        hits = {m:v["sample"][j] for m,v in item.items()}
        if hits != point["hit_tokens"]:
            raise ValueError(f"disagreement with experiment: {key}")
        decisions = [verdict(hits["low"], hits["high"], n, t) for t in GOALS]
        if decisions != point["decisions"]:
            raise ValueError(f"decision table disagrees: {key}")
        counts.update(decisions)
        if "native" in hits:
            for t in GOALS:
                actual = 100*hits["native"] >= n*t
                for label in POINTS:
                    if (100*hits[label] >= n*t) != actual:
                        counts[label + ("_fn" if actual else "_fp")] += 1
    if dict(counts) != row["stats"]:
        raise ValueError(f"incorrect grid statistics: {key}")

    before, after = [row["table"][CAPS.index(c)]["hit_tokens"] for c in EXPAND]
    gains = {m: after[m]-before[m] for m in item if m != "drop"}
    if gains.get("native") != row.get("gain_native_tokens"):
        raise ValueError(f"incorrect native gain: {key}")
    lo, hi = row["gain_outer_tokens"]
    if not (page_tokens(lo,n) and page_tokens(hi,n) and
            all(lo <= gain <= hi for gain in gains.values())):
        raise ValueError(f"invalid gain bounds: {key}")


def infinite_width(item):
    return item["high"]["infinite"] - item["low"]["infinite"]


def check_supplement(rows, curves, extra):
    if (extra["block"] != BLOCK or extra["page"] != PAGE
            or set(extra["plans"]) != set(SOURCES) or set(extra["measurements"]) != set(BAILIAN)):
        raise ValueError("unexpected supplementary design")
    cells = len(CAPS)*len(GOALS)
    for name, plan in extra["plans"].items():
        key = f"{name}-{BLOCK}"
        row, action = rows[key], plan["action"]
        width = infinite_width(curves[key])
        depth = action["checkpoint_tokens"]
        gain = action["guaranteed_reduction_tokens"]
        guarantees = plan["guarantees"]
        if type(depth) is not int or depth <= 0 or depth % PAGE or not depth % BLOCK:
            raise ValueError(f"invalid checkpoint depth: {name}")
        chosen = str(depth // PAGE)
        if (action["original_width_tokens"] != width
                or set(guarantees) != set(map(str, FIXED)) | {chosen}
                or not all(page_tokens(v,width) for v in guarantees.values())
                or gain != guarantees[chosen] or gain != max(guarantees.values())
                or action["worst_remaining_width_tokens"] != width-gain
                or action["finite_capacity_optimality"] is not False
                or not 0 <= action["required_ids"] <= row["requests"]):
            raise ValueError(f"inconsistent checkpoint guarantee: {name}")
        if name not in BAILIAN:
            continue
        measurement = extra["measurements"][name]
        totals = measurement["totals"]
        if (measurement["input_tokens"] != row["tokens"] or measurement["requests"] != row["requests"]
                or set(totals) != {"baseline","uniform256"} | {"q"+k for k in guarantees}):
            raise ValueError(f"incorrect supplement coverage: {name}")
        for method, b in [("baseline", BLOCK), ("uniform256", 256)]:
            data, ref = totals[method], rows[f"{name}-{b}"]
            hits = ref["table"][CAPS.index(8192)]["hit_tokens"]
            if (data["decided"] != cells-ref["stats"].get("unknown",0)
                    or data["hit_tokens_8192"] != [hits["low"],hits["high"]]
                    or data["infinity_width_tokens"] != infinite_width(curves[ref["key"]])):
                raise ValueError(f"supplement and primary replay disagree: {name}/{method}")
        base = totals["baseline"]
        if base["extra_ids"] != 0 or totals["q"+chosen]["extra_ids"] != action["required_ids"]:
            raise ValueError(f"incorrect marker count: {name}")
        native = row["table"][CAPS.index(8192)]["hit_tokens"]["native"]
        left, right = base["hit_tokens_8192"]
        for method, data in totals.items():
            q = method.startswith("q")
            saving = guarantees[method[1:]] if q else 0
            low, high = data["hit_tokens_8192"]
            count, ids = data["decided"], data["extra_ids"]
            if (not page_tokens(data["infinity_width_tokens"],width-saving)
                    or type(count) is not int or not base["decided"] <= count <= cells
                    or type(ids) is not int or ids < 0 or (q and ids > row["requests"])
                    or not (page_tokens(low,right) and page_tokens(high,right)
                            and left <= low <= native <= high)):
                raise ValueError(f"invalid supplementary totals: {name}/{method}")


def check(report, series, extra):
    if (series["basis"] != report["curves_sha256"] or series["capacities"] != CHART
            or report["goals_pct"] != GOALS or report["capacities"] != CAPS
            or report["page"] != PAGE or report["model"] != MODEL
            or report["expansion"] != list(EXPAND)):
        raise ValueError("unexpected study design")
    rows = {r["key"]:r for r in report["rows"]}
    expected = {f"{name}-{b}" for name in BAILIAN for b in SIZES} | {f"{name}-{BLOCK}" for name in MOON}
    if (len(rows) != len(report["rows"]) or set(rows) != expected
            or set(series["by_key"]) != expected or set(report["predictions"]) != expected):
        raise ValueError("unexpected datasets")
    for key,item in series["by_key"].items():
        row = rows[key]
        name, block = key.rsplit("-",1)
        labels = set(POINTS) | ({"native"} if name in BAILIAN else set())
        if row["block"] != int(block) or set(item) != labels:
            raise ValueError(f"different block or baseline set: {key}")
        if ("native" in item) != ("gain_native_tokens" in row):
            raise ValueError(f"unexpected native reference: {key}")
        check_samples(row, item)
        check_grid(row, item)
    for name in BAILIAN:
        for b, bb in zip(SIZES,SIZES[1:]):
            x, y = [series["by_key"][name+"-"+str(z)] for z in (b,bb)]
            if x["native"] != y["native"]:
                raise ValueError("native curve changed")
            for ix,c in enumerate(CHART):
                if (x["low"]["sample"][ix] < y["low"]["sample"][ix] or
                        x["high"]["sample"][ix] > y["high"]["sample"][ix]):
                    raise ValueError(f"interval not nested: {name}, {b}, {c}")
    check_supplement(rows, series["by_key"], extra)


def statistics(report):
    rows = {r["key"]:r for r in report["rows"] if "gain_native_tokens" in r}
    aggregate = {str(b):dict(sum((Counter(r["stats"]) for r in rows.values() if r["block"]==b),
                                 Counter())) for b in SIZES}
    by_cut = Counter()
    for name in BAILIAN:
        for i in range(len(CAPS)):
            for j in range(len(GOALS)):
                valid = [b for b in SIZES if
                         rows[f"{name}-{b}"]["table"][i]["decisions"][j]!="unknown"]
                by_cut[str(max(valid,default=16))] += 1
    overall = sum(map(Counter,aggregate.values()),Counter())
    return dict(aggregate=aggregate, overall=dict(overall), coarsest=dict(by_cut))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--curves",type=Path,help="curves.json.gz produced by evaluate.py")
    p.add_argument("--out",type=Path,default=ROOT/"reports")
    p.add_argument("--check",action="store_true")
    args = p.parse_args()
    reference = ROOT/"reports"
    report,extra = read(reference/"results.json"), read(reference/"checkpoints.json")
    series = sample(args.curves,report) if args.curves else read(reference/"series.json")
    check(report,series,extra)
    stats = statistics(report)
    payload = dict(summary=stats,results=report,extra=extra,series=series)
    parts = (ROOT/"tools/explorer.html").read_text(encoding="utf-8").split("__JSON_DATA__")
    if len(parts)!=2:
        raise ValueError("template must contain one data slot")
    page = encode(payload).replace("<",r"\u003c").join(parts).encode("utf-8")
    files = {"series.json":(encode(series)+"\n").encode(), "explorer.html":page,
             "summary.json":(encode(stats)+"\n").encode()}
    if not args.check:
        args.out.mkdir(exist_ok=True,parents=True)
    for name, data in files.items():
        out = args.out/name
        if args.check:
            if out.read_bytes()!=data:
                raise ValueError(f"changed report {name}")
        else:
            out.write_bytes(data)
    print("verified" if args.check else "exported",len(series["by_key"]),"settings",stats["overall"])


if __name__ == "__main__":
    main()
