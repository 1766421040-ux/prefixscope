"""Deterministic protocol. Separate blinded predictions from fine validation.

The compressed tape files are sufficient; network and model weights unnecessary.
"""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from prefixscope import Curve, Tape, dominates, gain_bounds, hit_pages, ranks

PAGE = 16
SIZES = [32, 64, 128, 256, 512]
CAPS = [1024, 4096, 8192, 16384, 65536, 262144]
GOALS = list(range(10, 81, 10))
BAILIAN = ["thinking", "traceA", "traceB", "coder"]
MOON = ["conversation", "conversation-reverse", "toolagent", "toolagent-reverse"]
POINTS = ["low", "high", "mid", "drop"]
MODEL = "serial MRU prompt prefix, complete pages, shallow first"
EXPAND = (8192, 16384)


def encode(obj):
    return json.dumps(obj, ensure_ascii=True, sort_keys=True, separators=(",", ":"))


def fingerprint(tape):
    return hashlib.sha256(tape.canonical_bytes()).hexdigest()


def sha(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for b in iter(lambda: f.read(1 << 18), b""):
            h.update(b)
    return h.hexdigest()


def save(path, obj):
    path.write_bytes((encode(obj)+"\n").encode("ascii"))


def read(path):
    return json.loads(path.read_text("utf-8"))


def separate_outputs(work, expected):
    """Keep a rerun from replacing the reference before the comparison."""
    directories = [work / name for name in ("reports", "frozen", "masked")]
    if (ROOT / "reports").resolve() in [p.resolve() for p in directories]:
        raise ValueError("use a separate scratch directory, not the project root")
    if expected is None:
        return
    if not expected.is_file():
        raise ValueError("reference file does not exist")
    targets = [work / "reports" / filename for filename in
               ("results.json", "bindings.json", "curves.json.gz",
                "checkpoints.json", "checkpoint-plans.json")]
    for source in (expected, expected.with_name("bindings.json")):
        if any(path.resolve() in source.resolve().parents for path in directories):
            raise ValueError("keep reference reports outside the scratch output directories")
        if source.exists() and any(p.exists() and p.samefile(source) for p in targets):
            raise ValueError("the reference and scratch output refer to the same file")


def check_binding(folder, key, source, masked):
    binding = folder / (key + ".bind")
    if sha(binding) != read(folder / "bindings.json")[key]:
        raise ValueError(f"changed binding: {key}")
    if read(binding) != {"source": source, "masked": masked}:
        raise ValueError(f"input mismatch: {key}")


def mask(data, out, name):
    src = Tape.load(data / (name+".pst.gz"))
    source = fingerprint(src)
    for size in SIZES if name in BAILIAN else (512,):
        key = f"{name}-{size}"
        hidden = src.coarsen(size)
        hidden.export(out / f"{key}.pst.gz")
        save(out / f"{key}.bind", {"source": source, "masked": fingerprint(hidden)})


def save_bands(path, stream):
    with path.open("w", encoding="ascii", newline="\n") as f:
        for row in stream:
            f.write(encode(row)+"\n")
            yield row


def read_bands(path):
    with path.open(encoding="ascii") as f:
        for line in f:
            yield json.loads(line)


def lock_predictions(mask_dir, frozen_dir, key):
    """Does not read the native-resolution tapes or the true curves."""
    tape = Tape.load(mask_dir / f"{key}.pst.gz")
    binding = read(mask_dir / f"{key}.bind")
    if binding["masked"] != fingerprint(tape):
        raise ValueError(f"masked tape changed: {key}")
    # Opaque source identifier is carried for the check stage only.
    save(frozen_dir / f"{key}.bind", binding)
    g = tape.block // PAGE
    curves, digests = {}, {}
    for label, share in [("low", 0), ("high", g-1), ("mid", g//2), ("drop", 0)]:
        # Keep lost residual data in the common denominator for 'drop'.
        resolved = tape.resolve(PAGE, share, drop_tail=(label == "drop"))
        stream = ranks(resolved)
        if label in ("low", "high"):
            file = frozen_dir / f"{key}-{label}.jsonl"
            stream = save_bands(file, stream)
        curves[label] = Curve.build(stream).to_rows()
        if label in ("low", "high"):
            digests[label] = sha(file)
    info = dict(name=key, n=len(tape.rows), tokens=tape.tokens, block=tape.block,
                curves=curves, ranks=digests)
    save(frozen_dir / f"{key}.json", info)


def seal(folder, keys):
    save(folder / "seal.json", {k: sha(folder / f"{k}.json") for k in keys})
    save(folder / "bindings.json", {k: sha(folder / f"{k}.bind") for k in keys})


def frozen(folder, key):
    path = folder / f"{key}.json"
    if sha(path) != read(folder / "seal.json")[key]:
        raise ValueError(f"changed prediction: {key}")
    item = read(path)
    for mode, value in item["ranks"].items():
        if sha(folder / f"{key}-{mode}.jsonl") != value:
            raise ValueError(f"changed row witness: {key} / {mode}")
    return item


def restore(rows):
    return Curve(*zip(*rows))


def grade(data, frozen_dir, name):
    truth = None
    tape = Tape.load(data / f"{name}.pst.gz")
    source = fingerprint(tape)
    if name in BAILIAN:
        truth = list(ranks(tape))
        ref = Curve.build(truth)
        if ref != Curve.build(ranks(tape.coarsen(PAGE).resolve(PAGE, 0))):
            raise ValueError(f"native identity failed: {name}")
    results = []
    for b in SIZES if truth is not None else (512,):
        key = name + "-" + str(b)
        check_binding(frozen_dir, key, source, fingerprint(tape.coarsen(b)))
        item = frozen(frozen_dir, key)
        curves = {k: restore(v) for k, v in item["curves"].items()}
        if truth is not None:
            if item["tokens"] != tape.tokens or item["n"] != len(truth):
                raise ValueError("denominator or sample set changed")
            curves["native"] = ref
        cmp = Counter()
        certain = possible = 0
        for j, (l, h) in enumerate(zip(read_bands(frozen_dir / f"{key}-low.jsonl"),
                                       read_bands(frozen_dir / f"{key}-high.jsonl"))):
            if not dominates(h, l):
                raise AssertionError(f"inverted bounds: {key}, row {j}")
            cmp["requests"] += 1
            a, z = gain_bounds(l, h, *EXPAND)
            certain += a
            possible += z
            if truth is not None:
                if not (dominates(h, truth[j]) and dominates(truth[j], l)):
                    raise AssertionError(f"out of band: {key}, row {j}")
                gain = hit_pages(truth[j], EXPAND[1]) - hit_pages(truth[j], EXPAND[0])
                if not a <= gain <= z:
                    raise AssertionError(f"bad marginal: {key}, row {j}")
                cmp["rank_comparisons"] += sum(end-start+1 for start, end in truth[j])
        if cmp["requests"] != item["n"]:
            raise ValueError(f"missing row: {key}")
        total = item["tokens"]
        rows = []
        for c in CAPS:
            levels = {method: curve.at(c)*PAGE for method,curve in curves.items()}
            if not levels["low"] <= levels["mid"] <= levels["high"]:
                raise AssertionError("intermediate path not enclosed")
            cases = []
            for goal in GOALS:
                passed = {m: n*100 >= goal*total for m,n in levels.items()}
                decision = "yes" if passed["low"] else "no" if not passed["high"] else "unknown"
                cases.append(decision)
                cmp[decision] += 1
                if truth is not None:
                    if decision != "unknown" and (decision == "yes") != passed["native"]:
                        raise AssertionError("incorrect decision")
                    for m in POINTS:
                        if passed[m] != passed["native"]:
                            cmp[m+("_fp" if passed[m] else "_fn")] += 1
            rows.append(dict(capacity=c, hit_tokens=levels, decisions=cases))
        result = dict(key=key, requests=item["n"], tokens=total, block=b, table=rows,
                      stats=dict(cmp), gain_outer_tokens=[certain*PAGE, possible*PAGE])
        if truth is not None:
            result["gain_native_tokens"] = (ref.at(EXPAND[1])-ref.at(EXPAND[0]))*PAGE
        # Save exact piecewise curves separately, using compressed run summaries.
        yield result, {k: v.to_rows() for k,v in curves.items()}


def collect(data, root, names, result):
    import gzip
    result.mkdir(parents=True, exist_ok=True)
    metas, detail = [], {}
    for name in names:
        for record, curves in grade(data, root / "frozen", name):
            metas.append(record)
            detail[record["key"]] = curves
        print("verified", name, flush=True)
    report = dict(schema="prefixscope/evaluation-v1", model=MODEL, page=PAGE,
                  capacities=CAPS, goals_pct=GOALS, expansion=EXPAND, rows=metas,
                  predictions=read(root/"frozen"/"seal.json"),
                  curves_sha256=hashlib.sha256(encode(detail).encode()).hexdigest())
    save(result / "results.json", report)
    save(result / "bindings.json", read(root/"frozen"/"bindings.json"))
    # Hash uncompressed canonical JSON; zlib versions need not match.
    with (result/"curves.json.gz").open("wb") as f:
        with gzip.GzipFile(filename="", fileobj=f, mode="wb", mtime=0) as g:
            g.write(encode(detail).encode())
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work", type=Path, required=True, help="scratch output directory")
    parser.add_argument("--data", type=Path, default=ROOT / "data")
    parser.add_argument("--only", nargs="+", choices=BAILIAN + MOON)
    parser.add_argument("--stage", choices=["all","mask","predict","check"], default="all")
    parser.add_argument("--compare", type=Path, help="expected results.json, optionally subset by --only")
    opts = parser.parse_args()
    try:
        separate_outputs(opts.work, opts.compare)
    except ValueError as error:
        parser.error(str(error))
    names = opts.only or (BAILIAN + MOON)
    if len(names) != len(set(names)):
        parser.error("duplicate dataset")
    masks, outputs = opts.work / "masked", opts.work / "frozen"
    if opts.stage in ("mask", "all"):
        masks.mkdir(parents=True, exist_ok=True)
        for name in names:
            mask(opts.data, masks, name)
            print("masked", name, flush=True)
    if opts.stage in ("predict", "all"):
        outputs.mkdir(parents=True, exist_ok=True)
        keys = []
        for name in names:
            for b in SIZES if name in BAILIAN else (512,):
                key = f"{name}-{b}"
                keys.append(key)
                lock_predictions(masks, outputs, key)
                print("predicted", key, flush=True)
        seal(outputs, keys)
        print("all predictions sealed", sha(outputs/"seal.json"), flush=True)
    if opts.stage in ("check","all"):
        actual = collect(opts.data, opts.work, names, opts.work/"reports")
        if opts.compare:
            expected = read(opts.compare)
            bindings = opts.compare.with_name("bindings.json")
            if bindings.exists():
                known = read(bindings)
                for key, value in read(outputs/"bindings.json").items():
                    if known[key] != value:
                        raise AssertionError(f"input fingerprint changed: {key}")
            rows = {r["key"]:r for r in expected["rows"]}
            for row in actual["rows"]:
                key = row["key"]
                if row != rows[key] or actual["predictions"][key] != expected["predictions"][key]:
                    raise AssertionError(f"changed result: {key}")
            if not opts.only and encode(actual) != encode(expected):
                raise AssertionError("the full report changed")
            print("matched",len(actual["rows"]),"experiments")


if __name__ == "__main__":
    main()
