"""Regenerate the small, implementation-independent envelope evidence."""
import argparse
import json
from pathlib import Path

if __package__:
    from . import oracle
else:
    import oracle


def _cases():
    # (name, group width, ordered intervening trace, two capacities)
    return [
        ("same_gain_at_both_ends_but_larger_inside", 2, ((0,0),(1,0),(0,1)), (2,3)),
        ("same_gain_at_both_ends_but_smaller_inside", 2, ((0,0,0,0),(0,1),(0,0,1,0)), (3,4)),
        ("outer_upper_slack", 2, ((0,0),(1,0)), (1,2)),
        ("outer_both_slack", 2, ((0,0),(1,0),(0,0)), (1,3)),
        ("outer_both_slack_with_tail", 2, ((0,0),(0,),(0,0)), (1,2)),
        ("tail_cannot_be_dropped", 2, ((0,0),(0,1,0),(0,0)), (3,4)),
        ("denominator_changes_with_completion", 2, ((0,0,0,0),(0,0,1,0)), (2,8)),
    ]


def witnesses():
    for name, g, trace, capacities in _cases():
        obs = oracle.observe(trace, g)
        band = dict(oracle.by_lengths(tuple(map(len, trace)), g))[obs]
        def record(t):
            hit = [oracle.replay(t, i) for i in capacities]
            return {"trace": t, "by_request": hit, "total": [sum(v) for v in hit]}
        row = {"id": name, "g": g, "observation": obs, "classes": band.cardinality,
               "capacities": capacities, "low": record(band.low_witness),
               "high": record(band.high_witness), "example": record(trace)}
        a,b = capacities
        row["outer_gain"] = oracle.outer(band,a,b)
        row["true_gains"] = sorted({sum(oracle.replay(t,b))-sum(oracle.replay(t,a))
                                    for t in oracle.fine_traces(map(len,trace))
                                    if oracle.observe(t,g) == obs})
        if name == "tail_cannot_be_dropped":
            row["invalid_truncation"] = record(tuple(path[:(len(path)//g)*g] for path in trace))
        yield row


def report():
    grid = [(3,4,g) for g in (1,2,3,4)] + [(4,3,g) for g in (2,3)]
    results = [oracle.validate(n=n, max_depth=d, g=g) for n,d,g in grid]
    return {"scope": "Serial, full-page, cold start. No measurements of latency.",
            "grid": results,
            "gain_grid": [oracle.validate_gains(n=n,max_depth=d,g=g)
                          for n,d,g in grid if g>1],
            "witnesses": list(witnesses())}


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--check", type=Path, help="Verify a saved JSON report")
    args = p.parse_args()
    result = json.dumps(report(), ensure_ascii=False, indent=2)
    if args.check:
        if json.loads(result) != json.loads(args.check.read_text(encoding="utf-8")):
            raise SystemExit("Oracle evidence differs")
        print("Oracle evidence matches")
    else:
        print(result)
