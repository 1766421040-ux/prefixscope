# PrefixScope · Can a coarse trace justify a larger KV cache?

[简体中文](README.md) · **English** · [Five-request example](#how-more-sharing-can-cost-a-hit) · [Proofs](docs/method.md) · [Data sources](data/NOTICE.md)

**[Test a cache upgrade (Chinese demo)](https://1766421040-ux.github.io/1766421040-ux/replay/prefixscope.html)** · [All projects](https://1766421040-ux.github.io/1766421040-ux/?lang=en#projects)

**Would doubling the cache from 8,192 to 16,384 slots raise the fraction of reusable input tokens by five percentage points?** Keep only one prefix ID per 512 tokens in the 172,800 public requests of Qwen-Bailian Trace B, and the answer becomes unknowable from that log. A cache page spans 16 tokens. The log hides where two prefixes diverge inside each block.

PrefixScope bounds the gain for each request. When the bounds straddle the target, it looks for fine-grained inputs that give opposite answers while reproducing a **byte-identical coarse trace**. Each row uses the same input at both capacities.

| Prefix structure in Trace B | 8,192 slots | 16,384 slots | Gain (pp) | ≥ 5 pp? |
|---|---:|---:|---:|:---:|
| Distinct child blocks split immediately | 20.444% | 24.734% | **4.290** | No |
| Distinct child blocks share 31 pages first | 62.938% | 65.914% | **2.975** | No |
| Share selectively by reuse interval (follow-up) | 22.640% | 53.220% | **30.580** | Yes |
| [Original 16-token IDs, separate check](reports/pool.json) | 34.525% | 40.630% | **6.105** | Yes |

[The first three rows](certificates/gap-results.json#L381-L515) are constructed examples. Rejecting the expansion on the first two alone would have missed the gain in the fourth row. The third construction was designed after seeing the first two results. It establishes feasibility only. Gain in pp is 100 × additional hit pages × 16 / 158,029,113 input tokens, rounded after division. The [CPU compatibility layer for vLLM V1 v0.9.2](compat/README.md) replays cache metadata. It measures neither throughput nor latency.

**[Download the offline demo](https://raw.githubusercontent.com/1766421040-ux/prefixscope/main/reports/decisions.html)**, save it as `decisions.html` and open it in a browser. Reproduce 9/17 and 8/17 hits on [five requests](examples/pta.jsonl), then try different thresholds on the public traces. The [slot replay](reports/physical.html) and [capacity curves](reports/explorer.html) are also standalone HTML files. The interactive pages and detailed derivations are in Chinese.

![Offline Trace B report showing three possible gains on opposite sides of the five-point target](docs/preview.png)

## How more sharing can cost a hit

One letter is one page. The log keeps only complete pairs of pages. The pool has six usable slots. Changing the final page of the first request leaves the coarse log unchanged.

| Fine-grained input | Hits by request | Hit fraction |
|---|---|---:|
| [PTA](examples/pta.jsonl) → PSZ → PTB → PTBX → PSZX | 0, 1, 2, 3, 3 | **9/17** |
| [PTB](examples/ptb.jsonl) → PSZ → PTB → PTBX → PSZX | 0, 1, 2, 3, 2 | **8/17** |

Request 3 must recompute its last page. In the second sequence, this leaves two copies of PTB. Request 4 looks up the earliest surviving copy by insertion order. Allocating X then evicts PSZ. The first sequence has an older PTA to evict, so PSZ survives for one more hit. [Step-by-step queue states](docs/pool.md#一次反转)

Run from the repository root with Python 3.10+ and the standard library. No vLLM installation, model download or GPU is required.

```sh
python3 -B certificates/decision.py examples/pta.jsonl --block 1 --coarsen 2 --page 1 --capacity 6 --goals 1/2
python3 -B certificates/tiny.py examples/pta.jsonl --block 1 --coarsen 2 --page 1 --capacity 6 --goal 1/2 --questions --reference
```

The first command reports `open`. The bounds are [5, 9] pages. Two fixed split depths give 5 and 8 hits, both below the 9 needed to cover half the input. The second command enumerates 20 prefix patterns, checks each against the pinned upstream code and returns `both`. **Only 5, 7, 8 and 9 hits are attainable.** Just one pattern reaches the target. If a query asks whether two requests share their entire prefix through a given page, an optimal strategy needs four queries in the worst case. [All patterns](certificates/tiny.json) · [Enumeration and optimality proof](certificates/README.md#为什么列得全)

<details>
<summary>Replay the exact inputs and check the coarse bounds</summary>

```sh
python3 -B -m prefixscope pool examples/pta.jsonl --block 1 --page 1 --capacity 6 --goal 1/2 --exact
python3 -B -m prefixscope pool examples/ptb.jsonl --block 1 --page 1 --capacity 6 --goal 1/2 --exact
python3 -B -m prefixscope pool examples/pta.jsonl --block 1 --coarsen 2 --page 1 --capacity 6 --goal 1/2
```

`pool --exact` requires log blocks as wide as cache pages. With coarse observations, `pool` gives conservative bounds. An `unresolved` result means those bounds are insufficient. `tiny.py` accepts at most 14 requests and 96 complete fine pages, with a default cap of 5,000 patterns. The query tree permits 64 patterns and 50,000 subsets. Exceeding a limit raises an error.

</details>

## What the bounds establish

**Hit fraction in an ideal cache.** The main experiment processes requests in a fixed order, looks up each path before updating the cache and deduplicates logical prefixes. Merging prefixes cannot increase the number of distinct pages ahead of a given page. The earliest and latest splits therefore attain both extremes at every capacity. PrefixScope extends stack-distance analysis to missing prefix relationships and exports inputs that attain the two curves. [Derivation and related work](docs/method.md) · [Independent enumeration](tests/ORACLE.md)

**Expansion gain in the physical pool.** Duplicate copies and partial pages consume slots. Two ideal stacks bound physical hits per request. Pairing both capacities on that request constrains its gain to the interval from zero to the number of added slots. Sum only after imposing these constraints. On Thinking, subtracting aggregate bounds gives a lower bound of zero. Pairing raises it to **3.213 pp**, enough to certify a 2 pp target. [Physical pool proof](tests/slot/PROOF.md) · [Calculation](certificates/README.md#在公开请求上判断扩容)

Across four Qwen traces and five expansion targets (1, 2, 5, 10 and 15 pp), **4 targets are guaranteed, 2 impossible, 6 have examples on both sides and 8 remain open**. For Coder, all three constructions clear 5 pp. The lower bound is only 4.941 pp, so the decision stays open. [Initial pair](certificates/results.json) · [Follow-up design](certificates/gap-protocol.md) · [Combined results](certificates/gap-results.json)

<details>
<summary>Recalculate the table from integer counts or regenerate the three Trace B inputs</summary>

```sh
python3 -B - <<'PY'
import json
from pathlib import Path

def rows(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))["rows"]

r = rows("certificates/gap-results.json")["traceB"]
for name, pages in zip(r["constructions"], r["gain"]["witness_pages"]):
    print(name, f"{100 * pages * r['page'] / r['input_tokens']:.3f} pp")
p = rows("reports/pool.json")
delta = p["traceB-16384"]["hit_tokens"]["physical"] - p["traceB-8192"]["hit_tokens"]["physical"]
print("native", f"{100 * delta / r['input_tokens']:.3f} pp")
PY
```

The following commands run longer replays. Use new export directories. `--gains 1/20` specifies a gain of five percentage points. In `decision.py`, `guaranteed` and `impossible` apply to all compatible inputs, `both` requires examples on opposite sides, and `open` means the available evidence is inconclusive. The third construction tries sharing after 12,288 to 16,384 pages of intervening demand to find prefixes that the smaller pool might evict while the larger pool retains them.

```sh
python3 -B certificates/decision.py data/traceB.pst.gz --coarsen 512 --capacity 8192 --expand-to 16384 --goals 2/5 --gains 1/20 --export two-paths
python3 -B certificates/gap.py --only traceB --export after-gap
python3 -B -m prefixscope pool after-gap/traceB.pst.gz --capacity 8192 --exact --goal 2/5
python3 -B -m prefixscope pool after-gap/traceB.pst.gz --capacity 16384 --exact --goal 2/5
```

</details>

## How fine does the log need to be?

Set the **ideal cache** to 8,192 pages and require 40% input reuse on Trace B. A 512-token log yields 20.58% to 63.21%. Assuming that sibling blocks always share half their pages predicts 47.74%, a false positive. At 64 tokens, the upper bound drops to 37.83%, ruling out the target. The original 16-token reference gives 34.73% and first reaches the target at 14,754 pages.

```sh
python3 -B -m prefixscope audit data/traceB.pst.gz --coarsen 512 --capacity 8192 --goal 0.4
python3 -B -m prefixscope audit data/traceB.pst.gz --coarsen 64 --capacity 8192 --goal 2/5
python3 -B -m prefixscope audit data/traceB.pst.gz --capacity 8192 --goal 0.4
```

The three `decision.status` values are `undetermined`, `impossible` and `impossible`. For this ideal model, `undetermined` means both outcomes are attainable. `min_capacity_possible` and `min_capacity_guaranteed` give the first capacity at which at least one or every compatible input meets the target, respectively. An unreachable target yields `null`.

The four Qwen traces contain 269,681 requests. Five logging widths × six capacities × eight thresholds × four traces give 960 settings. Of these, 279 are guaranteed, 599 impossible and 82 admit either outcome. All 878 definite answers agree with the fine reference. The fixed half-sharing guess gets 19 wrong. The grid reuses requests across settings. [Results and limits](docs/results.md) · [Per-setting data](reports/results.json)

<details>
<summary>Export two inputs that agree on the coarse log but disagree on the target</summary>

```sh
python3 -B -m prefixscope audit examples/ambiguous.jsonl --block 512 --capacity 16 --goal 0.2
python3 -B -m prefixscope witness examples/ambiguous.jsonl --block 512 --out my-witness
python3 -B -m prefixscope audit my-witness/low.jsonl --block 16 --capacity 16 --goal 0.2
python3 -B -m prefixscope audit my-witness/high.jsonl --block 16 --capacity 16 --goal 0.2
```

Both requests are 512 tokens long, with different block IDs. At a capacity of 16 pages, any whole-page total between 0 and 256 hit tokens is possible. `witness` requires a new directory. It emits synthetic symbols without prompt text and expands every fine page. Save a coarse observation separately with `python3 -B -m prefixscope mask INPUT --block 16 --coarsen 512 --out my.pst.gz`.

</details>

<details>
<summary>Choose one extra prefix ID to collect and refine the bounds with the answer</summary>

```sh
python3 -B -m prefixscope audit data/toolagent.pst.gz --capacity 8192 --goal 0.35 --expand-to 16384
python3 -B -m prefixscope recommend data/toolagent.pst.gz
python3 -B -m prefixscope audit examples/marked.jsonl --block 5 --page 1 --capacity 34 --goal 0.33
python3 -B -m prefixscope recommend examples/marked.jsonl --block 5 --page 1
python3 -B -m prefixscope refine examples/marked.jsonl --block 5 --page 1 --capacity 34 --goal 0.33 --at-token 7
```

`audit --expand-to` gives safe gain bounds whose endpoints may be unattainable. `recommend` chooses one fixed depth to minimize the worst remaining width over all possible answers. This guarantee assumes unlimited capacity and no recomputation of complete pages. The recommended depth for ToolAgent is token 768. The released trace lacks that ID.

In the [four-request example](examples/marked.jsonl), page 7 is uniquely optimal. Only `refine` reads the extra ID. The range narrows from [10, 19] to [12, 18] hits out of 34, guaranteeing 33% reuse. [Proof and independent checks](tests/PROBE.md) · [Follow-up measurements](reports/checkpoints.json)

</details>

## Bring your own trace

- Use one object per line in [JSONL](examples/ambiguous.jsonl) or JSONL.GZ. Specify the logging width with `--block`, a multiple of `--page`. `input_length` is a nonnegative integer token count. `hash_ids` supplies one unsigned 64-bit integer per complete block in order. An optional ID for a partial tail is ignored. Its length is retained.
- IDs are compared only under a common parent prefix. Separate models, tokenizers and cache namespaces first. IDs must be collision-free with no missing full blocks. Supply a finite, nonnegative `timestamp` for every row or none. Decimal timestamps retain their precision. Ties follow file order by default, as do untimed rows. `--order reverse-ties` reverses ties and `--order file` ignores timestamps.
- In `refine`, `--at-token` must be a fine-page boundary between logged boundaries. Requests reaching it must supply a full-prefix `checkpoint_id`. Shorter ones must omit it. Contradictory observations are rejected. `--reserve-last` restricts lookups while still storing all complete pages.
- [PST / PST.GZ](prefixscope/trace.py) fixes width and order. Omit `--block` and `--order`. A header such as `prefixscope/1 16` precedes rows giving the zero-based arrival index, token count and complete blocks shared with the previous row. Siblings follow first arrival, shorter prefixes first. `audit --curves` exports capacity breakpoints, total page hits and slopes to the next breakpoint.

## Verification and scope

Both models start cold and process prompts in fixed order. The ideal stack counts pages retained between requests. The physical pool uses a single full-attention group and releases each request immediately after prefill. Capacity excludes the reserved null block. Each request must be nonempty and fit in the pool. Neither model simulates concurrency, decoding writes, routing or cross-tenant sharing.

The [compatibility layer](compat/README.md) keeps the cache manager and queue definitions from a [pinned vLLM commit](https://github.com/vllm-project/vllm/commit/a5dd03c1ebc5e4f56f3c9d3dc0436e9c582c978f) and supplies lightweight configuration and dependency shims. The [local queue](prefixscope/physical.py) was checked against that path for [539,362 request-capacity pairs](reports/pool-counts.json.gz) across four fine traces at two capacities. A different manager version or scheduler requires a fresh check.

```sh
python3 -B -m unittest discover -s tests -v
python3 -B -m unittest compat.test_vllm092 -q
python3 -I -B compat/verify_sources.py
python3 -B certificates/test_certificates.py -q
python3 -B tools/report.py --check
python3 -B tools/pool_view.py --check
python3 -B certificates/view.py --check
```

<details>
<summary>Rebuild full curves, checkpoint experiments and physical replays</summary>

```sh
python3 -B tools/evaluate.py --work scratch --compare reports/results.json
python3 -B tools/spotcheck.py --work scratch
python3 -B tools/checkpoints.py --work scratch --compare reports/checkpoints.json
python3 -B tools/report.py --curves scratch/reports/curves.json.gz --check
python3 -B tools/pool_compare.py
python3 -B certificates/audit.py
python3 -B certificates/joined.py
python3 -B certificates/collect.py
python3 -B certificates/gap.py
```

Allow several hundred MB for the disposable `scratch` directory. Add `--only thinking` to the first command with a separate work directory for a single trace. The main experiment also accepts `--stage mask`, `--stage predict` and `--stage check` in sequence. The full report check needs all traces. Add `--reference` to `pool_compare.py`, `collect.py` and `gap.py` for slower replays through the pinned upstream code. [Physical replay checks](docs/pool.md#独立核验) · [Gain checks](certificates/README.md#核验与迁移)

Optionally install the `prefixscope` command with `python3 -m pip install .`. Installation needs build tools. The data, viewers, compatibility layer and tests stay in the source repository.

</details>

The [main protocol](experiments/protocol.md) and [gain supplement](experiments/supplement.md) preceded the full replay. The [checkpoint](experiments/extra-protocol.md), [physical pool](experiments/pool-protocol.md), [two-input comparison](certificates/protocol.md) and [interval-based sharing](certificates/gap-protocol.md) analyses followed.

[Data provenance and licensing](data/NOTICE.md) lists Qwen-Bailian and Mooncake revisions, citations and [file digests](experiments/sources.json). Mooncake logs at 512 tokens with no fine reference. Reversing timestamp ties is a sensitivity check. The derived files retain lengths, order and equality patterns, which may still reveal access patterns. The [upstream vLLM license](compat/LICENSE) applies to the corresponding upstream material.
