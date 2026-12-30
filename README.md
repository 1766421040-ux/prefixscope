# PrefixScope · 粗日志能支持 KV 缓存扩容吗？

**简体中文** · [English](README.en.md) · [五条请求手算](#五条请求为什么多共享一页反而少命中一页) · [数学推导](docs/method.md) · [数据来源](data/NOTICE.md)

**[在线演示 · 验证缓存扩容收益](https://1766421040-ux.github.io/1766421040-ux/replay/prefixscope.html)** · [全部项目](https://1766421040-ux.github.io/1766421040-ux/#projects)

**从 8,192 个槽扩到 16,384 个，可复用的输入 token 占比能提高 5 个百分点吗？** 把 Qwen-Bailian Trace B 的 172,800 条公开请求按每 512 个 token 保留一次前缀标记，就无法回答。引擎每 16 个 token 一页，粗记录看不到两个前缀在哪一页分开。

PrefixScope 逐条计算扩容收益的上下界。若上下界分居目标两侧，就尝试构造多条细页序列，要求它们还原出的粗日志**逐字节相同**。表中每行都用同一条序列在两档容量下回放。

| Trace B 的细页关系 | 8,192 槽 | 16,384 槽 | 增幅（百分点） | 达到 5 个百分点？ |
|---|---:|---:|---:|:---:|
| 不同子块立即分开 | 20.444% | 24.734% | **4.290** | 否 |
| 不同子块先共用 31 页 | 62.938% | 65.914% | **2.975** | 否 |
| 按访问间隔选择共享组（追加分析） | 22.640% | 53.220% | **30.580** | 是 |
| [原始 16 token 记录，单独核对](reports/pool.json) | 34.525% | 40.630% | **6.105** | 是 |

[前三行](certificates/gap-results.json#L381-L515)给出相容反例。前两行都未达标，若据此否决扩容，就会错过第四行的结果。第三行在看过前两行后构造，只证明另一种结果可行。增幅用新增命中页数 × 16 ÷ 158,029,113 个输入 token 算出，再换算成百分点。全部结果来自 [vLLM V1 v0.9.2 的 CPU 元数据兼容层](compat/README.md)，未测吞吐量或时延。

**[下载离线交互页](https://raw.githubusercontent.com/1766421040-ux/prefixscope/main/reports/decisions.html)**，保存为 `decisions.html` 后用浏览器打开。可用[五条请求](examples/pta.jsonl)复算 9/17 和 8/17 两种结果，再切换到公开日志调整目标。另有[逐槽回放](reports/physical.html)和[容量曲线](reports/explorer.html)，均可下载后离线使用。

![离线报告显示 Trace B 的三次扩容增幅落在 5 个百分点门槛两侧](docs/preview.png)

## 五条请求为什么多共享一页反而少命中一页

一个字母代表一页，日志只保留完整的两页组，缓存有六个可用槽。仅替换第一条请求的末页，粗日志就看不出这两组输入的区别。

| 细页输入 | 逐次命中页数 | 命中占比 |
|---|---|---:|
| [PTA](examples/pta.jsonl) → PSZ → PTB → PTBX → PSZX | 0、1、2、3、3 | **9/17** |
| [PTB](examples/ptb.jsonl) → PSZ → PTB → PTBX → PSZX | 0、1、2、3、2 | **8/17** |

第 3 次预填充要重算末页，第二组因此留下两个 PTB 副本。第 4 次查找会选最早插入且仍存活的副本，新页 X 要占一个槽，PSZ 被驱逐。第一组还留着更老的 PTA 可供驱逐，最后一次就多命中一页。[查看每一步的队列变化](docs/pool.md#一次反转)

在仓库根目录运行，使用 Python 3.10 及以上版本和标准库。无需安装 vLLM、下载模型或使用 GPU。

```sh
python3 -B certificates/decision.py examples/pta.jsonl --block 1 --coarsen 2 --page 1 --capacity 6 --goals 1/2
python3 -B certificates/tiny.py examples/pta.jsonl --block 1 --coarsen 2 --page 1 --capacity 6 --goal 1/2 --questions --reference
```

第一条返回 `open`。命中范围是 [5, 9] 页，两个固定分叉位置只得到 5 和 8 页，过半需要 9 页。第二条穷举 20 种前缀关系，逐一与上游代码核对，得到 `both`。**实际只可能命中 5、7、8、9 页**，其中只有一种关系达标。若每次只能问“两条请求到某一页为止的前缀是否相同”，最优策略最坏需要四问。[全部结果](certificates/tiny.json) · [穷举与最优性证明](certificates/README.md#为什么列得全)

<details>
<summary>直接回放两条输入，核对命中数与粗日志的界</summary>

```sh
python3 -B -m prefixscope pool examples/pta.jsonl --block 1 --page 1 --capacity 6 --goal 1/2 --exact
python3 -B -m prefixscope pool examples/ptb.jsonl --block 1 --page 1 --capacity 6 --goal 1/2 --exact
python3 -B -m prefixscope pool examples/pta.jsonl --block 1 --coarsen 2 --page 1 --capacity 6 --goal 1/2
```

`pool --exact` 要求日志块宽和页宽一致。只有粗观测时，`pool` 返回保守界，`unresolved` 表示当前的界无法判断。`tiny.py` 只适用于至多 14 条请求、96 个完整细页的短例，默认限 5,000 类。问题树限 64 类与 50,000 个子集。超限即报错。

</details>

## 哪些结论可以用于容量决策

**理想缓存的命中水平。** 主实验固定请求顺序，整次请求先查询再更新，按逻辑前缀去重。合并前缀时，每页前面排着的不同逻辑页只会减少。由此，最早和最晚分叉的两条序列同时给出所有容量下可达到的端点。已有的栈距离方法负责从前缀关系计算容量曲线，PrefixScope 进一步处理日志中缺失的前缀关系，并导出能复现两端的输入。[证明与相关工作](docs/method.md) · [独立穷举](tests/ORACLE.md)

**物理缓存的扩容收益。** 物理池允许重复副本，未满页也占槽。这里用两条理想栈分别约束每次物理命中，把同一请求在两档容量下的增量限制在零到新增槽数之间，再求和。以 Thinking 为例，只减两个总量给出的收益下界为零，逐条配对后下界为 **3.213 个百分点**，足以判断 2 个百分点的目标。[物理池证明](tests/slot/PROOF.md) · [逐项计算](certificates/README.md#在公开请求上判断扩容)

四份 Qwen 日志各检查 1、2、5、10、15 个百分点五档扩容目标。20 项中有 **4 项保证达到、2 项确定达不到、6 项两种结果均有证据、8 项仍未决**。例如 Coder 的三条构造都达到 5 个百分点，但下界仅 4.941 个百分点，仍须保留未决。[原两种构造](certificates/results.json) · [第三种构造的依据](certificates/gap-protocol.md) · [追加结果](certificates/gap-results.json)

<details>
<summary>从随包整数复算首表，或重新生成 Trace B 的三组输入</summary>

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

以下命令会做较长回放，导出目录必须是新目录。`--gains 1/20` 表示增加 5 个百分点。`decision.py` 的 `guaranteed` 和 `impossible` 是全称判断，`both` 表示找到了结论相反的输入，`open` 表示证据不足。第三种构造在上次使用后经过 12,288 至 16,384 页时尝试复用共享组，目的是找到小池可能已驱逐而大池仍留存的前缀。

```sh
python3 -B certificates/decision.py data/traceB.pst.gz --coarsen 512 --capacity 8192 --expand-to 16384 --goals 2/5 --gains 1/20 --export two-paths
python3 -B certificates/gap.py --only traceB --export after-gap
python3 -B -m prefixscope pool after-gap/traceB.pst.gz --capacity 8192 --exact --goal 2/5
python3 -B -m prefixscope pool after-gap/traceB.pst.gz --capacity 16384 --exact --goal 2/5
```

</details>

## 日志采多细才够用

按**理想缓存**回放 Trace B，容量固定 8,192 页，要求复用至少 40% 的输入。512 token 记录给出 20.58% 至 63.21%。假设不同子块先共享一半细页会得到 47.74%，误判达标。粒度细化到 64 token 时，上界已经降至 37.83%，足以排除达标。原始 16 token 参考为 34.73%，首次达标需要 14,754 页。

```sh
python3 -B -m prefixscope audit data/traceB.pst.gz --coarsen 512 --capacity 8192 --goal 0.4
python3 -B -m prefixscope audit data/traceB.pst.gz --coarsen 64 --capacity 8192 --goal 2/5
python3 -B -m prefixscope audit data/traceB.pst.gz --capacity 8192 --goal 0.4
```

`decision.status` 依次为 `undetermined`、`impossible`、`impossible`。这里 `undetermined` 已有两条相反的证据。`min_capacity_possible` 和 `min_capacity_guaranteed` 分别给出至少一条路径达标、所有路径均达标的最小容量。不存在时为 `null`。

四份 Qwen 日志共 269,681 条请求。5 档记录粒度 × 6 档容量 × 8 档目标 × 4 份文件共 960 项。279 项保证达标，599 项确定不达标，82 项可得相反结论。878 项明确判断与细记录一致，固定半共享猜错 19 项。各设置复用同一批请求。[实验表与限制](docs/results.md) · [逐项数据](reports/results.json)

<details>
<summary>导出两条相容路径，检查同一粗日志如何给出相反答案</summary>

```sh
python3 -B -m prefixscope audit examples/ambiguous.jsonl --block 512 --capacity 16 --goal 0.2
python3 -B -m prefixscope witness examples/ambiguous.jsonl --block 512 --out my-witness
python3 -B -m prefixscope audit my-witness/low.jsonl --block 16 --capacity 16 --goal 0.2
python3 -B -m prefixscope audit my-witness/high.jsonl --block 16 --capacity 16 --goal 0.2
```

两条请求各长 512 token，完整块不同。在 16 页容量下，0 到 256 token 的任一整页命中量都可能出现。`witness` 只接收新目录，导出的合成符号不含原文，大日志会展开到每个细页。要另存粗观测，可用 `python3 -B -m prefixscope mask INPUT --block 16 --coarsen 512 --out my.pst.gz`。

</details>

<details>
<summary>只能补采一个整前缀标记时，选择记录位置并用实测标记收紧范围</summary>

```sh
python3 -B -m prefixscope audit data/toolagent.pst.gz --capacity 8192 --goal 0.35 --expand-to 16384
python3 -B -m prefixscope recommend data/toolagent.pst.gz
python3 -B -m prefixscope audit examples/marked.jsonl --block 5 --page 1 --capacity 34 --goal 0.33
python3 -B -m prefixscope recommend examples/marked.jsonl --block 5 --page 1
python3 -B -m prefixscope refine examples/marked.jsonl --block 5 --page 1 --capacity 34 --goal 0.33 --at-token 7
```

`audit --expand-to` 给出安全的增量范围，端点未必可达。`recommend` 选择一个固定深度，让所有可能答复中最宽的剩余区间尽量窄，最优性限于无限容量且完整页不重算。ToolAgent 建议在第 768 个 token 补采，现有公开文件无法恢复这个标记。

[四条示例请求](examples/marked.jsonl)中第 7 页是唯一最优位置。只有 `refine` 读取额外标记。命中范围由 [10, 19] 缩到 [12, 18] 页，分母为 34，33% 的目标变为保证达标。[推导与独立验证](tests/PROBE.md) · [追加实验](reports/checkpoints.json)

</details>

## 使用自己的日志

- [JSONL](examples/ambiguous.jsonl) 或 JSONL.GZ 每行一个对象。用 `--block` 指定记录宽度，它须是 `--page` 的整数倍。`input_length` 是非负整数 token 数。`hash_ids` 按顺序为每个完整块提供一个无符号 64 位整数。短尾可多一个标记，程序舍弃该标记，保留长度。
- 只在同一父前缀下比较子块。先按模型、分词器和缓存命名空间隔离记录。假设标记无碰撞且完整块无缺失。`timestamp` 如使用须全表提供，取非负有限数，小数按十进制读取。默认按时间排序，同一时刻按文件顺序，无时间戳时使用文件顺序。`--order reverse-ties` 反转平局，`--order file` 忽略时间。
- `refine` 的 `--at-token` 必须落在细页边界且与粗边界错开。达到该位置的请求须带表示完整前缀的 `checkpoint_id`，较短请求不得提供。与已有观测冲突的标记会被拒绝。`--reserve-last` 只限制读取，仍写入所有完整页。
- [PST / PST.GZ](prefixscope/trace.py) 固定粒度与顺序，省略 `--block` 和 `--order`。首行如 `prefixscope/1 16`，后续各行记录从零开始的到达序号、输入 token 数、与上一行共享的完整块数。兄弟按首次到达排序，短前缀在前。`audit --curves` 可导出容量断点、总命中页数及下一段斜率。

## 核验与适用范围

两种模型均从空缓存开始，按固定顺序只处理提示词。理想栈的容量只计请求之间留存的页。物理池使用单组全注意力，每次预填充后释放，容量排除预留空块，每条请求必须非空并能完整放入池中。未模拟并发、解码写入、路由或跨租户共享。

[兼容层](compat/README.md)保留 [vLLM 的固定提交](https://github.com/vllm-project/vllm/commit/a5dd03c1ebc5e4f56f3c9d3dc0436e9c582c978f)中的管理类与队列逻辑，替换外围配置和重量级依赖。自写[物理队列](prefixscope/physical.py)与该路径逐请求比较，四份细日志 × 两档容量共 [539,362 次核对](reports/pool-counts.json.gz)。更换管理器版本或调度方式后需要重新验证。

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
<summary>重算完整曲线、补采实验与物理回放</summary>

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

为可覆盖的 `scratch` 工作目录预留数百 MB。仅复算一份可在第一条加 `--only thinking`，使用另一个工作目录。主实验也可依次指定 `--stage mask`、`--stage predict`、`--stage check`。完整报告核验需要全部数据。给 `pool_compare.py`、`collect.py` 和 `gap.py` 加 `--reference` 可重新运行上游元数据路径，耗时较长。[物理核验说明](docs/pool.md#独立核验) · [扩容核验说明](certificates/README.md#核验与迁移)

可选 `python3 -m pip install .` 安装 `prefixscope` 命令。安装需要构建工具。研究数据、交互页、兼容层与测试留在源码仓库内。

</details>

[主实验方案](experiments/protocol.md)与[增量补充](experiments/supplement.md)先于完整回放。[补采](experiments/extra-protocol.md)、[物理池](experiments/pool-protocol.md)、[两种构造](certificates/protocol.md)及[间隔共享](certificates/gap-protocol.md)为后续分析。

[数据来源与许可](data/NOTICE.md)列出 Qwen-Bailian 和 Mooncake 的固定版本、引用与[文件摘要](experiments/sources.json)。Mooncake 原生粒度为 512 token，缺少细参考，反转同时刻顺序只用于敏感性检查。派生文件保留长度、顺序和相等关系，仍可能暴露访问模式。[vLLM 上游许可](compat/LICENSE)适用于相应上游材料。
