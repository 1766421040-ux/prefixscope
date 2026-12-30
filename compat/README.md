# vLLM 0.9.2 物理缓存对照

这个模块在 CPU 上调用 vLLM V1 的缓存管理类，检查单条请求在预填充前能命中多少个完整物理页。它与 PrefixScope 的回放实现没有代码依赖。运行时只需 Python 3.10 及以上的标准库，无需联网、安装 vLLM、加载模型或使用 GPU。

## 接口与复核

在项目根目录执行。第一条命令校验固定来源与静态摘录，第二条运行小型测试。

```sh
python3 -I -B compat/verify_sources.py
python3 -B -m unittest compat.test_vllm092 -v
python3 -B - <<'PY'
from compat.vllm092 import replay
a, b, read_a = (16, (1,)), (16, (2,)), (17, (1,))
print(replay([a, b, read_a], capacity=2))      # [0, 0, 1]
print(replay([a, b, b, read_a], capacity=2))   # [0, 0, 0, 0]
PY
```

`replay(paths, capacity, page=16)` 每次建立空池。按输入顺序遍历一次，可接收生成器，返回每次命中的**页数**列表。

- 一行输入是 `(L, ids)`。正整数 `L` 为原始 token 数，`ids` 是从浅至深的正整数元组，长度恰为 `L // page`。不满一页的请求写成 `(L, ())`。
- 每个 ID 表示从根到某一完整页末尾的**整个前缀**。同一个前缀跨请求必须同号，任何不同前缀必须异号。允许稀疏编号。程序会拒绝单条路径中的重复 ID。跨请求身份一致性由调用者保证，回放器不为所有历史 ID 建表。
- `capacity` 是可用物理页数。每条请求都需要 `ceil(L / page) <= capacity`。池中另有一个不可分配的零号空块。超长请求直接报错，不截断、不切分。
- 固定单组全注意力、逐请求一次完整预填充、立即释放、冷启动。关闭并发、滑动窗口、解码、抢占重调度、推测生成、远程传输、提示词对数概率、缓存事件和统计。接口只返回元数据级命中，不产生吞吐量、首 token 延迟或显存占用测量。

## 两个会改变答案的细节

在上例中，前两次请求分别写入 A、B 两页。命中检查只允许使用最多 `L-1` 个 token，因此长度正好为 16 的第二次 B 仍须分配一页。池中允许同一前缀有多个物理副本，两页容量此时都存着 B。最后长度为 17 的 A 能查完整首页，但已查不到它。移除重复的 B 后，最后一次 A 能命中一页。

未满页的尾部虽无可用标记，分配时仍占一个物理槽。容量为 2 时，依次写入 `(16,(1,))`、`(1,())`、`(1,())`，第一次写入的完整页也会被挤走。每条请求释放时从深到浅把物理块放回可驱逐队列，因而较浅的页会较晚被驱逐。若已有重复副本，原版查询会选择映射中最先插入且尚未被驱逐的那一份。

## 调用与改动范围

`vllm092.py` 为一组全注意力构造配置和请求字段。每次请求直接调用原版 `KVCacheManager.get_computed_blocks`、`allocate_slots`、`free`、`free_block_hashes`。协调器、完整页查找、引用计数、可驱逐队列、重复副本选择和释放顺序均由原类处理。每次释放后检查所有可用页都已返回队列。

1. 输入已给出完整前缀身份。把每项包装为原版 `BlockHash(id, ())`，通过请求已有块标记的入口复用，空元组不携带文本。仅当请求不足一页时，空标记表会触发原版 `hash_request_tokens`。此时提供等长的 `range(L)`，上游按长度跳过不满页的片段，不计算任何真实 token 摘要。没有测试摘要生成、碰撞、跨租户盐值或多模态附加键。
2. `_core.py` 是静态摘录，保留 11 个原版类和 4 个原版函数的完整定义。为避免引入 GPU 和服务依赖，周围只保留标准库导入、延迟类型标注、一字段的 `FullAttentionSpec`、整数向上取整函数和仅含全注意力的类型映射。未启用的分支仍在原版方法体中，相关外部模块未装载。仅支持上述 `replay` 入口。
3. `verify_sources.py` 固定五份上游文件与许可证的 SHA-256，校验后以 AST 定位明确列入清单的定义，保留装饰器和原始文本。导入前逐字节核对摘录与本地适配代码。校验不执行文本文件，不接受外部源码路径。该机制可发现文件漂移，验证来源时仍应对照下表中的独立上游提交。

## 固定来源

上游为 [vLLM 项目 v0.9.2 对应提交 a5dd03c](https://github.com/vllm-project/vllm/commit/a5dd03c1ebc5e4f56f3c9d3dc0436e9c582c978f)。下表的每份文件均按该提交核对过 Git blob。源文件逐字保存在 `upstream/*.py.txt`。原始版权声明见各文件头，上游许可证见本目录 [LICENSE](LICENSE)。本目录的标注只涉及这部分上游代码。

| 文件与入口 | Git blob |
|---|---|
| [kv_cache_manager.py，最后一 token、分配与释放](https://github.com/vllm-project/vllm/blob/a5dd03c1ebc5e4f56f3c9d3dc0436e9c582c978f/vllm/v1/core/kv_cache_manager.py#L136-L306) | `6937455e7d859900166ee9ff6a18c6008d640706` |
| [kv_cache_coordinator.py，单组协调器](https://github.com/vllm-project/vllm/blob/a5dd03c1ebc5e4f56f3c9d3dc0436e9c582c978f/vllm/v1/core/kv_cache_coordinator.py#L174-L207) | `38de00625e3f74ab23608bd2c0ccb191bec0945a` |
| [single_type_kv_cache_manager.py，物理分配与全注意力查找](https://github.com/vllm-project/vllm/blob/a5dd03c1ebc5e4f56f3c9d3dc0436e9c582c978f/vllm/v1/core/single_type_kv_cache_manager.py#L56-L294) | `5b47180380765a3690cd8c98986541fc17cb2ab5` |
| [block_pool.py，空块、重复块和驱逐](https://github.com/vllm-project/vllm/blob/a5dd03c1ebc5e4f56f3c9d3dc0436e9c582c978f/vllm/v1/core/block_pool.py#L19-L297) | `d21f94727cf619e77feb46d975b58df05f7d8e03` |
| [kv_cache_utils.py，块元数据和双向空闲队列](https://github.com/vllm-project/vllm/blob/a5dd03c1ebc5e4f56f3c9d3dc0436e9c582c978f/vllm/v1/core/kv_cache_utils.py#L125-L281) | `2fbcb569e3d569aeac6a545049dd115b744f126c` |
| [原版 Apache License 2.0](https://github.com/vllm-project/vllm/blob/a5dd03c1ebc5e4f56f3c9d3dc0436e9c582c978f/LICENSE) | `261eeb9e9f8b2b4b0d119366dda99c6fd7d35c64` |
