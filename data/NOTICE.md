# 公开数据与处理记录

本目录随包提供的是去掉原始标记、文本与到达时间的前缀等价关系、原始输入长度和到达次序。全部 `.pst.gz` 是 2026-12-30 为本项目重新编码的派生文件。未打包原始 JSONL 或上游程序。`LICENSE-APACHE` 是上游提供的 Apache License 2.0 许可文本。它对应上游材料，未代本项目新增代码另选公开许可。

## Alibaba / Qwen-Bailian

[固定版本 5f7439c](https://github.com/alibaba-edu/qwen-bailian-usagetraces-anon/tree/5f7439c51ec248a0c585f7d90a41a6f57773b912) · [原数据说明](https://github.com/alibaba-edu/qwen-bailian-usagetraces-anon/blob/5f7439c51ec248a0c585f7d90a41a6f57773b912/README.md) · [许可](https://github.com/alibaba-edu/qwen-bailian-usagetraces-anon/blob/5f7439c51ec248a0c585f7d90a41a6f57773b912/LICENSE)

`traceA` 为对话，`traceB` 为 API 请求，`thinking` 为推理密集对话，`coder` 为代码生成。来源是匿名抽样日志，完整标记宽度 16 token。上游要求引用 Jiahao Wang 等的 [KVCache Cache in the Wild，USENIX ATC 2025](https://www.usenix.org/conference/atc25/presentation/wang-jiahao)。后续补充文件的内容按仓库记录说明。四份原始文件已分别与固定提交的 Git LFS 对象长度和 SHA-256 比对。

## Mooncake

[固定版本 f26328f](https://github.com/kvcache-ai/Mooncake/tree/f26328fed4ca2c7284fc1ee956f2a520b527a183/FAST25-release) · [数据说明](https://github.com/kvcache-ai/Mooncake/blob/f26328fed4ca2c7284fc1ee956f2a520b527a183/FAST25-release/README.md) · [仓库许可](https://github.com/kvcache-ai/Mooncake/blob/f26328fed4ca2c7284fc1ee956f2a520b527a183/LICENSE-APACHE) · [Qin 等，FAST 2025](https://www.usenix.org/system/files/fast25-qin.pdf)

使用 `FAST25-release/traces` 中的 Conversation 和 ToolAgent 两份公开在线抽样请求。完整标记宽度 512 token。文件各自开头有相同记录，分别分析，不合并。未纳入其合成数据或较早的技术报告版本。每个文件另做一次同时间戳反序，文件名带 `-reverse`。它们与正序文件是相同的请求集合。仓库发布说明将这些轨迹用于匿名 KV 缓存实验，目录说明中未另列数据许可。

## 如何重建

从项目根执行下列命令。联网下载约 305 MiB。默认不会下载任何东西，只有 `--download` 会在缺少文件时取回原件。

```sh
python3 -B tools/sources.py --raw-dir scratch/raw --out scratch/derived --download
python3 -B tools/sources.py --raw-dir scratch/raw --out data
```

第二条会比较已有派生文件的解压数据。每份 URL、字节数和摘要见[清单](../experiments/sources.json)。原始时间戳决定到达顺序，平局默认按文件位置。只保留真实输入长度和完整块的前缀关系。某行有部分块的额外标记时，舍弃该标记。完整块不足或标记多出超过允许数量时中止。按同一父路径下的首次到达给兄弟重新编号，终点在其子节点之前。数据仍然能暴露相等模式和长度，未提供差分隐私保证。
