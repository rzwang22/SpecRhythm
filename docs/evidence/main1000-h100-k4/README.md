# H100 实测结果 · Qwen3 贪心推测解码（K=4）

Qwen3-0.6B 在 127,610 个提议轮次中产生了 507,668 个草稿 token，Qwen3-32B 接受了其中 262,914 个。每轮平均接受 **2.060 个草稿 token**，按 token 加权的接受率为 **51.79%**。

本次测量使用 S0 冻结主集的全部 1,000 条请求，采用单张 NVIDIA H100 PCIe、BF16 和 Transformers 贪心解码。草稿每轮最多提议 4 个 token，保留自然 EOS 和逐请求生成上限。每类先试跑一条，通过检查后续跑其余 996 条。任务完成于北京时间 2026-12-11 01:07。

| 任务 | 请求数 | 提议轮数 | 接受 / 提议 token | 逐请求平均接受率 | Token 加权接受率 | 平均接受长度（token/提议轮） |
|---|---:|---:|---:|---:|---:|---:|
| 对话 | 300 | 49,961 | 75,667 / 199,018 | 39.24% | 38.02% | 1.515 |
| 代码 | 300 | 50,358 | 124,651 / 200,633 | 62.59% | 62.13% | 2.475 |
| 摘要 | 200 | 11,586 | 16,827 / 45,610 | 37.81% | 36.89% | 1.452 |
| 数学推理 | 200 | 15,705 | 45,769 / 62,407 | 74.24% | 73.34% | 2.914 |
| **全部** | **1,000** | **127,610** | **262,914 / 507,668** | **52.96%** | **51.79%** | **2.060** |

逐请求平均接受率给每个请求相同的权重。Token 加权接受率用接受总数除以提议总数。平均接受长度用接受总数除以确实提出草稿的轮数，保留接受长度为零的提议轮。若分母也计入 77 个仅由 Target 生成 token 的收尾轮，平均值为 2.059。

## 数据文件

| 文件 | 内容 |
|---|---|
| [per_request.csv](per_request.csv) · [by_task.csv](by_task.csv) | 逐请求和分任务的提议数、接受数与接受率 |
| [acceptance_length_per_request.csv](acceptance_length_per_request.csv) · [acceptance_length_by_task.csv](acceptance_length_by_task.csv) | 提议轮数、收尾轮数和平均接受长度 |
| [round-counts.jsonl.gz](round-counts.jsonl.gz) | 1,000 个请求的逐轮计数，按主集顺序排列。每行的 `rounds` 按轮次记录 `[提议草稿数, 接受草稿数, 实际提交 token 数]`。首个由 Target 单独生成的 token 在这些轮次之前 |
| [smoke-by_task.csv](smoke-by_task.csv) · [summary.json](summary.json) | 四条试跑汇总和全量完成状态 |
| [run.json](run.json) · [model-files.json](model-files.json) | 运行配置、主集哈希、软件版本及模型文件版本与 SHA-256 |
| [SHA256SUMS](SHA256SUMS) | 上述九个数据文件的字节校验清单 |

两份逐请求表和逐轮记录可用 `request_id` 关联。Linux 下可在本目录执行 `sha256sum -c SHA256SUMS`，macOS 下可执行 `shasum -a 256 -c SHA256SUMS`。[测量与复现说明](../../main1000-acceptance.md)
