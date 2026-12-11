# main1000 逐请求接受率

脚本只读 S0 的 1,000 条主实验请求。校准集参与封存校验，不参与推理或汇总。
H100 独立目录是 `~/SpecRhythm-acceptance`，内含 `build-a/`、代码、测试和本文档。
在本地仓库运行时，脚本也能定位 `tmp/phase-s1-audit/s0-returned/build-a`。
可通过 `SR_S0_DIR` 指定其他封存目录。

## 先校验输入

在项目根目录或 H100 独立目录执行以下命令。校验与报表只需 Python 3.9 以上版本的标准库。

```bash
bash scripts/main1000_acceptance.sh check
```

该命令检查 35 个文件的 SHA-256、固定数据版本及分词器验收记录，并读取全部主实验请求。
正常数量为 chat 300、code 300、summarization 200、reasoning 200。

## 测量一对模型

参考组合是 Qwen3-0.6B Draft 和 Qwen3-32B Target。需要两个本地完整的 Hugging Face
模型目录，包含 safetensors、分词器和配置文件。脚本不会联网下载权重。
若沿用已有环境，请确认其支持 CUDA、BF16、PyTorch 2.7.1、Transformers 4.56.2 和 Accelerate 1.x。
如需在独立目录新建环境，可用以下命令。按服务器的 CUDA 环境选用兼容的 PyTorch 安装源。

```bash
uv venv --python 3.11 .venv
uv pip install --python .venv/bin/python 'torch==2.7.1' 'transformers==4.56.2' 'accelerate>=1,<2'
export PYTHON="$PWD/.venv/bin/python"
```

先设置 `CUDA_VISIBLE_DEVICES` 为分配到的 GPU 编号，并把以下路径改为实际模型目录。
Draft 使用第一张可见卡，Target 由 Accelerate 在可见 GPU 上自动放置。脚本拒绝 CPU 或磁盘卸载。
默认逐条串行测量，使用 KV 缓存。先跑每类一条，再用同一输出目录补齐剩余请求。

```bash
export SR_DRAFT_MODEL=/path/to/Qwen3-0.6B
export SR_TARGET_MODEL=/path/to/Qwen3-32B
args=(--draft "$SR_DRAFT_MODEL" --target "$SR_TARGET_MODEL" --k 4 --output results/main1000-k4)
bash scripts/main1000_acceptance.sh measure "${args[@]}" --smoke
bash scripts/main1000_acceptance.sh measure "${args[@]}"
```

每个请求完成后独立保存。中断后重跑同一条命令即可，未完成的请求从头计算。
更换模型、K 或软件版本请使用新目录。同一目录只运行一个写入进程。
每 25 条和结束时刷新汇总。也可随时在已产生检查点的目录中重新生成报表。

```bash
bash scripts/main1000_acceptance.sh report --output results/main1000-k4
```

## 已有 Serial 日志时

只传入同一次运行、使用 S0 原始请求 ID 和生成预算的完整 Serial `round-events.jsonl`。
该路径无需加载模型。程序检查请求 ID、轮次顺序、接受前缀、计数与终止标记。
不能把不同重复实验、多种模式或分段截断的日志拼接为一次运行。
仅有汇总指标、旧 R3 请求或缺少计数的 verification-events 文件无法还原逐请求结果。

```bash
bash scripts/main1000_acceptance.sh from-serial \
  --events /path/to/serial/round-events.jsonl --output results/serial-log
```

日志中没有出现的请求标为 `missing`。仅凭轮次日志无法区分首 token 终止和从未运行。
离线测量路径则能区分这两种情况。

## 统计口径

- `per_request.csv` 与原数据顺序相同。每条请求的 `acceptance_rate` 等于所有轮次
  `accepted_tokens` 之和除以 `proposed_tokens` 之和。每轮只接受连续匹配的最长前缀。
  首个不匹配位置及其后缀计入拒绝数。只数实际提交给 Target 验证的草稿，
  不把首个 Target token、纠错、奖励或末尾单独生成的 Target token 当作草稿。
- `by_task.csv` 按四类任务及 overall 汇总。`mean_request_acceptance` 是各有效请求接受率
  的算术平均，每条权重相同。`token_acceptance` 是全组接受数除以全组提议数，
  与仓库 S2 的汇总口径一致。比率均为 0 到 1 的小数。
- `missing` 与 `no_proposals` 的接受率留空，不以零参与平均。提议过但全部被拒绝的请求计为 0。
  查看 `summary.json` 中的 `complete`、各类 `completed` 和 `defined_rates` 后再引用结果。
- `run.json` 记录模型路径、元数据指纹、权重文件大小和修改时间、推理配置或日志哈希。
  `requests/*.json` 保存逐轮三元组，顺序为提议数、接受数、提交数。提交数不含首次引导 token。

离线测量使用原始 prompt token ID、贪心解码、自然 EOS 和每条 512 或 1,024 的生成上限。
Target 先生成一个 token，之后每轮最多提议 `min(K, 剩余预算 - 1)` 个 token，草稿遇 EOS 提前结束。
K 可选 1 至 4。该测量没有回放到达时间。它衡量指定模型、后端和解码配置的接受率，
不能代替 vLLM 在线性能实验。批大小和数值实现也可能改变贪心输出。
