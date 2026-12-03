# ViNoiseBench-Syn 评分

`main` 默认调用 OpenAI Chat Completions API，`cloud-gpt` 默认由当前云端 Codex 会话评分。两个分支均可显式选择 `api` 或 `codex`。默认配置为 `gpt-6.1-sol`、`unified_all_0_5` 和每批 10 条。

## 数据和评分口径

数据位于 `data/syn_predictions/`。共 456 张 8 帧、强度 0.9 的原始预测表，覆盖 13 个模型、37 种退化和 911,088 条预测。每张表含同一套 MMBench-Video 的 1,998 个视频问答条目。评分时按题号与视频关联标注，并验证原问题和参考答案指纹。

| 题型 | 题数 | 评分及分母 |
|---|---:|---|
| 开放题 | 1,539（1,108 道 `borderline_open`、431 道 `strict_open`） | GPT 根据题型、原问题、参考答案、core/detail 要点和模型回答给 0–5 分，报告有效评分的均值。 |
| 封闭题 | 459（214 道是非、245 道数值） | 单独报告 GPT 语义分和确定性 Acc。GPT 读取题型、原问题、参考答案和模型回答。Acc 以全部封闭题为分母，空预测、推理失败和无法解析的回答均计 0。 |

两个后端共用 `annotations/SYN_QA_annotations_1998.jsonl`、`prompts/real_judge_prompt_0_5.txt` 和同一组输入模板。53 个标为 `needs_verification` 的问答保留在正式评估中，逐题导出时保留标记。

在默认模式下，每张来源表按原始行序排列有效回答，然后分成固定批次。同一批包含同一模型、同一退化的最多 10 道题，尾批使用实际条数。650 条推理失败和 6 条空预测单列，剩余 910,432 条有效回答构成 91,135 个待评批次。每个后端独立保存评分进度，断点续跑保留原先的分组。旧 API 版按单题保存的历史分数保留在原目录。新版评分只复用来源、完整输入和批内顺序一致的整批结果。API 重试时提交整批原始问题。相同输入下，裁判独立运行仍可能产生分数波动。

## 运行

安装依赖后可列出全部数据源。

```bash
python -m pip install -r requirements.txt
python run_eval.py --dry-run
```

### API

沿用环境中配置的 OpenAI 客户端。在任一分支显式执行以下命令可启动 API 全量评估。

```bash
python run_eval.py api
```

使用 `python run_eval.py api --help` 查看模型筛选、并发和重试参数。`main` 上的 `python run_eval.py` 使用同一 API 入口。

### 云端 Codex

在云端会话选择 `gpt-6.1-sol`，推理强度选 `medium`，与 API 默认设置一致。下列命令在 Qwen3 的高斯模糊预测表上试跑前 10 行。

```bash
python run_eval.py codex --source Qwen3-VL-8B-Instruct/gaussian_blur --smoke-test 10
```

收到 `stage=score` 后，将 `messages` 中的系统规则和待评内容交给当前裁判会话。多题回复为 `{"scores":{"题号":整数}}`，单题回复一个整数。将原始回复保存为 `reply.json`，把当前请求的批次指纹赋给 shell 变量 `BATCH_ID`，通过同一来源和参数提交，并沿用程序返回的下一批请求，直到 `stage=complete`。

```bash
python run_eval.py codex --source Qwen3-VL-8B-Instruct/gaussian_blur --smoke-test 10 --batch-id "$BATCH_ID" --submit reply.json
```

完整评估该表时去掉 `--smoke-test 10`。`cloud-gpt` 上的 `python run_eval.py` 默认进入此流程。`python run_eval.py codex --dry-run` 列出全部可用来源。

## 输出和历史评分

逐题结果和按题型汇总保存在 `results/` 下，API 与 Codex 使用各自的结果目录。可运行 `python summarize_results.py --results-dir <该次运行的结果目录>` 汇总已完成的来源表。

本项目正式比较使用 `--prompt-mode unified_all_0_5`。复现历史实验时，`--prompt-mode real_0_5` 使用原来的三字段 0–5 分输入（问题、参考答案、预测）。`--prompt-mode syn_0_3` 使用 MMBench-Video 原版 0–3 分模板，每次评分一个回答。
