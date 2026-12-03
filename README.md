# ViNoiseBench-Syn 云端 Codex 评分

默认模式 `unified_all_0_5` 自动关联 MMBench-Video 的 1,998 条标注。脚本按 `index` 和 `video` 关联，并校验原问题和参考答案的指纹。裁判直接使用选定的云端 Codex 会话，Python 依赖为 pandas、numpy 和 openpyxl。

## 评分口径

- 459 道封闭题（214 道是非题、245 道数值题）同时计算 `closed_acc`（确定性 0/1）和 `closed_gpt_score`（GPT 0–5）。对单一事实，GPT 根据回答语义给 0 或 5。它读取题型、原题、原参考答案和预测。工作表区分 `correct`、`incorrect` 和 `unparsed`。无法解析的回答计 0，保留在分母。空预测与推理失败也计 0，并保留各自状态。
- 1,539 道开放题走 GPT Score。每题向裁判提供题型、问题、参考答案、core/detail 要点和待评回答。评分规则为 `prompts/real_judge_prompt_0_5.txt`，同一批次可包含开放题和封闭题，依源表顺序每批最多 10 题，末批按实际剩余数量。有效回答计 0–5 分，空预测和推理失败单列。
- 工作表分别汇总 `closed_acc`、`closed_gpt_score` 和开放题 `gpt_score`。逐题结果保留 `annotation_status`；原标注中有 53 道为 `needs_verification`，完整评估会纳入这些行并标记供复核。GPT 均分的分母是实际完成 GPT 评分的相应题目数，另列空预测与推理失败数。
- 封闭题匹配依据论文附录对 Real 的 `real_all_closed_v2` 规则说明实施，本地未找到原始解析器供逐例对照。是非题匹配显式二元标签，数值题比较可解析的唯一精确数值。比如完整句子中的 `three` 可以匹配 3，省略了 yes/no 的肯定陈述可能计为 `unparsed`。数值按抽取值精确比较，保留标注的单位供核查；没有另加数值容差或单位换算。

## 云端试跑

在云端 Codex 选择 GPT-6.1-sol。在本目录安装依赖，以下命令从 Qwen3 的一张 0.9 强度表选择前 10 行。

```bash
python -m pip install -r requirements.txt
python run_eval.py --source Qwen3-VL-8B-Instruct/gaussian_blur --smoke-test 10
```

对每个 `stage=score` 请求，按其 `messages` 给批内每道题独立评分。将要求的答案 JSON 存入临时文件，用同样的命令加 `--batch-id 当前batch_id --submit 临时文件路径` 提交，直到返回 `stage=complete`。批量回复形如 `{"scores":{"题号":整数}}`，单题回复一个整数。封闭题的 Acc 由脚本计算，GPT 分数由当前会话独立给出。已提交分数保存在 `results/_codex_state/`，相同命令可续跑。显式切换裁判时用 `--judge-model` 填写实际会话模型。

## 选择完整工作表

本分支提供 8 帧、强度 0.9 的 456 张原始退化预测表，来自 13 个模型、37 种退化，共 911,088 条预测。每张表含同一套 1,998 道视频问答。650 条推理失败、6 条预测为空，剩余 910,432 条有效预测进入 GPT 评分。按来源分表、每批最多 10 个有效回答，完整评估共 91,135 批。

```bash
python run_eval.py --dry-run
python run_eval.py --dry-run --models Qwen3-VL-8B-Instruct --ratios 0.9
python run_eval.py --source Qwen3-VL-8B-Instruct/gaussian_blur
```

每次评分使用一张表。随分支提供的数据仅含 0.9 退化预测，Qwen3-VL-8B-Instruct 共 36 张。指定的目录有多个 XLSX 时请给出具体文件名。结果目录名与工作表都带有评分模式。可使用 `python summarize_results.py --results-dir results/codex_syn_direct_unified_all_0_5_gpt-6.1-sol_b10` 汇总每批 10 题的已完成整表。

## 复现历史评估

如需对照批量大小，使用相同来源和默认评分模式，分别运行 `--batch-size 5` 与 `--batch-size 10`。两种批量独立保存进度和导出结果。

上一版 `--prompt-mode unified_0_5` 仅给开放题送评，默认每批 5 题，封闭题单算 Acc。显式使用 `--prompt-mode syn_0_3` 可复现原 SYN 的 0–3 分模板（每次 1 题）；`--prompt-mode real_0_5` 可复现此前基于问题、参考答案和预测三字段的 0–5 分模板（默认每批 5 题）。请在恢复旧运行时显式指定对应模式。旧版可选 API 路径的参数见 `python run_eval.py api --help`。
