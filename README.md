# ViNoiseBench-Syn 重新评估工具包（gpt-6.1-sol）

本仓库已内置 **全部 SYN 原始模型预测文件（Excel）**、**评分 Prompt** 和 **一键并发批量评估脚本**。
脚本直接使用云端环境默认的 `OpenAI()` 客户端配置，**无需手动填写 API Key 或 Base URL**，也无需 GPU、PyTorch 或视频文件。

> **默认优化配置**：
> - `JUDGE_MODEL=gpt-6.1-sol`、`PROMPT_MODE=unified_all_0_5`。与本地云端版共用 0–5 分规则。每题按原题与参考答案指纹关联题型，开放题额外提供 core/detail 要点。旧参数 `real_0_5` 同样启用本规则。开放题和封闭题都输出 GPT Score，确定性封闭题 Acc 由 `cloud-gpt` 分支另行计算。
> - `BATCH_SIZE=5`：每次请求评 5 条，解析失败或漏条自动降级为单条重跑
> - `ENABLE_GLOBAL_CACHE=true`：跨文件全局去重缓存（约 42.4% 重复预测直接复用分数，实际约 8.5 万次请求）
> - `CONCURRENCY=16`、`RUN_RATIOS=0.9`（默认跑 12 个模型的 `origin` + `0.9` 主实验共 432 个文件：10 个历史模型全齐 + `VideoLLaMA3-2B` 37/37 + `VideoLLaMA3-7B` 24/37）

---

## 一、快速启动

```bash
pip install -r requirements.txt
python run_eval.py --dry-run          # 确认扫描到 432 个文件
python -u run_eval.py                 # 直接全量运行（建议在 tmux 或 nohup 后台运行）
python summarize_results.py           # 跑完后生成汇总总表 summary_all.csv 与 summary_pivot_overall.xlsx
```

### 常用可选参数
* 调低/调高并发：`python -u run_eval.py --concurrency 8`
* 如接口不支持 `reasoning_effort`：`python -u run_eval.py --reasoning-effort none`
* 按云端版每批 10 题运行：`python -u run_eval.py --batch-size 10`
* 切回逐条模式：`python -u run_eval.py --batch-size 1`
* 只跑指定模型：`python -u run_eval.py --models Chat-UniVi-7B,GPT4o_20240806`
* 含 `Qwen2.5-VL-3B` 0.3/0.6 消融全部 435 文件：`python -u run_eval.py --ratios all`
* 改用原版 MMBench-Video 0–3 Prompt：`python -u run_eval.py --prompt-mode syn_0_3`

---

## 二、断点续跑与输出结果

* 更新后的 0–5 分结果保存于 `results/unified_all_0_5_<judge>/`，已有旧版结果可继续单独查看。
* 每批完成后立即写入 `results/.../*_progress.jsonl` 和全局去重缓存 `_global_cache.jsonl`，随时中断重跑均自动跳过已完成条目。
* 每个模型/噪声目录下自动输出 `*_gpt-6.1-sol_score.xlsx` 和原版同格式 `*_gpt-6.1-sol_rating.json`。
* 运行 `python summarize_results.py` 后在结果根目录生成 `summary_all.csv` 和 `summary_pivot_overall.xlsx`。
