# ViNoiseBench-Syn 重新评估工具包（gpt-6.1-sol）

本压缩包已经内置了 **全部 SYN 原始模型预测文件（Excel）**、**评分 Prompt** 和 **一键并发批量评估脚本**。
不需要 GPU、不需要下载视频、不需要装 PyTorch，只需要配置好 API Key 和并发数就能直接跑起来。

> **省钱提速特性（默认已开启）**：
> - **`BATCH_SIZE=5`**：每次请求带 1 次 System Prompt 同时评 5 条，API 调用次数从 73.7 万次降至约 **14.7 万次**，输入 Token 直降约 **76%**；如果某批返回格式异常，脚本会自动降级为单条重跑，零漏评、零错位。
> - **全局去重缓存（`ENABLE_GLOBAL_CACHE=true`）**：跨噪声/跨文件完全相同的 `(question, answer, prediction)` 自动复用已有分数，不重复调用 API。

---

## 一、三步快速启动

### 第 1 步：安装 Python 依赖（Python 3.9+）
在当前目录打开终端（Windows 用 PowerShell / CMD，Mac 用终端），运行：

```bash
pip install -r requirements.txt
```

### 第 2 步：配置 API、并发数和批大小
把 `.env.example` 复制一份，重命名为 `.env`，用记事本或 VS Code 打开并修改以下几项：

```ini
API_BASE_URL=https://hapiopen.cc/v1
API_KEY=填入你的真实API_KEY
JUDGE_MODEL=gpt-6.1-sol
REASONING_EFFORT=medium
CONCURRENCY=16
BATCH_SIZE=5
```

> **提示**：
> - `CONCURRENCY` 是并发线程数，建议先设 `8` 或 `16`，如果接口不限流可以调到 `32` 提速；如果频繁报 429 限流，调小到 `4` 或 `8`。
> - `BATCH_SIZE` 默认 `5`（可改成 `1`、`5`、`10`）；设为 `1` 即退回逐条评测。
> - 如果你用的 API 中转站不支持 `reasoning_effort` 参数（试跑时报错 400），把 `REASONING_EFFORT=medium` 改成 `REASONING_EFFORT=none` 即可。

### 第 3 步：先试跑 5 条，确认无误后正式开跑

1. **预览任务清单（不花钱、不调用 API）**：
   ```bash
   python run_eval.py --dry-run
   ```
2. **先试跑 5 条测试 API 连通性和批量 JSON 解析**：
   ```bash
   python run_eval.py --smoke-test 5
   ```
   看到 `[成功] API 连通性与批量评分解析正常` 后，就可以正式开跑！
3. **正式全量开跑**：
   ```bash
   python run_eval.py
   ```
4. **随时汇总已完成的结果（生成总表 CSV 和 Excel）**：
   ```bash
   python summarize_results.py
   ```

---

## 二、断点续跑 & 分批跑（放心中断）

* **随时可中断**：每批完成后立即把逐条结果追加写入 `results/.../*_progress.jsonl` 和全局缓存 `_global_cache.jsonl`。随时按 `Ctrl+C` 停止或断网重启，重新运行 `python run_eval.py` 会**自动跳过所有已跑完的条目**，绝不重复扣费。
* **失败自动补跑**：如果个别题目因为网络抖动失败，直接再次运行 `python run_eval.py` 即可自动只补跑失败项。
* **按模型分批跑（或多人并行分摊）**：
  ```bash
  # 例如只跑这 2 个模型
  python run_eval.py --models Chat-UniVi-7B,GPT4o_20240806
  ```

---

## 三、压缩包内置数据清单（`data/syn_predictions/`）

已从原 `syn_gpt_outputs.zip` 中清理掉旧的 GPT-4o 评分文件、临时缓存和重复嵌套目录，保留全部 **10 个模型**的干净原始预测 Excel（每个文件约 1,998 道题）：

| 模型 | 主实验文件数（`origin` + `0.9`） | 说明 |
|---|---:|---|
| `Chat-UniVi-7B` | 37 | `origin` + 36 种噪声 |
| `Chat-UniVi-7B-v1.5` | 37 | `origin` + 36 种噪声 |
| `GPT4o_20240806` | 37 | `origin` + 36 种噪声 |
| `LLaMA-VID-7B` | 37 | `origin` + 36 种噪声 |
| `PLLaVA-13B` | 37 | `origin` + 36 种噪声 |
| `PLLaVA-7B` | 38 | `origin` + 36 种噪声 + `random_pixel` |
| `Qwen2.5-VL-3B-Instruct` | 35 | 原包缺 `h265_artifacts`/`impulse`；另含 66 个 `0.3`/`0.6` 消融文件 |
| `Video-ChatGPT` | 37 | `origin` + 36 种噪声 |
| `Video-LLaVA-7B-HF` | 37 | `origin` + 36 种噪声 |
| `VideoChat2-HD` | 37 | `origin` + 36 种噪声 |
| **合计** | **369 个主实验文件** | 默认 `BATCH_SIZE=5` 约 14.7 万次调用（全局去重后更少）；加 `--ratios all` 共 435 个文件 |

---

## 四、输出结果说明（`results/`）

运行后会在 `results/real_0_5_gpt-6.1-sol/<模型>/<噪声类型>/` 下生成 3 类文件：
1. `*_gpt-6.1-sol_progress.jsonl`：逐条断点缓存文件（**请勿手动删除**，用于断点续跑）。
2. `*_gpt-6.1-sol_score.xlsx`：保留原表全部列，新增 `score`（0–5 整数）、`score_status`、`raw_response` 列。
3. `*_gpt-6.1-sol_rating.json`：与原版 SYN / MMBench-Video 格式完全一致的维度汇总 JSON（含 `coarse_all`、`coarse_valid`、`fine_all`、`fine_valid`）。

运行 `python summarize_results.py` 后，还会在 `results/real_0_5_gpt-6.1-sol/` 根目录生成：
* `summary_all.csv`：所有模型×噪声条件的完整维度明细表；
* `summary_pivot_overall.xlsx`：模型×噪声条件的 Overall 透视总表。

---

## 五、关于评分 Prompt 模式（`PROMPT_MODE`）

* 默认 `PROMPT_MODE=real_0_5`：使用 `prompts/real_judge_prompt_0_5.txt`（与 ViNoiseBench-Real 完全一致的 0–5 分 Judge Prompt，便于 Syn 与 Real 直接对齐）。
* 如需改回原版 MMBench-Video 的 0–3 分 Prompt，在 `.env` 中设置 `PROMPT_MODE=syn_0_3` 即可，输出会自动隔离在单独目录，不会覆盖。
