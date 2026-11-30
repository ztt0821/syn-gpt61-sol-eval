#!/usr/bin/env python3
"""
SYN Benchmark Re-Evaluation Runner (gpt-6.1-sol)
================================================
面向零基础同伴的一键并发评估脚本：
- 读取 .env 配置（只需填写 API_KEY / API_BASE_URL / 并发数 / BATCH_SIZE）
- 支持 BATCH_SIZE=5（一次 System Prompt 评 5 条，输入费用直降 ~76%），解析失败自动降级单条补跑
- 支持全局去重缓存（相同 question + answer + prediction 自动复用分数，不重复扣费）
- 支持 --dry-run 预览任务清单、--smoke-test 5 先小规模试跑 5 条
- 多线程并发请求 + 指数退避自动重试（自动处理 429 限流与超时）
- 每完成 1 条立即写入本地 JSONL 断点文件，随时 Ctrl+C 中断不丢进度
- 每个 Excel 跑完后自动输出 *_score.xlsx 与 MMBench-Video 同格式 *_rating.json
"""

from __future__ import annotations

import argparse
import ast
import hashlib
import json
import os
import re
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from dotenv import load_dotenv
from tqdm import tqdm

try:
    from openai import OpenAI
except ImportError:
    OpenAI = None  # type: ignore[assignment,misc]

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data" / "syn_predictions"
PROMPTS_DIR = ROOT / "prompts"
RESULTS_ROOT = ROOT / "results"

# 与原版 VLMEvalKit / MMBench-Video 完全一致的维度映射
MMV_DIMENSIONS: dict[str, list[str]] = {
    "CP": ["Video Topic", "Video Emotion", "Video Scene", "Video Style"],
    "FP-S": [
        "OCR",
        "Object Recognition",
        "Attribute Recognition",
        "Event Recognition",
        "Human Motion",
        "Counting",
    ],
    "FP-C": ["Spatial Relationship", "Human-object Interaction", "Human Interaction"],
    "HL": ["Hallucination"],
    "LR": ["Structuralized Image-Text Understanding", "Mathematical Calculation"],
    "AR": ["Physical Property", "Function Reasoning", "Identity Reasoning"],
    "RR": ["Natural Relation", "Physical Relation", "Social Relation"],
    "CSR": ["Common Sense Reasoning"],
    "TR": ["Counterfactual Reasoning", "Causal Reasoning", "Future Prediction"],
}
L3_DIMS: list[str] = [d for dims in MMV_DIMENSIONS.values() for d in dims]
MMV_DIMENSIONS["Perception"] = [d for k in ("CP", "FP-C", "FP-S", "HL") for d in MMV_DIMENSIONS[k]]
MMV_DIMENSIONS["Reasoning"] = [d for k in ("LR", "AR", "RR", "CSR", "TR") for d in MMV_DIMENSIONS[k]]
MMV_DIMENSIONS["Overall"] = MMV_DIMENSIONS["Perception"] + MMV_DIMENSIONS["Reasoning"]


def as_text(val: Any) -> str:
    if val is None:
        return ""
    if isinstance(val, float) and np.isnan(val):
        return ""
    return str(val).strip()


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def is_failed_inference(prediction: str) -> bool:
    return (
        prediction.startswith("Failed to obtain answer via API.")
        or "Video inference failed:" in prediction
    )


def build_single_user_prompt(question: str, answer: str, prediction: str, prompt_mode: str) -> str:
    if prompt_mode == "real_0_5":
        return (
            f"Question: {question}\n"
            f"Ground truth: {answer}\n"
            f"Prediction: {prediction}\n"
            f"Score:"
        )
    return (
        f"Question: {question}\n"
        f"Groundtruth answer: {answer}\n"
        f"Candidate answer: {prediction}\n"
        f"Your response: "
    )


def build_batch_system_prompt(base_system_prompt: str, max_score: int) -> str:
    addendum = (
        "\n\nBATCH EVALUATION MODE (OVERRIDES SINGLE-INTEGER OUTPUT FORMAT ONLY)\n"
        "You will be given multiple independent items labeled with unique string IDs. "
        "Apply the exact rubric above independently to each item without letting one item's score influence another.\n"
        f"Return ONLY a single valid JSON object mapping each item ID to its integer score (0 to {max_score}), "
        "with NO markdown fences, NO commentary, and NO extra keys:\n"
        '{"scores": {"<id_1>": 5, "<id_2>": 0}}'
    )
    return base_system_prompt.rstrip() + addendum


def build_batch_user_prompt(items: list[dict[str, str]], prompt_mode: str) -> str:
    blocks = []
    for item in items:
        body = build_single_user_prompt(
            item["question"], item["answer"], item["prediction"], prompt_mode
        )
        blocks.append(f"=== ITEM id={item['row_id']} ===\n{body}")
    return "\n\n".join(blocks)


def parse_single_score(raw_text: str, max_score: int) -> int:
    text = raw_text.strip()
    m = re.fullmatch(rf"\s*([0-{max_score}])\s*", text)
    if m:
        return int(m.group(1))
    m2 = re.fullmatch(rf"(?i)(?:score\s*[:=]\s*)?\*?\*?([0-{max_score}])\*?\*?\.?", text)
    if m2:
        return int(m2.group(1))
    raise ValueError(f"Judge 返回格式不是 0-{max_score} 的单个整数: {raw_text!r}")


def parse_batch_scores(raw_text: str, expected_ids: list[str], max_score: int) -> dict[str, int]:
    text = raw_text.strip()
    # 兼容模型偶尔输出 ```json ... ``` 围栏
    fence = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", text, flags=re.DOTALL)
    if fence:
        text = fence.group(1).strip()
    else:
        brace_start = text.find("{")
        brace_end = text.rfind("}")
        if brace_start != -1 and brace_end > brace_start:
            text = text[brace_start : brace_end + 1]

    obj = json.loads(text)
    if not isinstance(obj, dict):
        raise ValueError("Batch 返回不是 JSON 对象")
    mapping = obj.get("scores", obj)
    if not isinstance(mapping, dict):
        raise ValueError("Batch 返回的 scores 字段不是字典")

    parsed: dict[str, int] = {}
    for eid in expected_ids:
        if eid not in mapping:
            raise ValueError(f"Batch 返回缺少 id={eid}")
        val = mapping[eid]
        if isinstance(val, bool) or not isinstance(val, int) or not (0 <= val <= max_score):
            raise ValueError(f"Batch 中 id={eid} 的分数无效: {val!r}")
        parsed[eid] = val
    return parsed


def compute_dimension_rating(df: pd.DataFrame) -> dict[str, dict[str, str]]:
    coarse_rating: dict[str, list[float]] = {k: [] for k in MMV_DIMENSIONS}
    fine_rating: dict[str, list[float]] = {k: [] for k in L3_DIMS}

    for _, row in df.iterrows():
        score = row.get("score")
        if score is None or (isinstance(score, float) and np.isnan(score)):
            score_val = -1.0
        else:
            score_val = float(score)

        raw_dim = row.get("dimensions")
        if isinstance(raw_dim, list):
            cates = raw_dim
        else:
            try:
                cates = ast.literal_eval(str(raw_dim))
            except Exception:
                cates = []

        for c in cates:
            if c in fine_rating:
                fine_rating[c].append(score_val)
        for d, members in MMV_DIMENSIONS.items():
            if any(x in members for x in cates):
                coarse_rating[d].append(score_val)

    def fmt_mean(vals: list[float], valid_only: bool) -> str:
        arr = [x for x in vals if x >= 0] if valid_only else [max(x, 0.0) for x in vals]
        if not arr:
            return "NaN"
        return f"{float(np.mean(arr)):.2f}"

    return {
        "coarse_all": {k: fmt_mean(v, False) for k, v in coarse_rating.items()},
        "coarse_valid": {k: fmt_mean(v, True) for k, v in coarse_rating.items()},
        "fine_all": {k: fmt_mean(v, False) for k, v in fine_rating.items()},
        "fine_valid": {k: fmt_mean(v, True) for k, v in fine_rating.items()},
    }


def load_jsonl_map(path: Path, key_field: str) -> dict[str, dict[str, Any]]:
    cache: dict[str, dict[str, Any]] = {}
    if not path.exists():
        return cache
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
                key = str(rec[key_field])
                cache[key] = rec
            except Exception:
                continue
    return cache


def discover_tasks(models_filter: list[str] | None, run_ratios: str) -> list[Path]:
    if not DATA_DIR.exists():
        raise FileNotFoundError(f"未找到预测数据目录: {DATA_DIR}")
    files = sorted(DATA_DIR.rglob("*.xlsx"))
    selected: list[Path] = []
    for p in files:
        rel = p.relative_to(DATA_DIR)
        if len(rel.parts) != 3:
            continue
        model, cond, fname = rel.parts
        if models_filter and model not in models_filter:
            continue
        if run_ratios != "all":
            if cond != "origin" and f"_{run_ratios}.xlsx" not in fname:
                continue
        selected.append(p)
    return selected


def sanitize_model_tag(model_name: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]+", "_", model_name)


def score_single_item(
    client: OpenAI,
    judge_model: str,
    system_prompt: str,
    user_prompt: str,
    temperature: float,
    reasoning_effort: str,
    max_score: int,
    max_retries: int,
) -> tuple[int | None, str, str]:
    kwargs: dict[str, Any] = {
        "model": judge_model,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
        "temperature": temperature,
    }
    if reasoning_effort and reasoning_effort.lower() != "none":
        kwargs["reasoning_effort"] = reasoning_effort

    last_err = ""
    for attempt in range(1, max_retries + 1):
        try:
            resp = client.chat.completions.create(**kwargs)
            content = (resp.choices[0].message.content or "").strip()
            score = parse_single_score(content, max_score)
            return score, "ok", content
        except Exception as exc:
            last_err = f"{type(exc).__name__}: {exc}"
            if attempt < max_retries:
                time.sleep(min(2.0 ** attempt, 30.0))
    return None, f"error: {last_err[:300]}", ""


def score_batch_or_fallback(
    client: OpenAI,
    judge_model: str,
    single_system_prompt: str,
    batch_system_prompt: str,
    items: list[dict[str, str]],
    prompt_mode: str,
    temperature: float,
    reasoning_effort: str,
    max_score: int,
    max_retries: int,
) -> list[dict[str, Any]]:
    # 单条直接走单条模式
    if len(items) == 1:
        it = items[0]
        up = build_single_user_prompt(it["question"], it["answer"], it["prediction"], prompt_mode)
        score, status, raw = score_single_item(
            client, judge_model, single_system_prompt, up, temperature, reasoning_effort, max_score, max_retries
        )
        return [{
            "row_id": it["row_id"],
            "pred_hash": it["pred_hash"],
            "score": score,
            "score_status": status,
            "raw_response": raw,
        }]

    # 多条打包模式
    expected_ids = [it["row_id"] for it in items]
    user_prompt = build_batch_user_prompt(items, prompt_mode)
    kwargs: dict[str, Any] = {
        "model": judge_model,
        "messages": [
            {"role": "system", "content": batch_system_prompt},
            {"role": "user", "content": user_prompt},
        ],
        "temperature": temperature,
    }
    if reasoning_effort and reasoning_effort.lower() != "none":
        kwargs["reasoning_effort"] = reasoning_effort

    batch_attempts = min(max_retries, 3)
    for attempt in range(1, batch_attempts + 1):
        try:
            resp = client.chat.completions.create(**kwargs)
            content = (resp.choices[0].message.content or "").strip()
            parsed = parse_batch_scores(content, expected_ids, max_score)
            return [
                {
                    "row_id": it["row_id"],
                    "pred_hash": it["pred_hash"],
                    "score": parsed[it["row_id"]],
                    "score_status": "ok_batch",
                    "raw_response": str(parsed[it["row_id"]]),
                }
                for it in items
            ]
        except Exception:
            if attempt < batch_attempts:
                time.sleep(min(2.0 ** attempt, 20.0))

    # 若整批多次重试仍解析失败或漏条，自动降级为单条逐个补跑，确保零漏评、零错位
    fallback_out: list[dict[str, Any]] = []
    for it in items:
        up = build_single_user_prompt(it["question"], it["answer"], it["prediction"], prompt_mode)
        score, status, raw = score_single_item(
            client, judge_model, single_system_prompt, up, temperature, reasoning_effort, max_score, max_retries
        )
        if status == "ok":
            status = "ok_fallback_single"
        fallback_out.append({
            "row_id": it["row_id"],
            "pred_hash": it["pred_hash"],
            "score": score,
            "score_status": status,
            "raw_response": raw,
        })
    return fallback_out


def evaluate_file(
    xlsx_path: Path,
    out_dir: Path,
    client: OpenAI,
    judge_model: str,
    single_system_prompt: str,
    batch_system_prompt: str,
    prompt_mode: str,
    temperature: float,
    reasoning_effort: str,
    concurrency: int,
    batch_size: int,
    max_retries: int,
    global_cache: dict[str, int] | None,
    global_cache_path: Path | None,
    global_lock: threading.Lock,
    limit_rows: int | None = None,
) -> dict[str, Any]:
    max_score = 5 if prompt_mode == "real_0_5" else 3
    judge_tag = sanitize_model_tag(judge_model)
    stem = xlsx_path.stem
    out_dir.mkdir(parents=True, exist_ok=True)

    progress_path = out_dir / f"{stem}_{judge_tag}_progress.jsonl"
    score_xlsx_path = out_dir / f"{stem}_{judge_tag}_score.xlsx"
    rating_json_path = out_dir / f"{stem}_{judge_tag}_rating.json"

    df = pd.read_excel(xlsx_path)
    if limit_rows is not None:
        df = df.iloc[:limit_rows].copy()

    file_cache = load_jsonl_map(progress_path, "row_id")
    file_lock = threading.Lock()

    results: dict[str, dict[str, Any]] = {}
    pending_items: list[dict[str, str]] = []
    cache_hits = 0

    for row_pos, row in df.iterrows():
        row_id = str(row.get("index", row_pos))
        question = as_text(row.get("question"))
        answer = as_text(row.get("answer"))
        prediction = as_text(row.get("prediction"))
        pred_hash = sha256_text(f"{question}\n{answer}\n{prediction}")

        cached = file_cache.get(row_id)
        if cached and cached.get("pred_hash") == pred_hash and isinstance(cached.get("score"), int):
            results[row_id] = cached
            cache_hits += 1
            continue

        if is_failed_inference(prediction):
            results[row_id] = {
                "row_id": row_id,
                "pred_hash": pred_hash,
                "score": None,
                "score_status": "inference_failed",
                "raw_response": "",
            }
            continue

        if not prediction:
            results[row_id] = {
                "row_id": row_id,
                "pred_hash": pred_hash,
                "score": None,
                "score_status": "missing_prediction",
                "raw_response": "",
            }
            continue

        if global_cache is not None and pred_hash in global_cache:
            rec = {
                "row_id": row_id,
                "pred_hash": pred_hash,
                "score": global_cache[pred_hash],
                "score_status": "global_cache_hit",
                "raw_response": str(global_cache[pred_hash]),
            }
            results[row_id] = rec
            cache_hits += 1
            continue

        pending_items.append({
            "row_id": row_id,
            "pred_hash": pred_hash,
            "question": question,
            "answer": answer,
            "prediction": prediction,
        })

    # 将待评测条目按 batch_size 切分；同批内避免相同 row_id（已保证）
    batches = [pending_items[i : i + batch_size] for i in range(0, len(pending_items), batch_size)]

    if batches:
        with progress_path.open("a", encoding="utf-8") as prog_f:
            with ThreadPoolExecutor(max_workers=concurrency) as pool:
                future_map = {
                    pool.submit(
                        score_batch_or_fallback,
                        client,
                        judge_model,
                        single_system_prompt,
                        batch_system_prompt,
                        batch,
                        prompt_mode,
                        temperature,
                        reasoning_effort,
                        max_score,
                        max_retries,
                    ): batch
                    for batch in batches
                }
                desc = f"{xlsx_path.parent.parent.name}/{xlsx_path.parent.name}"
                pbar = tqdm(total=len(pending_items), desc=desc, leave=False)
                for fut in as_completed(future_map):
                    batch_recs = fut.result()
                    for rec in batch_recs:
                        results[rec["row_id"]] = rec
                        if isinstance(rec.get("score"), int):
                            with file_lock:
                                prog_f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                                prog_f.flush()
                            if global_cache is not None and global_cache_path is not None:
                                with global_lock:
                                    if rec["pred_hash"] not in global_cache:
                                        global_cache[rec["pred_hash"]] = rec["score"]
                                        with global_cache_path.open("a", encoding="utf-8") as gf:
                                            gf.write(
                                                json.dumps(
                                                    {"pred_hash": rec["pred_hash"], "score": rec["score"]},
                                                    ensure_ascii=False,
                                                )
                                                + "\n"
                                            )
                    pbar.update(len(batch_recs))
                pbar.close()

    scores_col, status_col, raw_col = [], [], []
    for row_pos, row in df.iterrows():
        row_id = str(row.get("index", row_pos))
        rec = results.get(row_id, {})
        scores_col.append(rec.get("score"))
        status_col.append(rec.get("score_status", "unknown"))
        raw_col.append(rec.get("raw_response", ""))

    df["score"] = scores_col
    df["score_status"] = status_col
    df["raw_response"] = raw_col

    if limit_rows is None:
        df.to_excel(score_xlsx_path, index=False)
        rating = compute_dimension_rating(df)
        rating_json_path.write_text(
            json.dumps(rating, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )
    else:
        rating = compute_dimension_rating(df)

    valid_cnt = int(df["score"].notna().sum())
    err_cnt = sum(1 for s in status_col if str(s).startswith("error:"))
    return {
        "file": str(xlsx_path.relative_to(DATA_DIR)),
        "total": len(df),
        "valid": valid_cnt,
        "cached": cache_hits,
        "api_items": len(pending_items),
        "errors": err_cnt,
        "overall": rating["coarse_valid"]["Overall"],
    }


def str_to_bool(val: str) -> bool:
    return val.strip().lower() in ("1", "true", "yes", "on")


def main() -> None:
    load_dotenv(ROOT / ".env", override=False)

    parser = argparse.ArgumentParser(description="使用 gpt-6.1-sol 重新评估 ViNoiseBench-Syn 全部结果")
    parser.add_argument("--api-base-url", default=os.getenv("API_BASE_URL", "https://hapiopen.cc/v1"))
    parser.add_argument("--api-key", default=os.getenv("API_KEY", ""))
    parser.add_argument("--judge-model", default=os.getenv("JUDGE_MODEL", "gpt-6.1-sol"))
    parser.add_argument("--temperature", type=float, default=float(os.getenv("TEMPERATURE", "0")))
    parser.add_argument("--reasoning-effort", default=os.getenv("REASONING_EFFORT", "medium"))
    parser.add_argument("--concurrency", type=int, default=int(os.getenv("CONCURRENCY", "16")))
    parser.add_argument(
        "--batch-size",
        type=int,
        default=int(os.getenv("BATCH_SIZE", "5")),
        help="每次 API 请求打包评测的题目条数（默认 5，设为 1 即逐条评测）",
    )
    parser.add_argument("--max-retries", type=int, default=int(os.getenv("MAX_RETRIES", "5")))
    parser.add_argument("--timeout", type=float, default=float(os.getenv("REQUEST_TIMEOUT", "180")))
    parser.add_argument(
        "--prompt-mode",
        choices=["real_0_5", "syn_0_3"],
        default=os.getenv("PROMPT_MODE", "real_0_5"),
        help="real_0_5=与REAL一致的0-5分prompt（默认）；syn_0_3=原版MMBench-Video 0-3分prompt",
    )
    parser.add_argument(
        "--ratios",
        default=os.getenv("RUN_RATIOS", "0.9"),
        help="0.9=仅主实验(origin+0.9)；all=包含Qwen2.5-VL-3B的0.3/0.6全部文件",
    )
    parser.add_argument(
        "--models",
        default=os.getenv("MODELS", ""),
        help="可选，指定只跑部分模型，英文逗号分隔，如 Chat-UniVi-7B,GPT4o_20240806",
    )
    parser.add_argument(
        "--no-global-cache",
        action="store_true",
        default=not str_to_bool(os.getenv("ENABLE_GLOBAL_CACHE", "true")),
        help="关闭跨文件全局去重缓存",
    )
    parser.add_argument("--dry-run", action="store_true", help="仅打印待跑文件数与预计请求数，不调用 API")
    parser.add_argument(
        "--smoke-test",
        type=int,
        default=0,
        help="先拿第 1 个文件的前 N 条试跑（如 --smoke-test 5），验证 API 配置与批量解析是否正常",
    )
    args = parser.parse_args()

    if args.batch_size < 1 or args.batch_size > 20:
        parser.error("--batch-size 建议设置在 1 到 20 之间（推荐 5）")

    models_filter = [m.strip() for m in args.models.split(",") if m.strip()] or None
    tasks = discover_tasks(models_filter, args.ratios)
    if not tasks:
        print("未匹配到任何待评估 Excel 文件，请检查 --models 或 --ratios 参数。", file=sys.stderr)
        sys.exit(1)

    max_score = 5 if args.prompt_mode == "real_0_5" else 3
    prompt_file = (
        PROMPTS_DIR / "real_judge_prompt_0_5.txt"
        if args.prompt_mode == "real_0_5"
        else PROMPTS_DIR / "syn_mmbench_prompt_0_3.txt"
    )
    single_system_prompt = prompt_file.read_text(encoding="utf-8").strip()
    batch_system_prompt = build_batch_system_prompt(single_system_prompt, max_score)

    est_items = len(tasks) * 1998
    est_calls = (est_items + args.batch_size - 1) // args.batch_size

    print("=" * 70)
    print(f"Judge 模型      : {args.judge_model}")
    print(f"Prompt 模式     : {args.prompt_mode} ({prompt_file.name})")
    print(f"API Base URL    : {args.api_base_url}")
    print(f"Reasoning Effort: {args.reasoning_effort} | Temperature: {args.temperature}")
    print(f"并发线程数      : {args.concurrency} | 每批打包条数(BATCH_SIZE): {args.batch_size}")
    print(f"全局去重缓存    : {'开启' if not args.no_global_cache else '关闭'} | 最大重试: {args.max_retries}")
    print(f"待评估文件数    : {len(tasks)} 个 (ratios={args.ratios})")
    print(f"预计总题目数    : ~{est_items:,} 条 -> 约 {est_calls:,} 次 API 调用（去重后更少）")
    print("=" * 70)

    if args.dry_run:
        by_model: dict[str, int] = {}
        for p in tasks:
            m = p.relative_to(DATA_DIR).parts[0]
            by_model[m] = by_model.get(m, 0) + 1
        for m, c in sorted(by_model.items()):
            print(f"  - {m}: {c} 个文件")
        return

    api_key = args.api_key.strip()
    if not api_key or "请在这里填入" in api_key:
        print(
            "\n[错误] 尚未配置有效的 API_KEY！\n"
            "请先将 .env.example 复制为 .env，并填入你的 API_KEY 和 API_BASE_URL。\n",
            file=sys.stderr,
        )
        sys.exit(1)

    if OpenAI is None:
        print("\n[错误] 尚未安装 openai 库，请先运行: pip install -r requirements.txt\n", file=sys.stderr)
        sys.exit(1)

    client = OpenAI(
        base_url=args.api_base_url.rstrip("/"),
        api_key=api_key,
        timeout=args.timeout,
        max_retries=0,
    )

    out_root = RESULTS_ROOT / f"{args.prompt_mode}_{sanitize_model_tag(args.judge_model)}"
    out_root.mkdir(parents=True, exist_ok=True)

    global_lock = threading.Lock()
    global_cache: dict[str, int] | None = None
    global_cache_path: Path | None = None
    if not args.no_global_cache:
        global_cache_path = out_root / "_global_cache.jsonl"
        raw_gc = load_jsonl_map(global_cache_path, "pred_hash")
        global_cache = {
            k: int(v["score"]) for k, v in raw_gc.items() if isinstance(v.get("score"), int)
        }
        if global_cache:
            print(f"已加载全局去重缓存: {len(global_cache):,} 条")

    if args.smoke_test > 0:
        sample = tasks[0]
        rel = sample.relative_to(DATA_DIR)
        smoke_dir = out_root / "_smoke_test"
        print(f"\n[试跑模式] 使用 {rel} 的前 {args.smoke_test} 条（BATCH_SIZE={args.batch_size}）测试 API...")
        info = evaluate_file(
            xlsx_path=sample,
            out_dir=smoke_dir,
            client=client,
            judge_model=args.judge_model,
            single_system_prompt=single_system_prompt,
            batch_system_prompt=batch_system_prompt,
            prompt_mode=args.prompt_mode,
            temperature=args.temperature,
            reasoning_effort=args.reasoning_effort,
            concurrency=min(args.concurrency, max(1, args.smoke_test // args.batch_size + 1)),
            batch_size=args.batch_size,
            max_retries=args.max_retries,
            global_cache=None,  # 试跑不污染全局缓存
            global_cache_path=None,
            global_lock=global_lock,
            limit_rows=args.smoke_test,
        )
        print(f"[试跑完成] {json.dumps(info, ensure_ascii=False)}")
        if info["errors"] > 0:
            print("[警告] 试跑存在报错，请检查 API_BASE_URL / API_KEY / REASONING_EFFORT 设置。", file=sys.stderr)
            sys.exit(1)
        print("[成功] API 连通性与批量评分解析正常，现在可以去掉 --smoke-test 正式运行！")
        return

    total_errors = 0
    for idx, xlsx_path in enumerate(tasks, 1):
        rel = xlsx_path.relative_to(DATA_DIR)
        model, cond, _ = rel.parts
        out_dir = out_root / model / cond
        t0 = time.monotonic()
        info = evaluate_file(
            xlsx_path=xlsx_path,
            out_dir=out_dir,
            client=client,
            judge_model=args.judge_model,
            single_system_prompt=single_system_prompt,
            batch_system_prompt=batch_system_prompt,
            prompt_mode=args.prompt_mode,
            temperature=args.temperature,
            reasoning_effort=args.reasoning_effort,
            concurrency=args.concurrency,
            batch_size=args.batch_size,
            max_retries=args.max_retries,
            global_cache=global_cache,
            global_cache_path=global_cache_path,
            global_lock=global_lock,
        )
        elapsed = time.monotonic() - t0
        total_errors += info["errors"]
        print(
            f"[{idx:3d}/{len(tasks)}] {rel} | valid={info['valid']}/{info['total']} "
            f"| cached={info['cached']} | api={info['api_items']} | errors={info['errors']} "
            f"| Overall={info['overall']} | {elapsed:.1f}s",
            flush=True,
        )

    print("\n全部任务已执行完毕！请运行 `python summarize_results.py` 生成汇总总表。")
    if total_errors > 0:
        print(f"[提示] 有 {total_errors} 条请求失败；直接重新运行 `python run_eval.py` 即可自动只补跑失败项。")


if __name__ == "__main__":
    main()
