#!/usr/bin/env python3
"""ViNoiseBench-Syn evaluation. Default: active Codex session. Optional API: run_eval.py api."""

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
from typing import TYPE_CHECKING, Any

import numpy as np
import pandas as pd

from judge_input import build_single_user_prompt, read_system_prompt

if TYPE_CHECKING:
    from openai import OpenAI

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


def parse_score(raw_text: str, max_score: int) -> int:
    text = raw_text.strip()
    m = re.fullmatch(rf"\s*([0-{max_score}])\s*", text)
    if m:
        return int(m.group(1))
    # 兼容极少数带 "Score: 4" 或 "**4**" 的回复
    m2 = re.fullmatch(rf"(?i)(?:score\s*[:=]\s*)?\*?\*?([0-{max_score}])\*?\*?\.?", text)
    if m2:
        return int(m2.group(1))
    raise ValueError(f"Judge 返回格式不是 0-{max_score} 的单个整数: {raw_text!r}")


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


def load_progress(progress_path: Path) -> dict[str, dict[str, Any]]:
    cache: dict[str, dict[str, Any]] = {}
    if not progress_path.exists():
        return cache
    with progress_path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
                key = str(rec["row_id"])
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
            # 保留 origin 以及指定 ratio（默认 0.9）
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
            score = parse_score(content, max_score)
            return score, "ok", content
        except Exception as exc:
            last_err = f"{type(exc).__name__}: {exc}"
            if attempt < max_retries:
                sleep_sec = min(2.0 ** attempt, 30.0)
                time.sleep(sleep_sec)
    return None, f"error: {last_err[:300]}", ""


def evaluate_file(
    xlsx_path: Path,
    out_dir: Path,
    client: OpenAI,
    judge_model: str,
    system_prompt: str,
    prompt_mode: str,
    temperature: float,
    reasoning_effort: str,
    concurrency: int,
    max_retries: int,
    limit_rows: int | None = None,
) -> dict[str, Any]:
    from tqdm import tqdm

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

    cache = load_progress(progress_path)
    lock = threading.Lock()

    # 准备待评测条目
    results: dict[str, dict[str, Any]] = {}
    pending_jobs: list[tuple[str, str, str]] = []
    config_hash = sha256_text(json.dumps([
        str(client.base_url), judge_model, prompt_mode, system_prompt, temperature, reasoning_effort,
    ], ensure_ascii=False))

    for row_pos, row in df.iterrows():
        row_id = str(row.get("index", row_pos))
        question = as_text(row.get("question"))
        answer = as_text(row.get("answer"))
        prediction = as_text(row.get("prediction"))
        if prompt_mode == "syn_0_3":
            question, answer = row["question"], row["answer"]
            prediction = "" if pd.isna(row["prediction"]) else str(row["prediction"])
        user_prompt = build_single_user_prompt(question, answer, prediction, prompt_mode)
        pred_hash = sha256_text(config_hash + user_prompt)

        cached = cache.get(row_id)
        if cached and cached.get("pred_hash") == pred_hash and isinstance(cached.get("score"), int):
            results[row_id] = cached
            continue

        if prompt_mode == "real_0_5" and is_failed_inference(prediction):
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

        pending_jobs.append((row_id, pred_hash, user_prompt))

    if pending_jobs:
        with progress_path.open("a", encoding="utf-8") as prog_f:
            with ThreadPoolExecutor(max_workers=concurrency) as pool:
                future_map = {
                    pool.submit(
                        score_single_item,
                        client,
                        judge_model,
                        system_prompt,
                        user_prompt,
                        temperature,
                        reasoning_effort,
                        max_score,
                        max_retries,
                    ): (row_id, pred_hash)
                    for row_id, pred_hash, user_prompt in pending_jobs
                }
                desc = f"{xlsx_path.parent.parent.name}/{xlsx_path.parent.name}"
                for fut in tqdm(as_completed(future_map), total=len(future_map), desc=desc, leave=False):
                    row_id, pred_hash = future_map[fut]
                    score, status, raw = fut.result()
                    rec = {
                        "row_id": row_id,
                        "pred_hash": pred_hash,
                        "score": score,
                        "score_status": status,
                        "raw_response": raw,
                    }
                    results[row_id] = rec
                    if isinstance(score, int):
                        with lock:
                            prog_f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                            prog_f.flush()

    scores_col = []
    status_col = []
    raw_col = []
    for row_pos, row in df.iterrows():
        row_id = str(row.get("index", row_pos))
        rec = results.get(row_id, {})
        scores_col.append(rec.get("score"))
        status_col.append(rec.get("score_status", "unknown"))
        raw_col.append(rec.get("raw_response", ""))

    df["score"] = scores_col
    valid_cnt = sum(score is not None and score >= 0 for score in scores_col)
    if prompt_mode == "syn_0_3":
        df["score"] = df["score"].fillna(-1).astype(int)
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

    err_cnt = sum(1 for s in status_col if str(s).startswith("error:"))
    return {
        "file": str(xlsx_path.relative_to(DATA_DIR)),
        "total": len(df),
        "valid": valid_cnt,
        "errors": err_cnt,
        "overall": rating["coarse_valid"]["Overall"],
    }


def main() -> None:
    from dotenv import load_dotenv
    try:
        from openai import OpenAI
    except ImportError:
        OpenAI = None

    load_dotenv(ROOT / ".env", override=False)

    parser = argparse.ArgumentParser(description="使用 gpt-6.1-sol 重新评估 ViNoiseBench-Syn 全部结果")
    parser.add_argument("--api-base-url", default=os.getenv("API_BASE_URL", "https://hapiopen.cc/v1"))
    parser.add_argument("--api-key", default=os.getenv("API_KEY", ""))
    parser.add_argument("--judge-model", default=os.getenv("JUDGE_MODEL", "gpt-6.1-sol"))
    parser.add_argument("--temperature", type=float, default=float(os.getenv("TEMPERATURE", "0")))
    parser.add_argument("--reasoning-effort", default=os.getenv("REASONING_EFFORT", "medium"))
    parser.add_argument("--concurrency", type=int, default=int(os.getenv("CONCURRENCY", "16")))
    parser.add_argument("--max-retries", type=int, default=int(os.getenv("MAX_RETRIES", "5")))
    parser.add_argument("--timeout", type=float, default=float(os.getenv("REQUEST_TIMEOUT", "180")))
    parser.add_argument(
        "--prompt-mode",
        choices=["real_0_5", "syn_0_3"],
        default=os.getenv("PROMPT_MODE", "syn_0_3"),
        help="syn_0_3=原版MMBench-Video 0-3分prompt（默认）；real_0_5=Real 0-5分prompt",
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
    parser.add_argument("--dry-run", action="store_true", help="仅打印待跑文件数与预计请求数，不调用 API")
    parser.add_argument(
        "--smoke-test",
        type=int,
        default=0,
        help="先拿第 1 个文件的前 N 条试跑（如 --smoke-test 5），验证 API 配置是否正常",
    )
    args = parser.parse_args()

    models_filter = [m.strip() for m in args.models.split(",") if m.strip()] or None
    tasks = discover_tasks(models_filter, args.ratios)
    if not tasks:
        print("未匹配到任何待评估 Excel 文件，请检查 --models 或 --ratios 参数。", file=sys.stderr)
        sys.exit(1)

    prompt_file = (
        PROMPTS_DIR / "real_judge_prompt_0_5.txt"
        if args.prompt_mode == "real_0_5"
        else PROMPTS_DIR / "syn_mmbench_prompt_0_3.txt"
    )
    system_prompt = read_system_prompt(PROMPTS_DIR, args.prompt_mode)

    print("=" * 68)
    print(f"Judge 模型      : {args.judge_model}")
    print(f"Prompt 模式     : {args.prompt_mode} ({prompt_file.name})")
    print(f"API Base URL    : {args.api_base_url}")
    print(f"Reasoning Effort: {args.reasoning_effort} | Temperature: {args.temperature}")
    print(f"并发线程数      : {args.concurrency} | 最大重试: {args.max_retries}")
    print(f"待评估文件数    : {len(tasks)} 个 (ratios={args.ratios})")
    print("=" * 68)

    if args.dry_run:
        by_model: dict[str, int] = {}
        for p in tasks:
            m = p.relative_to(DATA_DIR).parts[0]
            by_model[m] = by_model.get(m, 0) + 1
        for m, c in sorted(by_model.items()):
            print(f"  - {m}: {c} 个文件")
        print(f"预计总题目数约 {len(tasks) * 1998:,} 条（实际按各文件行数及断点缓存扣减）。")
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

    if args.smoke_test > 0:
        sample = tasks[0]
        rel = sample.relative_to(DATA_DIR)
        smoke_dir = out_root / "_smoke_test"
        print(f"\n[试跑模式] 使用 {rel} 的前 {args.smoke_test} 条测试 API 连通性...")
        info = evaluate_file(
            xlsx_path=sample,
            out_dir=smoke_dir,
            client=client,
            judge_model=args.judge_model,
            system_prompt=system_prompt,
            prompt_mode=args.prompt_mode,
            temperature=args.temperature,
            reasoning_effort=args.reasoning_effort,
            concurrency=min(args.concurrency, args.smoke_test),
            max_retries=args.max_retries,
            limit_rows=args.smoke_test,
        )
        print(f"[试跑完成] {json.dumps(info, ensure_ascii=False)}")
        if info["errors"] > 0:
            print("[警告] 试跑存在报错，请检查 API_BASE_URL / API_KEY / REASONING_EFFORT 设置。", file=sys.stderr)
            sys.exit(1)
        print("[成功] API 连通性与评分解析正常，现在可以去掉 --smoke-test 正式运行！")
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
            system_prompt=system_prompt,
            prompt_mode=args.prompt_mode,
            temperature=args.temperature,
            reasoning_effort=args.reasoning_effort,
            concurrency=args.concurrency,
            max_retries=args.max_retries,
        )
        elapsed = time.monotonic() - t0
        total_errors += info["errors"]
        print(
            f"[{idx:3d}/{len(tasks)}] {rel} | valid={info['valid']}/{info['total']} "
            f"| errors={info['errors']} | Overall={info['overall']} | {elapsed:.1f}s",
            flush=True,
        )

    print("\n全部任务已执行完毕！请运行 `python summarize_results.py` 生成汇总总表。")
    if total_errors > 0:
        print(f"[提示] 有 {total_errors} 条请求失败；直接重新运行 `python run_eval.py` 即可自动只补跑失败项。")


if __name__ == "__main__":
    if sys.argv[1:2] == ["api"]:
        del sys.argv[1]
        main()
    else:
        from codex_eval import cli
        cli()
