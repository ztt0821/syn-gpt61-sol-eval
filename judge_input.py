"""Input templates and source-verified annotations for SYN evaluation."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path


ANNOTATION_PATH = Path(__file__).resolve().parent / "annotations" / "SYN_QA_annotations_1998.jsonl"
OPEN_TYPES = {"borderline_open", "strict_open"}


def load_annotations(path=ANNOTATION_PATH):
    annotations = {}
    with Path(path).open(encoding="utf-8") as source:
        for line in source:
            annotation = json.loads(line)
            key = (str(annotation["index"]), annotation["video"])
            if key in annotations:
                raise ValueError(f"Duplicate annotation for index/video {key!r}.")
            if annotation["question_type"] not in OPEN_TYPES | {"closed"}:
                raise ValueError(f"Invalid question_type in annotation {key!r}.")
            annotations[key] = annotation
    return annotations


def get_annotation(row, annotations):
    key = (str(row["index"]), str(row["video"]))
    if key not in annotations:
        raise ValueError(f"No annotation for source index/video {key!r}.")
    annotation = annotations[key]
    # The source fingerprints use integer IDs and the original, untrimmed Excel text.
    # This also verifies #847, whose long reference is stored only in the source workbook.
    fields = [annotation["index"], key[1], str(row["question"]), str(row["answer"])]
    payload = json.dumps(fields, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    if hashlib.sha256(payload).hexdigest() != annotation["source_qa_sha256"]:
        raise ValueError(f"Source question or reference differs from annotation for index/video {key!r}.")
    return annotation


def read_system_prompt(directory, mode):
    if mode == "syn_0_3":
        # Original VLMEvalKit triple-quoted string starts and ends with a newline.
        return "\n" + (directory / "syn_mmbench_prompt_0_3.txt").read_text(encoding="utf-8")
    if mode in ("real_0_5", "unified_0_5", "unified_all_0_5"):
        return (directory / "real_judge_prompt_0_5.txt").read_text(encoding="utf-8").strip()
    raise ValueError(f"Unknown prompt mode: {mode}")


def build_single_user_prompt(
    question: str, answer: str, prediction: str, prompt_mode: str, *, question_type=None, keypoints=None
) -> str:
    if prompt_mode in ("unified_0_5", "unified_all_0_5"):
        if question_type == "closed" and prompt_mode == "unified_all_0_5":
            keypoints_line = ""
        elif question_type in OPEN_TYPES and keypoints:
            keypoints_line = f"Keypoints: {json.dumps(keypoints, ensure_ascii=False)}\n"
        else:
            raise ValueError(f"Unsupported question type {question_type!r} in {prompt_mode}, or missing open-question keypoints.")
        return (
            f"Question type: {question_type}\n"
            f"Question: {question.strip()}\n"
            f"Ground truth: {answer.strip()}\n"
            f"{keypoints_line}"
            f"Prediction: {prediction.strip()}\n"
            f"Score:"
        )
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


def build_batch_user_prompt(items: list[dict], prompt_mode: str) -> str:
    blocks = []
    for item in items:
        body = build_single_user_prompt(
            item["question"], item["answer"], item["prediction"], prompt_mode,
            question_type=item.get("question_type"), keypoints=item.get("keypoints"),
        )
        blocks.append(f"=== ITEM id={item['row_id']} ===\n{body}")
    return "\n\n".join(blocks)
