from __future__ import annotations

import argparse
import json
import os
import time
from typing import Any, Dict, List, Optional

import pandas as pd
from tqdm import tqdm

from judgment import Judge, JudgeResult


def safe_text(x: Any) -> str:
    if x is None:
        return ""
    try:
        if pd.isna(x):
            return ""
    except Exception:
        pass
    return str(x)


def detect_summary_columns(df: pd.DataFrame) -> List[str]:
    return [c for c in df.columns if c.endswith("_summary")]


def write_jsonl(path: str, records: List[Dict[str, Any]]) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def write_json_array(path: str, records: List[Dict[str, Any]]) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(records, f, ensure_ascii=False, indent=2)


def judge_dataset(
    input_csv: str,
    output_json: str,
    judge_configs: List[Dict[str, Any]],
    *,
    text_column: str = "full_text",
    summary_columns: Optional[List[str]] = None,
    id_column: Optional[str] = None,
    limit_rows: Optional[int] = None,
    sleep_s: float = 0.0,
    output_format: str = "jsonl",  # "jsonl" or "json"
) -> List[Dict[str, Any]]:
    df = pd.read_csv(input_csv)
    if limit_rows is not None:
        df = df.head(limit_rows).copy()

    if text_column not in df.columns:
        raise ValueError(f"Missing text column '{text_column}'. Columns={list(df.columns)}")

    if summary_columns is None:
        summary_columns = detect_summary_columns(df)

    for c in summary_columns:
        if c not in df.columns:
            raise ValueError(f"Missing summary column '{c}'")

    judges = [Judge(cfg) for cfg in judge_configs]
    results: List[Dict[str, Any]] = []

    for idx, row in tqdm(df.iterrows(), total=len(df), desc="Judging"):
        doc = safe_text(row[text_column])
        row_id = safe_text(row[id_column]) if (id_column and id_column in df.columns) else int(idx)

        for j in judges:
            for col in summary_columns:
                summ = safe_text(row[col])

                if not summ.strip():
                    jr = JudgeResult(
                        factual_consistency_1to5=1,
                        clarity_1to5=1,
                        keypoints_coverage_1to5=1,
                        overall_1to5=1,
                        hallucination_flags=[],
                        missing_key_points=["Empty summary"],
                        explanation="Summary is empty, so it cannot be faithful or informative.",
                    )
                else:
                    jr = j.judge(doc, summ)

                results.append(
                    {
                        "row_id": row_id,
                        "judge_name": j.name,
                        "judge_provider": j.provider,
                        "judge_model": j.model,
                        "summary_column": col,
                        "metrics": jr.model_dump(),
                    }
                )

                if sleep_s > 0:
                    time.sleep(sleep_s)

    if output_format == "jsonl":
        write_jsonl(output_json, results)
    elif output_format == "json":
        write_json_array(output_json, results)
    else:
        raise ValueError("output_format must be 'jsonl' or 'json'")

    return results


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--input_csv", required=True)
    p.add_argument("--output_json", required=True)
    p.add_argument("--text_column", default="full_text")
    p.add_argument("--id_column", default=None)
    p.add_argument("--summary_columns", nargs="*", default=None)
    p.add_argument("--limit_rows", type=int, default=None)
    p.add_argument("--sleep_s", type=float, default=0.0)
    p.add_argument("--output_format", choices=["jsonl", "json"], default="jsonl")

    # Judges are easiest to keep in-code; but you can also load from a JSON file if desired.
    p.add_argument("--judges_json", default=None, help="Path to a JSON file containing judge configs list")
    return p.parse_args()


def main() -> None:
    args = parse_args()

    if args.judges_json:
        with open(args.judges_json, "r", encoding="utf-8") as f:
            judge_configs = json.load(f)
    else:
        # Default: Gemini Flash as judge
        judge_configs = [
            {"provider": "gemini", "name": "GeminiFlash", "model": "gemini-2.5-flash"},
            # Add more:
            # {"provider": "gemini", "name": "GeminiPro", "model": "gemini-2.5-pro"},
            # {"provider": "openai", "name": "GPT4oMini", "model": "gpt-4o-mini"},
        ]

    judge_dataset(
        input_csv=args.input_csv,
        output_json=args.output_json,
        judge_configs=judge_configs,
        text_column=args.text_column,
        summary_columns=args.summary_columns if args.summary_columns else None,
        id_column=args.id_column,
        limit_rows=args.limit_rows,
        sleep_s=args.sleep_s,
        output_format=args.output_format,
    )


if __name__ == "__main__":
    main()
