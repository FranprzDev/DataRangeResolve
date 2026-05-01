import argparse
import csv
import json
import os
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Optional


ROOT = Path(__file__).resolve().parents[1]
DATASET_PATH = ROOT / "data" / "dataset_fechas_ranges_only.csv"
RESULTS_DIR = ROOT / "results"

DEFAULT_MODEL = "numind/NuExtract-2-4B-experimental"

PROMPT_TEMPLATE = """# Template:
{{
  "has_date_range": ["yes", "no"],
  "start_date": "date-time",
  "end_date": "date-time"
}}
# Context:
{message}"""


@dataclass
class Example:
    message: str
    start_date: str
    end_date: str
    temporal_text: str
    parse_type: str
    confidence: str
    count: str
    date_consulted: str


def load_examples(path: Path, limit: Optional[int] = None) -> list[Example]:
    rows: list[Example] = []
    with path.open("r", encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            rows.append(
                Example(
                    message=row["message"],
                    start_date=row["start_date"],
                    end_date=row["end_date"],
                    temporal_text=row.get("temporal_text", ""),
                    parse_type=row.get("parse_type", ""),
                    confidence=row.get("confidence", ""),
                    count=row.get("count", "1"),
                    date_consulted=row.get("date_consulted", ""),
                )
            )
            if limit is not None and len(rows) >= limit:
                break
    return rows


def extract_json_block(text: str) -> dict:
    match = re.search(r"\{.*\}", text, flags=re.DOTALL)
    if not match:
        return {}
    candidate = match.group(0)
    try:
        return json.loads(candidate)
    except json.JSONDecodeError:
        return {}


def normalize_output(payload: dict) -> dict:
    if not isinstance(payload, dict):
        return {}
    return {
        "has_date_range": payload.get("has_date_range"),
        "start_date": payload.get("start_date"),
        "end_date": payload.get("end_date"),
    }


def build_model(model_id: str):
    import torch
    from transformers import BitsAndBytesConfig
    from transformers import AutoModel, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(
        model_id,
        trust_remote_code=True,
        use_fast=False,
    )

    if torch.cuda.is_available():
        quantization_config = BitsAndBytesConfig(load_in_8bit=True)
        model = AutoModel.from_pretrained(
            model_id,
            trust_remote_code=True,
            torch_dtype=torch.float16,
            low_cpu_mem_usage=True,
            device_map="auto",
            quantization_config=quantization_config,
        )
    else:
        model = AutoModel.from_pretrained(
            model_id,
            trust_remote_code=True,
            torch_dtype=torch.float32,
            low_cpu_mem_usage=True,
            device_map=None,
    )
    model = model.eval()
    return tokenizer, model


def run_generation(model, tokenizer, message: str, date_consulted: str) -> str:
    prompt = (
        f"# Reference date:\n{date_consulted}\n"
        "Use the reference date to resolve years or relative dates. "
        "Return ISO dates in YYYY-MM-DD.\n"
        + PROMPT_TEMPLATE.format(message=message)
    )
    generation_config = {
        "max_new_tokens": 160,
        "do_sample": False,
    }
    response, _history = model.chat(
        tokenizer=tokenizer,
        pixel_values=None,
        question=prompt,
        generation_config=generation_config,
        history=None,
        return_history=True,
    )
    return response


def evaluate(rows: list[Example], model_id: str) -> tuple[dict, list[dict]]:
    tokenizer, model = build_model(model_id)

    records: list[dict] = []
    exact_both = 0
    exact_start = 0
    exact_end = 0
    predicted_range_yes = 0
    parse_failures = 0

    for idx, row in enumerate(rows, start=1):
        raw = run_generation(model, tokenizer, row.message, row.date_consulted)
        payload = normalize_output(extract_json_block(raw))

        pred_has_range = str(payload.get("has_date_range", "")).strip().lower()
        pred_start = payload.get("start_date")
        pred_end = payload.get("end_date")

        start_ok = pred_start == row.start_date
        end_ok = pred_end == row.end_date
        both_ok = start_ok and end_ok

        if pred_has_range == "yes":
            predicted_range_yes += 1
        if start_ok:
            exact_start += 1
        if end_ok:
            exact_end += 1
        if both_ok:
            exact_both += 1
        if not payload:
            parse_failures += 1

        records.append(
            {
                "index": idx,
                "message": row.message,
                "expected_start_date": row.start_date,
                "expected_end_date": row.end_date,
                "predicted_has_date_range": pred_has_range,
                "predicted_start_date": pred_start,
                "predicted_end_date": pred_end,
                "exact_start_match": start_ok,
                "exact_end_match": end_ok,
                "exact_both_match": both_ok,
                "raw_model_output": raw,
            }
        )

    total = len(rows)
    summary = {
        "model_id": model_id,
        "dataset_path": str(DATASET_PATH),
        "total_examples": total,
        "parse_failures": parse_failures,
        "predicted_range_yes": predicted_range_yes,
        "exact_start_accuracy": exact_start / total if total else 0.0,
        "exact_end_accuracy": exact_end / total if total else 0.0,
        "exact_both_accuracy": exact_both / total if total else 0.0,
    }
    return summary, records


def save_outputs(summary: dict, records: list[dict], stem: str) -> None:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    summary_path = RESULTS_DIR / f"{stem}_summary.json"
    records_path = RESULTS_DIR / f"{stem}_predictions.jsonl"

    with summary_path.open("w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    with records_path.open("w", encoding="utf-8") as f:
        for row in records:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def main() -> None:
    os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--dataset", type=Path, default=DATASET_PATH)
    parser.add_argument("--output-stem", default="nuextract_baseline")
    args = parser.parse_args()

    rows = load_examples(args.dataset, limit=args.limit)
    summary, records = evaluate(rows, args.model)
    save_outputs(summary, records, args.output_stem)
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
