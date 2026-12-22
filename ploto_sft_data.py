#!/usr/bin/env python3
"""Prepare a small Arabic instruction-tuning corpus from the Apache-2.0 Aya dataset.

The loader streams records and keeps only explicitly selected Arabic language codes.
No model weights or third-party model APIs are used.
"""
import argparse
import json
import re
from pathlib import Path
from typing import Iterable

DEFAULT_DATASET = "CohereLabs/aya_dataset"
DEFAULT_LANGUAGE_CODES = ("arb", "ary")


def normalize_record(record, allowed_codes=DEFAULT_LANGUAGE_CODES):
    """Convert one Aya record to a clean user/assistant instruction pair."""
    if not isinstance(record, dict):
        return None
    code = str(record.get("language_code", "")).strip().lower()
    if code not in set(allowed_codes):
        return None
    instruction = re.sub(r"\s+", " ", str(record.get("inputs", "")).strip())
    response = re.sub(r"\s+", " ", str(record.get("targets", "")).strip())
    if len(instruction) < 3 or len(response) < 3:
        return None
    if instruction.casefold() == response.casefold():
        return None
    return {
        "instruction": instruction,
        "response": response,
        "language_code": code,
        "source": DEFAULT_DATASET,
    }


def prepare_examples(records: Iterable[dict], max_examples=12000,
                     allowed_codes=DEFAULT_LANGUAGE_CODES):
    """Stream, filter, and deduplicate Arabic instruction pairs."""
    seen = set()
    output = []
    for record in records:
        item = normalize_record(record, allowed_codes=allowed_codes)
        if item is None:
            continue
        key = item["instruction"].casefold()
        if key in seen:
            continue
        seen.add(key)
        output.append(item)
        if len(output) >= max(1, int(max_examples)):
            break
    return output


def write_jsonl(examples, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as stream:
        for item in examples:
            stream.write(json.dumps(item, ensure_ascii=False) + "\n")
    return path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", default="artifacts/ploto_aya_arabic_sft.jsonl")
    parser.add_argument("--max-examples", type=int, default=12000)
    parser.add_argument("--language-codes", default="arb,ary")
    args = parser.parse_args()

    try:
        from datasets import load_dataset
    except ImportError as exc:
        raise SystemExit("Install the 'datasets' package first: pip install datasets") from exc

    codes = tuple(code.strip().lower() for code in args.language_codes.split(",") if code.strip())
    if not codes:
        raise SystemExit("At least one language code is required.")

    print("Streaming Apache-2.0 Aya instruction data...")
    stream = load_dataset(DEFAULT_DATASET, split="train", streaming=True)
    examples = prepare_examples(stream, args.max_examples, codes)
    if len(examples) < 100:
        raise RuntimeError(
            f"Only {len(examples)} Arabic examples were found for codes {codes}; "
            "refusing to start instruction tuning with an undersized corpus."
        )
    output = write_jsonl(examples, args.output)
    report = {
        "dataset": DEFAULT_DATASET,
        "license": "Apache-2.0",
        "language_codes": list(codes),
        "examples": len(examples),
        "deduplicated_by": "casefolded instruction",
        "output": str(output),
        "note": "Streaming subset; preserve dataset attribution and license.",
    }
    report_path = output.with_name("ploto_aya_sft_data_report.json")
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
