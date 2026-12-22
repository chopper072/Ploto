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
ALGERIAN_DATASET = "CohereLabs/aya_collection_language_split/algerian_arabic"
SMOLKALAM_DATASET = "AdaMLLab/smolkalam-arabic-conversational-sft"
SMOLKALAM_CONFIG = "smoltalk_smollm3_everyday_conversations_no_think"
ALGERIAN_TRAIN_URL = (
    "https://huggingface.co/datasets/CohereLabs/aya_collection_language_split/"
    "resolve/main/algerian_arabic/train-00000-of-00001.parquet"
)
DEFAULT_LANGUAGE_CODES = ("arb", "ary", "arq")


def normalize_record(record, allowed_codes=DEFAULT_LANGUAGE_CODES):
    """Convert one Aya record to a clean user/assistant instruction pair."""
    if not isinstance(record, dict):
        return None
    code = str(record.get("language_code") or record.get("language") or "").strip().lower()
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
        "source": str(record.get("_source", DEFAULT_DATASET)),
    }



def iter_conversation_pairs(records: Iterable[dict], max_examples=2000):
    """Turn multi-turn Arabic conversations into context-aware assistant targets."""
    produced = 0
    for record in records:
        messages = record.get("messages", []) if isinstance(record, dict) else []
        history = []
        for message in messages:
            if not isinstance(message, dict):
                continue
            role = str(message.get("role", "")).strip().lower()
            content = re.sub(r"\s+", " ", str(message.get("content", "")).strip())
            if role == "assistant" and content and any(item[0] == "user" for item in history):
                context = history[-6:]
                lines = []
                for previous_role, previous_content in context:
                    label = "المستخدم" if previous_role == "user" else "PLOTO"
                    lines.append(label + ": " + previous_content)
                prompt = "\n".join(lines) + "\nPLOTO:"
                yield {
                    "instruction": "محادثة متعددة الأدوار",
                    "prompt": prompt,
                    "response": content,
                    "language_code": "arb",
                    "source": SMOLKALAM_DATASET + "/" + SMOLKALAM_CONFIG,
                }
                produced += 1
                if produced >= max(1, int(max_examples)):
                    return
            if role in ("user", "assistant") and content:
                history.append((role, content))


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
    parser.add_argument("--language-codes", default="arb,ary,arq")
    args = parser.parse_args()

    try:
        from datasets import load_dataset
    except ImportError as exc:
        raise SystemExit("Install the 'datasets' package first: pip install datasets") from exc

    codes = tuple(code.strip().lower() for code in args.language_codes.split(",") if code.strip())
    if not codes:
        raise SystemExit("At least one language code is required.")

    print("Streaming Apache-2.0 Aya human-annotated Arabic instruction data...")
    stream = load_dataset(DEFAULT_DATASET, split="train", streaming=True)
    human_examples = prepare_examples(stream, min(max(1, args.max_examples * 2 // 3), 10000), codes)

    # Add a small Algerian-Arabic slice from Aya Collection. This split is
    # isolated at source level, so its rows are explicitly tagged as arq.
    algerian_examples = []
    if "arq" in codes:
        try:
            algerian_stream = load_dataset(
                "parquet",
                data_files={"train": ALGERIAN_TRAIN_URL},
                split="train",
                streaming=True,
            )
            def tagged_algerian_rows():
                for row in algerian_stream:
                    item = dict(row)
                    item["language_code"] = "arq"
                    item["_source"] = ALGERIAN_DATASET
                    yield item
            algerian_examples = prepare_examples(
                tagged_algerian_rows(),
                min(2000, max(1, args.max_examples // 6)),
                allowed_codes=("arq",),
            )
            print("Algerian Arabic examples:", len(algerian_examples))
        except Exception as exc:
            print("Algerian Arabic subset unavailable; continuing with standard/Moroccan Arabic:",
                  type(exc).__name__, str(exc)[:240])

    conversational_examples = []
    try:
        print("Streaming Arabic multi-turn conversation examples from SmolKalam...")
        conversation_stream = load_dataset(
            SMOLKALAM_DATASET,
            SMOLKALAM_CONFIG,
            split="train",
            streaming=True,
        )
        conversational_examples = list(iter_conversation_pairs(
            conversation_stream,
            max_examples=min(2000, max(1, args.max_examples // 6)),
        ))
        print("Multi-turn assistant targets:", len(conversational_examples))
    except Exception as exc:
        print("SmolKalam conversation subset unavailable; continuing without it:",
              type(exc).__name__, str(exc)[:240])

    examples = human_examples + algerian_examples + conversational_examples
    # Deduplicate by the actual context prompt where available.
    deduplicated = []
    seen_instructions = set()
    for item in examples:
        key = str(item.get("prompt") or item["instruction"]).casefold()
        if key not in seen_instructions:
            seen_instructions.add(key)
            deduplicated.append(item)
    examples = deduplicated
    if len(examples) < 100:
        raise RuntimeError(
            f"Only {len(examples)} Arabic examples were found for codes {codes}; "
            "refusing to start instruction tuning with an undersized corpus."
        )
    output = write_jsonl(examples, args.output)
    report = {
        "datasets": [
            DEFAULT_DATASET,
            ALGERIAN_DATASET,
            SMOLKALAM_DATASET + "/" + SMOLKALAM_CONFIG,
        ],
        "license": "Apache-2.0",
        "language_codes": sorted({item["language_code"] for item in examples}),
        "examples": len(examples),
        "source_counts": {
            source: sum(1 for item in examples if item["source"] == source)
            for source in sorted({item["source"] for item in examples})
        },
        "deduplicated_by": "casefolded prompt or instruction",
        "output": str(output),
        "note": "Streaming subset; preserve dataset attribution and license.",
    }
    report_path = output.with_name("ploto_aya_sft_data_report.json")
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
