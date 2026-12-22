#!/usr/bin/env python3
"""Train and validate PLOTO Tokenizer V2 from PLOTO JSONL knowledge data."""

import argparse
import json
import os
from itertools import chain
from pathlib import Path

from tokenizers import Tokenizer
from tokenizers.models import BPE
from tokenizers.trainers import BpeTrainer
from tokenizers.pre_tokenizers import ByteLevel
from tokenizers.decoders import ByteLevel as ByteLevelDecoder


SPECIAL_TOKENS = ["[PAD]", "[UNK]", "[BOS]", "[EOS]"]
DEFAULT_TESTS = [
    "الماء أساس الحياة على الأرض.",
    "الذكاء الاصطناعي يتعلم من البيانات.",
    "تتكون السحب عندما يبرد بخار الماء ويتكاثف.",
    "PLOTO AI V2 — Arabic and English test.",
    "الأرقام: 1234567890 | Symbols: @#$%&*()_+-=[]{}",
    "تَشْكِيلٌ عَرَبِيٌّ، وأحرف عربية متنوعة: أ إ آ ؤ ئ ة ى.",
    "Bonjour, comment allez-vous? Voici un exemple français.",
    "¿Cómo estás? El aprendizaje automático es interesante.",
    "こんにちは。人工知能について説明してください。",
    "你好，欢迎使用人工智能助手。",
    "नमस्ते, कृपया सरल हिंदी में समझाएँ।",
    "안녕하세요. 인공지능에 대해 설명해 주세요.",
    "Привет! Расскажи о машинном обучении.",
]


def read_jsonl_texts(path: Path):
    """Yield title and body from a JSONL file without loading it all into RAM."""
    with path.open("r", encoding="utf-8") as stream:
        for line_number, line in enumerate(stream, 1):
            if not line.strip():
                continue
            try:
                item = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(
                    f"Invalid JSON on line {line_number} of {path}: {exc}"
                ) from exc

            if not isinstance(item, dict):
                continue
            title = item.get("title", "")
            body = item.get("text", "")
            if isinstance(title, str) and isinstance(body, str):
                text = (title.strip() + "\n" + body.strip()).strip()
                if text:
                    yield text


def read_extra_jsonl_texts(paths):
    """Yield multilingual instruction and response text from optional JSONL files."""
    for raw_path in paths:
        path = Path(raw_path)
        if not path.is_file():
            raise FileNotFoundError(f"Extra tokenizer corpus not found: {path}")
        with path.open("r", encoding="utf-8") as stream:
            for line_number, line in enumerate(stream, 1):
                if not line.strip():
                    continue
                item = json.loads(line)
                if not isinstance(item, dict):
                    continue
                prompt = item.get("prompt") or item.get("instruction") or item.get("inputs") or ""
                answer = item.get("response") or item.get("targets") or ""
                text = (str(prompt).strip() + "\n" + str(answer).strip()).strip()
                if text:
                    yield text


def count_jsonl_records(path: Path) -> int:
    with path.open("r", encoding="utf-8") as stream:
        return sum(1 for line in stream if line.strip())


def main():
    parser = argparse.ArgumentParser(
        description="Train PLOTO Tokenizer V2 from wiki_knowledge_v2.jsonl"
    )
    parser.add_argument("--data", required=True, help="Path to wiki_knowledge_v2.jsonl")
    parser.add_argument(
        "--output",
        default="ploto_tokenizer_v2.json",
        help="Output tokenizer JSON path",
    )
    parser.add_argument("--vocab-size", type=int, default=16000)
    parser.add_argument("--min-frequency", type=int, default=2)
    parser.add_argument("--extra-jsonl", action="append", default=[], help="Optional multilingual instruction JSONL; may be repeated.")
    args = parser.parse_args()

    data_path = Path(args.data)
    output_path = Path(args.output)
    if not data_path.is_file():
        raise FileNotFoundError(f"Knowledge file not found: {data_path}")
    if args.vocab_size < len(SPECIAL_TOKENS) + 256:
        raise ValueError("vocab-size is too small for byte-level coverage.")

    records = count_jsonl_records(data_path)
    if records == 0:
        raise ValueError("The knowledge JSONL file is empty.")

    tokenizer = Tokenizer(BPE(unk_token="[UNK]"))
    tokenizer.pre_tokenizer = ByteLevel(add_prefix_space=False)
    tokenizer.decoder = ByteLevelDecoder()

    trainer = BpeTrainer(
        vocab_size=args.vocab_size,
        min_frequency=args.min_frequency,
        special_tokens=SPECIAL_TOKENS,
        initial_alphabet=ByteLevel.alphabet(),
        show_progress=True,
    )

    print("PLOTO TOKENIZER V2 — TRAINING")
    print("=" * 48)
    print("Knowledge file:", data_path)
    print("Non-empty JSONL records:", records)
    print("Target vocabulary:", args.vocab_size)
    print("Algorithm: Byte-level BPE")

    tokenizer.train_from_iterator(
        chain(read_jsonl_texts(data_path), read_extra_jsonl_texts(args.extra_jsonl)),
        trainer=trainer,
    )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    tokenizer.save(str(output_path))

    print("\nPLOTO TOKENIZER V2 — VALIDATION")
    print("=" * 48)
    failures = []
    for sample in DEFAULT_TESTS:
        encoded = tokenizer.encode(sample)
        decoded = tokenizer.decode(encoded.ids)
        passed = decoded == sample
        print(
            ("PASS" if passed else "FAIL"),
            "| tokens:", len(encoded.ids),
            "| sample:", repr(sample[:72]),
        )
        if not passed:
            failures.append(sample)

    special_ids = {
        token: tokenizer.token_to_id(token) for token in SPECIAL_TOKENS
    }
    if any(value is None for value in special_ids.values()):
        raise RuntimeError("One or more required special tokens are missing.")
    if failures:
        raise RuntimeError("Round-trip validation failed; tokenizer not approved.")

    report = {
        "name": "PLOTO Tokenizer V2",
        "algorithm": "Byte-level BPE",
        "requested_vocab_size": args.vocab_size,
        "actual_vocab_size": tokenizer.get_vocab_size(),
        "special_tokens": special_ids,
        "training_file": str(data_path),
        "training_records": records,
        "extra_jsonl_files": args.extra_jsonl,\n        "extra_jsonl_files": args.extra_jsonl,
        "round_trip_tests": len(DEFAULT_TESTS),
        "round_trip_passed": True,
        "normalization": "none",
        "pre_tokenizer": "ByteLevel(add_prefix_space=False)",
        "decoder": "ByteLevel",
    }
    report_path = output_path.with_name("ploto_tokenizer_v2_report.json")
    report_path.write_text(
        json.dumps(report, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    print("\nRESULT: VALIDATION PASSED")
    print("Actual vocabulary:", tokenizer.get_vocab_size())
    print("Special token IDs:", special_ids)
    print("Tokenizer saved:", output_path)
    print("Report saved:", report_path)
    print("\nIMPORTANT: Update the model vocab_size to the actual vocabulary size.")
    print("A new tokenizer requires newly initialized embeddings and full model training.")


if __name__ == "__main__":
    main()
