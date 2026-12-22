import json
import tempfile
import unittest
from pathlib import Path

from ploto_sft_data import normalize_record, prepare_examples, write_jsonl, iter_conversation_pairs


class PlotoSFTDataTests(unittest.TestCase):
    def test_filters_non_arabic_language_codes(self):
        self.assertIsNone(normalize_record({
            "inputs": "Hello there", "targets": "Hi", "language_code": "eng"
        }))

    def test_keeps_arabic_pair_and_normalizes_whitespace(self):
        item = normalize_record({
            "inputs": "  اشرح   دورة الماء ",
            "targets": " تتبخر المياه ثم تتكاثف ",
            "language_code": "arb"
        })
        self.assertEqual(item["instruction"], "اشرح دورة الماء")
        self.assertEqual(item["response"], "تتبخر المياه ثم تتكاثف")

    def test_deduplicates_by_instruction(self):
        rows = [
            {"inputs": "ما هي الشمس؟", "targets": "نجم", "language_code": "arb"},
            {"inputs": "ما هي الشمس؟", "targets": "مختلف", "language_code": "arb"},
            {"inputs": "ما هو القمر؟", "targets": "تابع طبيعي", "language_code": "ary"},
        ]
        result = prepare_examples(rows, max_examples=10)
        self.assertEqual(len(result), 2)


    def test_accepts_algerian_arabic_code(self):
        item = normalize_record({
            "inputs": "واش راك اليوم؟",
            "targets": "راني بخير، شكرا.",
            "language": "arq",
            "_source": "CohereLabs/aya_collection_language_split/algerian_arabic",
        })
        self.assertEqual(item["language_code"], "arq")
        self.assertIn("algerian_arabic", item["source"])


    def test_multi_turn_conversations_preserve_previous_turns(self):
        rows = [{
            "messages": [
                {"role": "user", "content": "مرحبا"},
                {"role": "assistant", "content": "أهلا بك"},
                {"role": "user", "content": "كيف حالك؟"},
                {"role": "assistant", "content": "أنا بخير"},
            ]
        }]
        pairs = list(iter_conversation_pairs(rows, max_examples=10))
        self.assertEqual(len(pairs), 2)
        self.assertIn("المستخدم: مرحبا", pairs[1]["prompt"])
        self.assertIn("PLOTO: أهلا بك", pairs[1]["prompt"])
        self.assertIn("المستخدم: كيف حالك؟", pairs[1]["prompt"])
        self.assertEqual(pairs[1]["response"], "أنا بخير")

    def test_writes_jsonl(self):
        rows = [{"instruction": "سؤال", "response": "جواب"}]
        with tempfile.TemporaryDirectory() as directory:
            path = write_jsonl(rows, Path(directory) / "data.jsonl")
            loaded = [
                json.loads(line)
                for line in path.read_text(encoding="utf-8").splitlines()
            ]
            self.assertEqual(loaded, rows)


if __name__ == "__main__":
    unittest.main()
