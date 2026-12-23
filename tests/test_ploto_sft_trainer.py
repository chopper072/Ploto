import unittest

from ploto_sft_trainer import _default_prompt, build_sft_examples


class FakeEncoding:
    def __init__(self, ids):
        self.ids = ids


class FakeTokenizer:
    def token_to_id(self, token):
        return {"[BOS]": 1, "[EOS]": 2}.get(token)
    def encode(self, text):
        self.encoded_texts = getattr(self, "encoded_texts", []) + [text]
        return FakeEncoding([3 + (ord(char) % 200) for char in text])


class PlotoSFTTrainerTests(unittest.TestCase):
    def test_masks_prompt_and_trains_on_answer_and_eos(self):
        tokenizer = FakeTokenizer()
        examples = build_sft_examples(
            [{"instruction": "اشرح الماء", "response": "الماء سائل"}],
            tokenizer,
            max_seq_len=128,
        )
        self.assertEqual(len(examples), 1)
        example = examples[0]
        labels = example["labels"]
        self.assertIn(-100, labels)
        self.assertTrue(any(value != -100 for value in labels))
        self.assertEqual(labels[-1], 2)

    def test_rejects_missing_special_tokens(self):
        class MissingTokens:
            def token_to_id(self, token):
                return None
            def encode(self, text):
                return FakeEncoding([3, 4])
        with self.assertRaises(ValueError):
            build_sft_examples(
                [{"instruction": "سؤال", "response": "جواب"}],
                MissingTokens(),
            )


    def test_long_answer_does_not_remove_instruction_context(self):
        examples = build_sft_examples(
            [{"instruction": "سؤال مهم " * 40, "response": "إجابة مفصلة " * 40}],
            FakeTokenizer(),
            max_seq_len=60,
        )
        self.assertEqual(len(examples), 1)
        item = examples[0]
        self.assertLessEqual(len(item["input_ids"]), 59)
        masked = sum(value == -100 for value in item["labels"])
        trained = sum(value != -100 for value in item["labels"])
        self.assertGreater(masked, 1)
        self.assertGreater(trained, 1)


    def test_uses_full_multi_turn_prompt_without_extra_prefix(self):
        tokenizer = FakeTokenizer()
        prompt = "المستخدم: مرحبا\nPLOTO: أهلا\nالمستخدم: كيف حالك؟\nPLOTO:"
        build_sft_examples(
            [{"instruction": "محادثة", "prompt": prompt, "response": "أنا بخير"}],
            tokenizer,
        )
        self.assertEqual(tokenizer.encoded_texts[0], prompt)


    def test_language_matched_default_prompts(self):
        self.assertEqual(_default_prompt("كيف حالك؟", "arb"), "المستخدم: كيف حالك؟\\nPLOTO:")
        self.assertEqual(_default_prompt("How are you?", "eng"), "User: How are you?\\nPLOTO:")
        self.assertEqual(_default_prompt("Comment ça va ?", "fra"), "Utilisateur: Comment ça va ?\\nPLOTO:")

    def test_instruction_uses_language_matched_role(self):
        tokenizer = FakeTokenizer()
        build_sft_examples(
            [{"instruction": "Explain the water cycle.", "response": "Water evaporates.", "language_code": "eng"}],
            tokenizer,
            max_seq_len=128,
        )
        self.assertEqual(tokenizer.encoded_texts[0], "User: Explain the water cycle.\\nPLOTO:")

    def test_skips_empty_instruction_or_response(self):
        examples = build_sft_examples(
            [{"instruction": "", "response": "جواب"},
             {"instruction": "سؤال", "response": ""}],
            FakeTokenizer(),
        )
        self.assertEqual(examples, [])


if __name__ == "__main__":
    unittest.main()
