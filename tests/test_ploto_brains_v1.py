import unittest
from ploto_brains_v1 import ConversationBrain, KnowledgeBrain, LinguisticBrain, PLOTOBrain


class FakeEncoding:
    def __init__(self, ids): self.ids = ids


class FakeTokenizer:
    def encode(self, text):
        self.last_prompt = text
        return FakeEncoding([1, 2])
    def decode(self, ids, skip_special_tokens=True):
        self.decoded_ids = list(ids)
        return "نص تجريبي"
    def token_to_id(self, token):
        return {"[BOS]": 10, "[EOS]": 99}.get(token)


class ThreeBrainTests(unittest.TestCase):
    def test_conversation_keeps_context_and_resets(self):
        brain = ConversationBrain(max_turns=3)
        brain.add_user("مرحبا")
        brain.add_assistant("أهلا")
        prompt = brain.build_prompt("كيف حالك؟")
        self.assertIn("مرحبا", prompt)
        self.assertIn("أهلا", prompt)
        brain.reset()
        self.assertNotIn("مرحبا", brain.build_prompt("سؤال جديد"))

    def test_language_brain_generates_through_adapter(self):
        brain = LinguisticBrain(FakeTokenizer(), lambda context, recent: 3)
        self.assertEqual(brain.generate("اختبار", max_new_tokens=2), "نص تجريبي")

    def test_knowledge_route_uses_grounded_answer(self):
        language = LinguisticBrain(FakeTokenizer(), lambda context, recent: 3)
        conversation = ConversationBrain()
        knowledge = KnowledgeBrain(lambda q: {
            "answer": "المعلومة الموثقة.", "grounded": True, "evidence": [{"text": "دليل"}]
        })
        brain = PLOTOBrain(language, conversation, knowledge)
        result = brain.respond("ما هو البركان؟")
        self.assertEqual(result["route"], "knowledge")
        self.assertEqual(result["answer"], "المعلومة الموثقة.")
        self.assertEqual(result["evidence"], [{"text": "دليل"}])

    def test_knowledge_abstention_falls_back_to_language(self):
        language = LinguisticBrain(FakeTokenizer(), lambda context, recent: 3)
        knowledge = KnowledgeBrain(lambda q: {"answer": "", "grounded": False, "evidence": []})
        brain = PLOTOBrain(language, ConversationBrain(), knowledge)
        result = brain.respond("لماذا؟")
        self.assertEqual(result["route"], "knowledge_abstention")
        self.assertIn("لا أملك", result["answer"])


    def test_knowledge_abstention_does_not_generate_unsupported_text(self):
        calls = []
        language = LinguisticBrain(FakeTokenizer(), lambda context, recent: calls.append(1) or 3)
        knowledge = KnowledgeBrain(lambda q: {"answer": "", "grounded": False, "evidence": []})
        brain = PLOTOBrain(language, ConversationBrain(), knowledge)
        result = brain.respond("لماذا؟")
        self.assertEqual(result["route"], "knowledge_abstention")
        self.assertEqual(calls, [])

    def test_knowledge_abstention_uses_english_for_english_question(self):
        language = LinguisticBrain(FakeTokenizer(), lambda context, recent: 3)
        knowledge = KnowledgeBrain(lambda q: {"answer": "", "grounded": False, "evidence": []})
        brain = PLOTOBrain(language, ConversationBrain(), knowledge)
        result = brain.respond("Why is the sky blue?")
        self.assertIn("I don't have enough reliable information", result["answer"])


    def test_language_brain_does_not_echo_prompt(self):
        tokenizer = FakeTokenizer()
        brain = LinguisticBrain(tokenizer, lambda context, recent: 7)
        brain.generate("هذا هو السؤال", max_new_tokens=1)
        self.assertEqual(tokenizer.decoded_ids, [7])

    def test_language_brain_stops_on_eos(self):
        tokenizer = FakeTokenizer()
        brain = LinguisticBrain(tokenizer, lambda context, recent: 99, stop_token_ids=[99])
        brain.generate("اختبار", max_new_tokens=5)
        self.assertEqual(tokenizer.decoded_ids, [])


    def test_language_brain_uses_bos_and_automatic_eos(self):
        tokenizer = FakeTokenizer()
        observed = {}
        def next_token(context, recent):
            observed["context"] = list(context)
            return 99
        brain = LinguisticBrain(tokenizer, next_token)
        brain.generate("اختبار", max_new_tokens=5)
        self.assertEqual(observed["context"][0], 10)
        self.assertEqual(tokenizer.decoded_ids, [])


    def test_social_greeting_uses_conversation_route(self):
        language = LinguisticBrain(FakeTokenizer(), lambda context, recent: 3)
        knowledge = KnowledgeBrain(lambda q: {
            "answer": "معلومة", "grounded": True, "evidence": []
        })
        brain = PLOTOBrain(language, ConversationBrain(), knowledge)
        self.assertEqual(brain.respond("كيف حالك؟")["route"], "conversation")

    def test_algerian_dialect_knowledge_question_uses_knowledge_route(self):
        language = LinguisticBrain(FakeTokenizer(), lambda context, recent: 3)
        knowledge = KnowledgeBrain(lambda q: {
            "answer": "تدور الأرض حول الشمس.", "grounded": True, "evidence": []
        })
        brain = PLOTOBrain(language, ConversationBrain(), knowledge)
        self.assertEqual(brain.respond("واش هي الشمس؟")["route"], "knowledge")

    def test_common_greeting_gets_reliable_reply_without_lm(self):
        calls = []
        language = LinguisticBrain(FakeTokenizer(), lambda context, recent: calls.append(1) or 3)
        knowledge = KnowledgeBrain(lambda q: {"answer": "", "grounded": False, "evidence": []})
        brain = PLOTOBrain(language, ConversationBrain(), knowledge)
        result = brain.respond("السلام عليكم")
        self.assertEqual(result["route"], "conversation")
        self.assertIn("وعليكم السلام", result["answer"])
        self.assertEqual(calls, [])

    def test_factual_how_question_uses_knowledge_route(self):
        language = LinguisticBrain(FakeTokenizer(), lambda context, recent: 3)
        knowledge = KnowledgeBrain(lambda q: {
            "answer": "تتكون السحب من تكاثف بخار الماء.", "grounded": True, "evidence": []
        })
        brain = PLOTOBrain(language, ConversationBrain(), knowledge)
        self.assertEqual(brain.respond("كيف تتكون السحب؟")["route"], "knowledge")

    def test_new_named_topic_does_not_inherit_unrelated_previous_topic(self):
        language = LinguisticBrain(FakeTokenizer(), lambda context, recent: 3)
        received = []
        def retrieve(question):
            received.append(question)
            return {"answer": "إجابة موثقة.", "grounded": True, "evidence": []}
        brain = PLOTOBrain(language, ConversationBrain(), KnowledgeBrain(retrieve))
        brain.respond("ما هو البركان؟")
        result = brain.respond("وماذا عن الزلازل؟")
        self.assertEqual(result["route"], "knowledge")
        self.assertEqual(received[-1], "وماذا عن الزلازل؟")

    def test_pronoun_follow_up_inherits_previous_topic(self):
        language = LinguisticBrain(FakeTokenizer(), lambda context, recent: 3)
        received = []
        def retrieve(question):
            received.append(question)
            return {"answer": "إجابة موثقة.", "grounded": True, "evidence": []}
        brain = PLOTOBrain(language, ConversationBrain(), KnowledgeBrain(retrieve))
        brain.respond("ما هو البركان؟")
        brain.respond("ماذا عنه؟")
        self.assertIn("ما هو البركان؟", received[-1])
        self.assertIn("ماذا عنه؟", received[-1])


    def test_repetition_history_excludes_prompt_tokens(self):
        tokenizer = FakeTokenizer()
        seen = []
        outputs = iter([7, 8, 99])
        def next_token(context, recent):
            seen.append(list(recent))
            return next(outputs)
        brain = LinguisticBrain(tokenizer, next_token)
        brain.generate("سؤال يحتوي على كلمات", max_new_tokens=3)
        self.assertEqual(seen, [[], [7], [7, 8]])

    def test_zero_token_limit_does_not_call_model(self):
        tokenizer = FakeTokenizer()
        calls = []
        brain = LinguisticBrain(tokenizer, lambda context, recent: calls.append(1) or 3)
        brain.generate("اختبار", max_new_tokens=0)
        self.assertEqual(calls, [])

    def test_empty_message_rejected(self):
        brain = ConversationBrain()
        with self.assertRaises(ValueError):
            brain.build_prompt(" ")


if __name__ == "__main__":
    unittest.main()
