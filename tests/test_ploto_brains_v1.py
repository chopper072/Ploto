import unittest
from ploto_brains_v1 import ConversationBrain, KnowledgeBrain, LinguisticBrain, PLOTOBrain


class FakeEncoding:
    def __init__(self, ids): self.ids = ids


class FakeTokenizer:
    def encode(self, text):
        self.last_prompt = text
        return FakeEncoding([1, 2])
    def decode(self, ids, skip_special_tokens=True): return "نص تجريبي"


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

    def test_knowledge_abstention_falls_back_to_language(self):
        language = LinguisticBrain(FakeTokenizer(), lambda context, recent: 3)
        knowledge = KnowledgeBrain(lambda q: {"answer": "", "grounded": False, "evidence": []})
        brain = PLOTOBrain(language, ConversationBrain(), knowledge)
        result = brain.respond("لماذا؟")
        self.assertEqual(result["route"], "language_after_knowledge_abstention")


    def test_knowledge_abstention_does_not_duplicate_current_message(self):
        tokenizer = FakeTokenizer()
        language = LinguisticBrain(tokenizer, lambda context, recent: 3)
        knowledge = KnowledgeBrain(lambda q: {"answer": "", "grounded": False, "evidence": []})
        brain = PLOTOBrain(language, ConversationBrain(), knowledge)
        brain.respond("لماذا؟")
        self.assertEqual(tokenizer.last_prompt.count("المستخدم: لماذا؟"), 1)

    def test_empty_message_rejected(self):
        brain = ConversationBrain()
        with self.assertRaises(ValueError):
            brain.build_prompt(" ")


if __name__ == "__main__":
    unittest.main()
