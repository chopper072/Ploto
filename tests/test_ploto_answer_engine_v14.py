import unittest
import numpy as np

from ploto_answer_engine_v14 import ploto_answer_v14, ploto_retrieve_v14, _tokens


class FakeEmbeddingModel:
    def encode(self, texts, **kwargs):
        return np.asarray([[1.0, 0.0] for _ in texts], dtype=np.float32)


class PlotoAnswerEngineV14Tests(unittest.TestCase):
    def setUp(self):
        self.model = FakeEmbeddingModel()
        self.embeddings = np.asarray([[1.0, 0.0], [0.95, 0.05]], dtype=np.float32)
        self.chunks = [
            {
                "title": "دورة الماء",
                "text": "تتبخر المياه من البحار والمحيطات بفعل حرارة الشمس ثم يرتفع بخار الماء إلى الغلاف الجوي. يبرد بخار الماء فيتكاثف حول جسيمات صغيرة وتتكون السحب.",
            },
            {
                "title": "دورة الماء",
                "text": "تتبخر المياه من البحار والمحيطات بفعل حرارة الشمس ثم يرتفع بخار الماء إلى الغلاف الجوي.",
            },
        ]

    def test_returns_grounded_evidence(self):
        result = ploto_answer_v14(
            "كيف تتكون السحب؟", self.model, self.embeddings, self.chunks
        )
        self.assertTrue(result["grounded"])
        self.assertGreaterEqual(len(result["evidence"]), 1)
        self.assertIn("بخار الماء", result["answer"])

    def test_empty_index_abstains(self):
        result = ploto_answer_v14(
            "سؤال", self.model, np.empty((0, 2), dtype=np.float32), []
        )
        self.assertFalse(result["grounded"])
        self.assertEqual(result["evidence"], [])

    def test_mismatched_index_raises(self):
        with self.assertRaises(ValueError):
            ploto_retrieve_v14("سؤال", self.model, self.embeddings, self.chunks[:1])


    def test_arabic_hamza_and_diacritics_are_normalized(self):
        self.assertEqual(_tokens("أَحْمَد"), _tokens("احمد"))


    def test_normalized_arabic_stopwords_are_removed(self):
        self.assertEqual(_tokens("إلى أو إن"), set())

    def test_empty_question_raises(self):
        with self.assertRaises(ValueError):
            ploto_retrieve_v14("   ", self.model, self.embeddings, self.chunks)


if __name__ == "__main__":
    unittest.main()
