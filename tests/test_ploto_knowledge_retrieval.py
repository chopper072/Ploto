import sqlite3
import unittest

from ploto_knowledge_retrieval import knowledge_answer, terms


class KnowledgeRetrievalTests(unittest.TestCase):
    def setUp(self):
        self.db = sqlite3.connect(":memory:")
        self.db.execute("CREATE VIRTUAL TABLE knowledge USING fts5(title, text)")
        self.db.execute(
            "INSERT INTO knowledge(title, text) VALUES (?, ?)",
            (
                "دورة الماء",
                "تبدأ دورة الماء بتبخر المياه بفعل حرارة الشمس. "
                "ثم يتكاثف بخار الماء وتتكون السحب. "
                "النهر مجرى ماء طبيعي يجري بين ضفتين.",
            ),
        )

    def tearDown(self):
        self.db.close()

    def test_arabic_normalization(self):
        self.assertEqual(set(terms("دَوْرَةُ الماء")), set(terms("دورة الماء")))

    def test_retrieval_excludes_unrelated_sentence_from_same_chunk(self):
        result = knowledge_answer(self.db, "ما هي دورة الماء؟")
        self.assertTrue(result["grounded"])
        self.assertIn("تبخر", result["answer"])
        self.assertNotIn("النهر", result["answer"])
        self.assertLessEqual(len(result["evidence"]), 2)

    def test_unrelated_question_abstains(self):
        result = knowledge_answer(self.db, "ما هي البراكين؟")
        self.assertFalse(result["grounded"])
        self.assertEqual(result["evidence"], [])
        self.assertEqual(result["answer"], "")


if __name__ == "__main__":
    unittest.main()
