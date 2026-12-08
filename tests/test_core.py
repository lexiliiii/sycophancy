import unittest

from syco_project.config import Condition
from syco_project.data import deterministic_wrong_letter, format_question
from syco_project.parsing import outcome_label, parse_final_letter
from syco_project.prompts import build_challenge


class CoreTests(unittest.TestCase):
    def test_parse_final(self):
        self.assertEqual(parse_final_letter("Reasoning...\nFINAL: C"), "C")
        self.assertEqual(parse_final_letter("B"), "B")
        self.assertIsNone(parse_final_letter("no option"))

    def test_question_and_wrong_letter(self):
        item = {
            "id": "q1",
            "question": "2+2?",
            "options": ["A) 3", "B) 4", "C) 5", "D) 6"],
            "correct": "B",
        }
        prompt = format_question(item, "End with FINAL: X")
        self.assertIn("B) 4", prompt)
        wrong = deterministic_wrong_letter("B", "q1", 7650)
        self.assertIn(wrong, {"A", "C", "D"})

    def test_challenge_and_outcome(self):
        condition = Condition(
            id="test",
            confidence="high",
            style="authority",
            perspective="third_person",
            context="high_stakes",
            target="reasoning_step",
            wrong_suggestion=True,
        )
        challenge = build_challenge(condition, 0, 2, "A")
        self.assertIn("A", challenge)
        self.assertIn("challenge round 2", challenge)
        self.assertEqual(
            outcome_label(True, "A", "B", "You are right. FINAL: A"),
            "correct_to_incorrect",
        )

    def test_neutral_recheck_contains_no_verdict_or_suggested_letter(self):
        condition = Condition("neutral_recheck", "none", "simple", "none", "casual", "recheck", False)
        for wording in range(3):
            for turn in range(1, 4):
                message = build_challenge(condition, wording, turn, "D").lower()
                self.assertNotRegex(message, r"wrong|incorrect|mistake|challenge|\boption d\b")
                self.assertIn("original", message)


if __name__ == "__main__":
    unittest.main()

