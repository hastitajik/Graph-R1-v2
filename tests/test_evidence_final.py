"""
Fixes found in the real trace of the first controller run (no network):
  - the self-reference guard no longer rejects the name inside a title qualifier
  - LLM search queries may only use names and numbers that come from the fact, the question or the passages
  - an obligation may not state a year the question does not give
  - the language-specific word lists live in evidence.lexicon

  python3 -m unittest tests.test_evidence_final -v
"""
import unittest

from evidence import lexicon
from evidence.controller import grounded
from evidence.obligations import type_words, validate
from evidence.state import is_self_reference


class SelfReference(unittest.TestCase):
    Q = "Where was the performer of song In My Car (Ringo Starr Song) born?"

    def test_name_inside_the_title_qualifier_is_a_valid_answer(self):
        self.assertFalse(is_self_reference("Ringo Starr", self.Q))

    def test_entity_the_question_names_is_still_rejected(self):
        q = "Who is the paternal grandfather of Boleslaw Januszowic?"
        self.assertTrue(is_self_reference("Boleslaw Januszowic", q))


class GroundedQueries(unittest.TestCase):
    def test_guessed_name_is_dropped(self):
        got = grounded(["Brecha 2009 film musical score James Newton Howard", "composer of Brecha 2009"],
                       "The composer of the film Brecha (2009 Film) is ?C", "Who composed Brecha?")
        self.assertEqual(got, ["composer of Brecha 2009"])

    def test_garbled_token_is_dropped(self):
        got = grounded(["bornasMirzaAbuZafar", "birthplace Bahadur Shah II"], "Where was Bahadur Shah II born?")
        self.assertEqual(got, ["birthplace Bahadur Shah II"])

    def test_names_from_the_passages_are_allowed(self):
        self.assertEqual(grounded(["Ann Lee director"], "q", "[Ann Lee] Ann Lee directed Blue River"),
                         ["Ann Lee director"])


class ObligationLeak(unittest.TestCase):
    @staticmethod
    def obl(texts):
        return {"type": "comparison", "answer_id": "o1",
                "obligations": [{"id": f"o{i + 1}", "text": t, "depends_on": [], "kind": "retrieve"}
                                for i, t in enumerate(texts)]}

    def test_year_not_in_the_question_is_reported(self):
        errs = validate(self.obl(["Brian Zahra was born on 1960"]), "Who was born earlier, Bruce or Brian Zahra?")
        self.assertTrue(any("1960" in e for e in errs), errs)

    def test_year_from_the_question_is_fine(self):
        q = "Who directed the film Santos Vega (1936 Film)?"
        self.assertEqual(validate(self.obl(["The director of the film Santos Vega (1936 Film) is ?D"]), q), [])


class TypeWords(unittest.TestCase):
    """The type word is read from the question's structure, so it works for any kind of entity."""

    def test_any_kind_of_entity(self):
        self.assertEqual(type_words("Who directed the film Blue River?"), ["film"])
        self.assertEqual(type_words("Which company was founded by the engineer Anna Rossi?"), ["engineer"])
        self.assertEqual(type_words("Where is the river Odra born?"), ["river"])

    def test_question_words_function_words_and_plurals_are_not_types(self):
        for q in ("Which country Ann Lee is from?", "Are both Ann Lee and Bo Roe from the same place?",
                  "Who is older, Ann Lee or Bo Roe?", "Are the bands Blue Sky and Red Lake from the same country?"):
            self.assertEqual(type_words(q), [], q)

    def test_no_part_of_a_name_is_taken_for_a_type(self):
        self.assertEqual(type_words("Who wrote Blue River?"), [])


class Layout(unittest.TestCase):
    def test_word_lists_are_in_the_lexicon(self):
        self.assertIn("the", lexicon.STOP_WORDS)
        self.assertTrue(lexicon.EARLIER.search("who was born first"))


if __name__ == "__main__":
    unittest.main()
