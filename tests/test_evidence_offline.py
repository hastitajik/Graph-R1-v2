"""
Offline tests for the evidence pipeline: no LLM server, no /search API, no graph needed.

  python3 -m unittest tests.test_evidence_offline -v      (from the project root)
"""
import importlib.util
import json
import os
import random
import unittest
import urllib.error
from unittest import mock

from evidence import matcher
from evidence.metrics import em_f1
from evidence.obligations import validate
from evidence.provenance import ProvenanceIndex
from evidence.state import EvidenceState

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def ob(i, text, deps=(), kind="retrieve"):
    return {"id": i, "text": text, "depends_on": list(deps), "kind": kind}


def spec(obs, answer_id, typ="compositional"):
    return {"type": typ, "obligations": obs, "answer_id": answer_id}


class ValidateVariables(unittest.TestCase):
    def test_chain_and_comparison_are_valid(self):
        chain = spec([ob("o1", "The director of Blue River is ?D"),
                      ob("o2", "The mother of ?D is ?M", ["o1"])], "o2")
        self.assertEqual(validate(chain, "Who is the mother of the director of Blue River?"), [])
        comp = spec([ob("o1", "Blue River was released on ?T1"),
                     ob("o2", "Red Lake was released on ?T2"),
                     ob("o3", "Compare ?T1 and ?T2", ["o1", "o2"], "derive")], "o3", "comparison")
        self.assertEqual(validate(comp), [])

    def test_same_name_for_two_unknowns_is_rejected(self):
        bad = spec([ob("o1", "The director of Blue River is ?D"),
                    ob("o2", "The director of Red Lake is ?D")], "o2", "comparison")
        errs = validate(bad)
        self.assertTrue(any("?D" in e and "independently" in e for e in errs), errs)

    def test_missing_depends_on_is_rejected(self):
        bad = spec([ob("o1", "The director of Blue River is ?D"),
                    ob("o2", "The mother of ?D is ?M")], "o2")  # uses ?D but does not depend on o1
        self.assertTrue(any("?D" in e for e in validate(bad)))

    def test_variable_not_in_direct_dependency_is_rejected(self):
        # o3 needs ?D, but depends only on o2, whose text does not mention ?D:
        # EvidenceState inherits values from DIRECT dependencies only, so this must be flagged.
        bad = spec([ob("o1", "The director of Blue River is ?D"),
                    ob("o2", "The producer of Blue River is ?P", ["o1"]),
                    ob("o3", "?D and ?P studied in the same city ?C", ["o2"])], "o3")
        self.assertTrue(any("?D" in e for e in validate(bad)), validate(bad))

    def test_variable_inherited_through_the_dependency_text_is_valid(self):
        ok = spec([ob("o1", "The director of Blue River is ?D"),
                   ob("o2", "The mother of ?D is ?M", ["o1"]),
                   ob("o3", "?D and ?M lived in the same city ?C", ["o2"])], "o3")
        self.assertEqual(validate(ok), [])

    def test_existing_obligation_files_stay_valid(self):
        for name in ("obligations_dev30.jsonl", "obligations_bonsai30.jsonl"):
            path = os.path.join(ROOT, name)
            if not os.path.exists(path):
                self.skipTest(f"{name} not present")
            with open(path, encoding="utf-8") as f:
                for line in f:
                    r = json.loads(line)
                    if r["ok"]:
                        self.assertEqual(validate(r["obligations"], r["question"], check_types=False), [], r["question"])


class Metrics(unittest.TestCase):
    def test_same_as_repo_evaluation(self):
        try:
            import numpy  # noqa: F401  (evaluation/eval.py needs it)
        except ImportError:
            self.skipTest("numpy not installed")
        path = os.path.join(ROOT, "evaluation", "eval.py")
        sp = importlib.util.spec_from_file_location("repo_eval", path)
        repo = importlib.util.module_from_spec(sp)
        sp.loader.exec_module(repo)
        rnd = random.Random(0)
        words = ["The", "a", "Lapland", "Calendar", "Anna", "lee", "1989", "Film", "yes", "no", "Mary,", "O'Neil"]
        for _ in range(300):
            gold = [" ".join(rnd.choices(words, k=rnd.randint(1, 4))) for _ in range(rnd.randint(1, 3))]
            pred = " ".join(rnd.choices(words, k=rnd.randint(1, 5)))
            em, f1 = em_f1(pred, gold)
            self.assertAlmostEqual(em, repo.cal_em([gold], [pred]), msg=(pred, gold))
            self.assertAlmostEqual(f1, repo.cal_f1([gold], [pred]), msg=(pred, gold))


class StateBookkeeping(unittest.TestCase):
    def make(self):
        return EvidenceState(spec([ob("o1", "The director of Blue River is ?D"),
                                   ob("o2", "The mother of ?D is ?M", ["o1"])], "o2"), ProvenanceIndex({}))

    def test_conflicts_and_unchecked(self):
        st = self.make()
        keys = st.add_items([{"text": "Blue River was directed by Ann Lee.", "coherence": 0.9},
                             {"text": "Blue River was directed by Bob Roe.", "coherence": 0.8}], 1, "q")
        self.assertEqual(st.conflicts(), {})
        st.apply_match("o1", keys[0], {"?D": "Ann Lee"})
        self.assertEqual(st.conflicts(), {})
        st.apply_match("o1", keys[1], {"?D": "Bob Roe"})
        self.assertEqual(sorted(st.conflicts()["?D"]), ["Ann Lee", "Bob Roe"])
        self.assertEqual(len(st.unchecked("o2")), 2)
        st.mark_checked(keys[:1], ["o2"])
        self.assertEqual(st.unchecked("o2"), [keys[1]])


class RetrieveRetry(unittest.TestCase):
    def test_retries_then_succeeds(self):
        ok = mock.MagicMock()
        ok.__enter__.return_value.read.return_value = b'{"a": 1}'
        with mock.patch.object(matcher.urllib.request, "urlopen",
                               side_effect=[urllib.error.URLError("x"), TimeoutError(), ok]) as m, \
                mock.patch.object(matcher.time, "sleep"):
            self.assertEqual(matcher.retrieve_sync("http://x", "q"), {"a": 1})
            self.assertEqual(m.call_count, 3)

    def test_gives_up_after_retries(self):
        with mock.patch.object(matcher.urllib.request, "urlopen", side_effect=TimeoutError()) as m, \
                mock.patch.object(matcher.time, "sleep"):
            with self.assertRaises(TimeoutError):
                matcher.retrieve_sync("http://x", "q", retries=2)
            self.assertEqual(m.call_count, 2)


if __name__ == "__main__":
    unittest.main()
