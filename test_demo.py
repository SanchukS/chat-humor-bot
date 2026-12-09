import unittest

from demo import fictional_chat, replay


class ReplayTests(unittest.TestCase):
    def test_temporal_promotion(self):
        chat = fictional_chat()
        two = {r["case"]: r for r in replay(chat, min_uses=2)}
        three = {r["case"]: r for r in replay(chat, min_uses=3)}
        self.assertEqual(two["after_two"]["action"], "reply")
        self.assertEqual(two["after_two"]["uses"], 2)
        self.assertEqual(three["after_two"]["eligible_sources"], 0)
        self.assertEqual(three["after_three"]["uses"], 3)
        self.assertEqual(three["after_three"]["cue"], "запасная ложка")
        for lookup in two, three:
            self.assertEqual(lookup["not_closed"]["eligible_sources"], 0)
            self.assertEqual(lookup["tone"]["reason"], "tone_guard")

    def test_repeated_delivery_and_overlapping_contexts(self):
        chat = fictional_chat()
        baseline = replay(chat)
        by_case = {r["case"]: r for r in baseline}
        self.assertEqual(by_case["overlap"]["reason"], "overlap_cooldown")
        self.assertEqual(by_case["unrelated"]["action"], "skip")
        self.assertEqual(by_case["laughter"]["reason"], "already_in_context")
        self.assertEqual(replay([*chat, chat[6]]), baseline)
        with self.assertRaises(ValueError):
            replay([*chat, {**chat[6], "text": "modified"}])

    def test_no_future_changes_at_every_cutoff(self):
        chat = fictional_chat()
        for maturity in (2, 3):
            full = replay(chat, min_uses=maturity)
            for n in range(1, len(chat) + 1):
                self.assertEqual(replay(chat[:n], min_uses=maturity), full[:n])

    def test_sampling_and_empty_chat(self):
        self.assertEqual(replay([]), [])
        chat = fictional_chat()
        rows = replay(chat, step=5, window=10)
        self.assertEqual([r["message_id"] for r in rows], [5, 10])
