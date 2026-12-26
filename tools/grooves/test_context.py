"""Non-audio timing fixtures for context checks."""
import unittest
import numpy as np
from context import compare, fingerprints, audit


def fixture(votes=(True, True, True)):
    # Abstract test offsets and lane IDs, with a different scale per occurrence.
    events = []
    for center, scale, hit in zip((1800, 4900, 8100, 11400),
                                  (1., 1.04, .96, 1.), (False, *votes)):
        for t, lane in [(-1040, 1), (-860, 0), (-510, 3), (-280, 1),
                        (165, 0), (430, 3), (660, 1), (1020, 0)]:
            events.append((center + round(t*scale), lane))
        if hit:
            events.append((center, 1))
    return sorted(events)


class Tests(unittest.TestCase):
    def test_mask(self):
        rows = fixture()
        before = fingerprints(rows, [1800])
        after = fingerprints(sorted(rows + [(1800, 0), (1830, 3)]), [1800])
        np.testing.assert_array_equal(before, after)

    def test_tempo_and_nonoverlap(self):
        result = compare(fixture(), [(1800, 1, 8.)], 13000)
        self.assertEqual(len(result), 1)
        peers = result[0]['peers']
        self.assertEqual(sum(p['hit'] for p in peers), 3)
        anchors = sorted([1800] + [p['ms'] for p in peers])
        self.assertGreaterEqual(min(np.diff(anchors)), 2400)

    def test_repeated_rests_and_disagreement(self):
        for votes in [(False, False, False), (True, False, True)]:
            self.assertFalse(compare(fixture(votes), [(1800, 1, 8.)], 13000))

    def test_intentional_rest_needs_audio_support(self):
        quiet = np.zeros((13000, 4))
        x = quiet.copy()
        for t in (4900, 8100, 11400):
            x[t:t+22, 1] = 15
        self.assertFalse(audit(x, x, x, fixture()))
        src = x.copy()
        src[1800:1822, 1] = 15
        hits = audit(src, src, x, fixture())
        self.assertEqual([h['status'] for h in hits], ['supported'])
        self.assertFalse(audit(src, x, x, fixture()))

    def test_unique_fill(self):
        rows = [r for r in fixture() if r[0] > 3000]
        rows.extend((t, 2) for t in range(900, 2700, 110))
        self.assertFalse(compare(rows, [(1800, 2, 9.)], 13000))

    def test_misalignment(self):
        x = np.zeros((3000, 4))
        with self.assertRaises(ValueError):
            audit(x, x, x[:-1], fixture())

    def test_scorer_excludes_weak_and_duplicate_evidence(self):
        from evaluate import evaluate
        event = dict(ms=400, lane='kick')
        alert = dict(event, status='supported')
        weak = dict(ms=800, lane='snare', status='weak')
        scores = evaluate([event, weak], [alert, alert, weak], [event])
        self.assertEqual((scores['supported'], scores['unmatched'], scores['additional']), (1, 1, 0))

    def test_sustained_source_cannot_borrow_cleaned_attack(self):
        from context import candidates
        source = np.zeros((6000, 4))
        clean = source.copy()
        source[1700:1900, 1] = 18
        clean[1800:1900, 1] = 18
        render = np.zeros_like(source)
        render[3500:3700, 1] = 18
        self.assertFalse(candidates(source, clean, render, []))
        self.assertTrue(candidates(clean, clean, render, []))
