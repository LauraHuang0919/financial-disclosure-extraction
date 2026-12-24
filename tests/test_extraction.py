import json
import unittest

from disclosure_extraction import ground_candidate, passages, process, replay_demo, score


class ExtractionTest(unittest.TestCase):
    def test_replay_rejects_semantic_and_evidence_errors(self):
        report = replay_demo()
        self.assertEqual(report['after_grounding']['false_positives'], 3)
        self.assertEqual(report['after_review']['true_positives'], 2)
        self.assertEqual(report['after_review']['false_positives'], 0)
        self.assertEqual(report['after_review']['false_negatives'], 0)
        cases = {row['case']: row for row in report['results']}
        self.assertEqual(cases['fabricated-quote']['audit'][0]['stage'], 'grounding')
        self.assertEqual(cases['implemented-duration-cut']['audit'][0]['stage'], 'deduplication')
        for case in ('planned-trade', 'different-actor', 'cross-topic-mix'):
            self.assertEqual(cases[case]['audit'][0]['stage'], 'review')
            self.assertFalse(cases[case]['accepted'])

    def test_offsets_are_in_original_document(self):
        text = 'A background paragraph.\n\nRates rose. We expected strain. The fund sold bonds.'
        offset, excerpt = list(passages(text, max_chars=60))[1]
        record = ground_candidate(excerpt, offset, {
            'excerpt': excerpt, 'event': 'Rates rose', 'expectation': 'We expected strain', 'action': 'The fund sold bonds',
        })
        for evidence in record.values():
            self.assertEqual(text[evidence['start']:evidence['end']], evidence['text'])

    def test_ambiguous_and_overlapping_evidence_are_rejected(self):
        with self.assertRaisesRegex(ValueError, 'multiple'):
            ground_candidate('Rates rose. Rates rose.', 0, {
                'excerpt': 'Rates rose.', 'event': 'Rates', 'expectation': 'rose', 'action': '.',
            })
        with self.assertRaisesRegex(ValueError, 'overlap'):
            ground_candidate('Rates rose. We sold bonds.', 0, {
                'excerpt': 'Rates rose. We sold bonds.', 'event': 'Rates rose',
                'expectation': 'rose. We', 'action': 'We sold bonds',
            })

    def test_malformed_review_fails_before_accepting(self):
        text = 'Rates rose. We expected strain. The fund sold bonds.'
        candidate = {'excerpt': text, 'event': 'Rates rose', 'expectation': 'We expected strain', 'action': 'The fund sold bonds'}
        with self.assertRaisesRegex(ValueError, 'three boolean'):
            process(text, lambda _: [candidate], lambda *_: json.loads('{"implemented_by_fund":"true"}'))

    def test_extra_predictions_count_even_if_duplicate(self):
        triple = ('event', 'expectation', 'action')
        self.assertEqual(score([[triple]], [[triple, triple]])['false_positives'], 1)


if __name__ == '__main__':
    unittest.main()
