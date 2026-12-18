import unittest

from services.bm25 import BM25DestinationMatch
from services.hnsw import HNSWDestinationMatch
from services.rrf import reciprocal_rank_fusion


def lexical(destination_id, score=1):
    return BM25DestinationMatch(destination_id, "ATH", "Athens", "Greece", score)


def vector(destination_id, distance=0.2):
    return HNSWDestinationMatch(destination_id, "ATH", "Athens", "Greece", distance)


class RRFTests(unittest.TestCase):
    def test_reference_formula_and_overlap(self):
        matches = reciprocal_rank_fusion([lexical(1), lexical(2)], [vector(2), vector(3)])
        self.assertEqual([match.destination_id for match in matches], [2, 1, 3])
        self.assertAlmostEqual(matches[0].score, 1 / 62 + 1 / 61)
        self.assertEqual((matches[0].bm25_rank, matches[0].hnsw_rank), (2, 1))
        self.assertEqual((matches[1].bm25_rank, matches[1].hnsw_rank), (1, None))

    def test_returns_top_ten_unique_destinations(self):
        matches = reciprocal_rank_fusion(
            [lexical(number) for number in range(1, 21)],
            [vector(number) for number in range(5, 25)],
        )
        self.assertEqual(len(matches), 10)
        self.assertEqual(len({match.destination_id for match in matches}), 10)
        self.assertTrue(all(match.bm25_rank and match.hnsw_rank for match in matches))
        self.assertEqual([match.score for match in matches], sorted((match.score for match in matches), reverse=True))

    def test_raw_score_scale_does_not_affect_fusion(self):
        first = reciprocal_rank_fusion([lexical(1, 1000000), lexical(2, 1)], [vector(2, 0.01), vector(1, 0.5)])
        second = reciprocal_rank_fusion([lexical(1, 0.0001), lexical(2, 0.000001)], [vector(2, 0.5), vector(1, 1)])
        self.assertEqual(first, second)
        self.assertEqual([match.destination_id for match in first], [1, 2])

    def test_duplicates_do_not_double_count_or_push_down_later_ranks(self):
        matches = reciprocal_rank_fusion([lexical(1), lexical(1), lexical(2)], [])
        self.assertEqual([match.destination_id for match in matches], [1, 2])
        self.assertAlmostEqual(matches[0].score, 1 / 61)
        self.assertEqual(matches[1].bm25_rank, 2)

    def test_empty_or_single_source_can_return_fewer_than_ten(self):
        self.assertEqual(reciprocal_rank_fusion([], []), [])
        matches = reciprocal_rank_fusion([], [vector(2)])
        self.assertEqual(len(matches), 1)
        self.assertIsNone(matches[0].bm25_rank)
        self.assertEqual(matches[0].hnsw_rank, 1)

    def test_invalid_parameters(self):
        for kwargs in ({"limit": 0}, {"limit": True}, {"k": -1}, {"k": 1.5}):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                reciprocal_rank_fusion([], [], **kwargs)
