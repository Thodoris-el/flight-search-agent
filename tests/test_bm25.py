import math
import unittest

from services.bm25 import DestinationDocument, rank_destinations_bm25


def document(destination_id, description, *, airport_code="ATH", city="", country=""):
    return DestinationDocument(destination_id, city, country, description, airport_code)


class BM25Tests(unittest.TestCase):
    def test_reference_score_for_single_match_in_equal_length_documents(self):
        matches = rank_destinations_bm25("beaches", [document(1, "beaches"), document(2, "museums")])
        self.assertEqual([match.destination_id for match in matches], [1])
        self.assertAlmostEqual(matches[0].score, math.log(2))

    def test_term_frequency_saturates_and_length_is_normalized(self):
        matches = rank_destinations_bm25("beach", [
            document(1, "beach beach beach"),
            document(2, "beach museums markets"),
            document(3, "beach " + "museums " * 20),
        ])
        self.assertEqual([match.destination_id for match in matches], [1, 2, 3])
        self.assertLess(matches[0].score, 3 * matches[1].score)

    def test_common_terms_still_have_positive_scores_and_ties_are_stable(self):
        matches = rank_destinations_bm25("warm", [document(2, "warm"), document(1, "warm")], limit=1)
        self.assertEqual([match.destination_id for match in matches], [1])
        self.assertGreater(matches[0].score, 0)

    def test_case_punctuation_and_repeated_query_words(self):
        documents = [document(1, "Beaches, cafés and nightlife!")]
        first = rank_destinations_bm25("BEACHES! CAFÉS", documents)
        repeated = rank_destinations_bm25("beaches cafés beaches", documents)
        self.assertEqual(first, repeated)

    def test_city_and_country_are_searchable(self):
        matches = rank_destinations_bm25("greece", [document(1, "Museums", city="Athens", country="Greece")])
        self.assertEqual([match.airport_code for match in matches], ["ATH"])

    def test_empty_no_overlap_and_unlinked_destinations(self):
        for query, documents in (
            ("", [document(1, "beaches")]),
            ("!!!", [document(1, "beaches")]),
            ("beaches", []),
            ("snow", [document(1, "beaches")]),
            ("beaches", [document(1, "beaches", airport_code=None)]),
            ("beaches", [document(1, "")]),
        ):
            with self.subTest(query=query, documents=documents):
                self.assertEqual(rank_destinations_bm25(query, documents), [])

    def test_invalid_limits(self):
        for limit in (0, -1, True, 1.5):
            with self.subTest(limit=limit), self.assertRaises(ValueError):
                rank_destinations_bm25("beaches", [], limit=limit)

    def test_eligibility_applies_before_limit_without_changing_corpus_statistics(self):
        documents = [document(1, "beach beach beach"), document(2, "beach museums markets")]
        full = rank_destinations_bm25("beach", documents)
        filtered = rank_destinations_bm25("beach", documents, limit=1, eligible_destination_ids={2})
        self.assertEqual([match.destination_id for match in filtered], [2])
        self.assertEqual(filtered[0].score, next(match.score for match in full if match.destination_id == 2))
        self.assertEqual(rank_destinations_bm25("beach", documents, eligible_destination_ids=set()), [])
