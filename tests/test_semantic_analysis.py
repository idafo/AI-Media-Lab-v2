import unittest
import numpy as np

from engine.media.semantic import (
    rank_categories, classify_frame_embeddings, aggregate_prompt_scores
)


class SemanticAnalysisTests(unittest.TestCase):
    def test_rank_categories_returns_highest_similarity(self):
        scores = np.array([[0.1, 0.8, 0.2], [0.7, 0.2, 0.3]])
        labels, values = rank_categories(scores, ["scene", "combat", "effects"])
        self.assertEqual(labels, ("combat", "scene"))
        self.assertEqual(values, (0.8, 0.7))

    def test_embedding_classifier_normalizes_vectors(self):
        images = np.array([[10.0, 0.0], [0.0, 5.0]])
        texts = np.array([[1.0, 0.0], [0.0, 2.0]])
        result = classify_frame_embeddings(
            images, texts, ["character", "effects"], "test-model"
        )
        self.assertEqual(result.top_labels, ("character", "effects"))
        self.assertAlmostEqual(result.scores[0][0], 1.0)
        self.assertAlmostEqual(result.scores[1][1], 1.0)

    def test_aggregate_uses_top_two_prompt_scores_per_category(self):
        raw = np.array([[0.1, 0.8, 0.2, 0.4, 0.5, 0.3]])
        result = aggregate_prompt_scores(raw, category_count=2, prompts_per_category=3)
        np.testing.assert_allclose(result, [[0.5, 0.45]])

    def test_aggregate_rejects_invalid_dimensions(self):
        with self.assertRaises(ValueError):
            aggregate_prompt_scores(np.ones((2, 5)), 2, 3)

    def test_rejects_bad_shapes_and_zero_embeddings(self):
        with self.assertRaises(ValueError):
            rank_categories(np.array([1.0, 2.0]), ["a", "b"])
        with self.assertRaises(ValueError):
            classify_frame_embeddings(
                np.zeros((1, 2)), np.ones((1, 2)), ["a"], "test"
            )


if __name__ == "__main__":
    unittest.main()
