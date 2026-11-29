import pytest
from src.metrics import hit_at_k, reciprocal_rank_at_k, hit_rate_at_k, mrr_at_k


class TestHitAtK:

    def test_relevant_at_rank_1(self):
        assert hit_at_k(["d1", "d2", "d3"], ["d1"], k=3) == 1

    def test_relevant_at_rank_2(self):
        assert hit_at_k(["d2", "d1", "d3"], ["d1"], k=3) == 1

    def test_relevant_at_rank_3(self):
        assert hit_at_k(["d2", "d3", "d1"], ["d1"], k=3) == 1

    def test_relevant_at_rank_4_miss(self):
        assert hit_at_k(["d2", "d3", "d4", "d1"], ["d1"], k=3) == 0

    def test_no_relevant_at_all(self):
        assert hit_at_k(["d2", "d3", "d4"], ["d1"], k=3) == 0

    def test_multiple_relevant_in_top_k(self):
        assert hit_at_k(["d1", "d2", "d3"], ["d1", "d2"], k=3) == 1

    def test_empty_retrieved(self):
        assert hit_at_k([], ["d1"], k=3) == 0


class TestReciprocalRankAtK:

    def test_relevant_at_rank_1(self):
        assert reciprocal_rank_at_k(["d1", "d2", "d3"], ["d1"], k=3) == 1.0

    def test_relevant_at_rank_2(self):
        assert reciprocal_rank_at_k(["d2", "d1", "d3"], ["d1"], k=3) == 0.5

    def test_relevant_at_rank_3(self):
        assert reciprocal_rank_at_k(["d2", "d3", "d1"], ["d1"], k=3) == pytest.approx(1 / 3)

    def test_relevant_at_rank_4_zero(self):
        assert reciprocal_rank_at_k(["d2", "d3", "d4", "d1"], ["d1"], k=3) == 0.0

    def test_multiple_relevant_uses_first(self):
        """When multiple relevant docs exist, RR uses the first one found."""
        assert reciprocal_rank_at_k(["d4", "d1", "d2"], ["d1", "d2"], k=3) == 0.5

    def test_multiple_relevant_first_at_rank_1(self):
        assert reciprocal_rank_at_k(["d1", "d2", "d3"], ["d1", "d2"], k=3) == 1.0

    def test_empty_retrieved(self):
        assert reciprocal_rank_at_k([], ["d1"], k=3) == 0.0


class TestAggregateMetrics:
    """Tests for hit_rate_at_k and mrr_at_k (across queries)."""

    def test_worked_example(self):
        """
        Query 1: relevant at rank 1 → Hit=1, RR=1.0
        Query 2: relevant at rank 3 → Hit=1, RR=1/3
        Query 3: relevant at rank 4 → Hit=0, RR=0.0
        Hit Rate@3 = 2/3 ≈ 66.7%
        MRR@3 = (1.0 + 1/3 + 0.0) / 3 ≈ 0.4444
        """
        all_retrieved = [
            ["d1", "d2", "d3"],       # relevant d1 at rank 1
            ["d4", "d5", "d1"],       # relevant d1 at rank 3
            ["d2", "d3", "d4", "d1"], # relevant d1 at rank 4
        ]
        all_relevant = [["d1"], ["d1"], ["d1"]]

        assert hit_rate_at_k(all_retrieved, all_relevant, k=3) == pytest.approx(2 / 3)
        assert mrr_at_k(all_retrieved, all_relevant, k=3) == pytest.approx((1.0 + 1 / 3 + 0.0) / 3)

    def test_perfect_score(self):
        all_retrieved = [["d1", "d2"], ["d3", "d4"]]
        all_relevant = [["d1"], ["d3"]]
        assert hit_rate_at_k(all_retrieved, all_relevant, k=3) == 1.0
        assert mrr_at_k(all_retrieved, all_relevant, k=3) == 1.0

    def test_all_miss(self):
        all_retrieved = [["d2", "d3", "d4"], ["d5", "d6", "d7"]]
        all_relevant = [["d1"], ["d1"]]
        assert hit_rate_at_k(all_retrieved, all_relevant, k=3) == 0.0
        assert mrr_at_k(all_retrieved, all_relevant, k=3) == 0.0

    def test_empty_queries(self):
        assert hit_rate_at_k([], [], k=3) == 0.0
        assert mrr_at_k([], [], k=3) == 0.0
