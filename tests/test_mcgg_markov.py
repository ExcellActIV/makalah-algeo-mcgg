"""
TDD test suite for Magic Chess: Go Go Markov Chain & Matrix Diagonalization engine.
Written BEFORE src/mcgg_markov.py per test-driven-development workflow.
"""
from __future__ import annotations

import math
import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from mcgg_markov import (
    HERO_POOL,
    LIVE_LV9_SNAPSHOT,
    REFRESH_COST,
    SHOP_ODDS,
    SLOTS_PER_REFRESH,
    TARGET_3STAR,
    build_transition_matrix,
    diagonalize_upper_triangular,
    expected_refreshes_and_gold,
    is_target_reachable,
    monte_carlo_simulate,
    prob_reach_target_after_n,
)


class TestMCGGConstants(unittest.TestCase):
    def test_shop_odds_rows_sum_to_one(self):
        self.assertEqual(SLOTS_PER_REFRESH, 5)
        self.assertEqual(REFRESH_COST, 2)
        self.assertEqual(TARGET_3STAR, 9)
        for lvl in range(3, 11):
            self.assertIn(lvl, SHOP_ODDS)
            self.assertAlmostEqual(sum(SHOP_ODDS[lvl]), 1.0, places=12)

    def test_verified_screenshot_odds_and_pools(self):
        # Directly verified from user's live MCGG screenshots
        self.assertEqual(SHOP_ODDS[4], (0.50, 0.35, 0.15, 0.00, 0.00))
        self.assertEqual(SHOP_ODDS[8], (0.16, 0.26, 0.35, 0.18, 0.05))
        self.assertEqual(SHOP_ODDS[9], (0.13, 0.22, 0.25, 0.26, 0.14))
        self.assertEqual(SHOP_ODDS[10], (0.06, 0.12, 0.22, 0.35, 0.25))
        self.assertEqual(HERO_POOL[1], (8, 25))
        self.assertEqual(HERO_POOL[2], (11, 21))
        self.assertEqual(HERO_POOL[3], (12, 18))
        self.assertEqual(HERO_POOL[4], (12, 14))
        self.assertEqual(HERO_POOL[5], (9, 9))
        total_copies = sum(h * c for h, c in HERO_POOL.values())
        self.assertEqual(total_copies, 896)
        self.assertEqual(len(LIVE_LV9_SNAPSHOT[4]), 12)
        self.assertEqual(sum(LIVE_LV9_SNAPSHOT[4]), 141)


class TestTransitionMatrixAndDiagonalization(unittest.TestCase):
    def test_row_stochastic_upper_triangular_and_strictly_increasing_eigenvalues(self):
        P = build_transition_matrix(level=9, cost=4, contested=0, other_taken=20)
        self.assertEqual(P.shape, (10, 10))
        # Upper triangular: zero below main diagonal
        self.assertTrue(np.allclose(np.tril(P, k=-1), 0.0, atol=1e-15))
        # Nonnegative and row sums == 1
        self.assertTrue(np.all(P >= -1e-15))
        self.assertTrue(np.allclose(P.sum(axis=1), 1.0, atol=1e-13))
        # Absorbing state 9
        self.assertAlmostEqual(P[9, 9], 1.0, places=15)
        # Strictly increasing diagonal eigenvalues: 0 < lam_0 < ... < lam_8 < lam_9 = 1
        diag = np.diag(P)
        for i in range(9):
            self.assertLess(diag[i], diag[i + 1])

    def test_exact_upper_triangular_diagonalization_reconstructs_P_and_P_power_n(self):
        P = build_transition_matrix(level=9, cost=4, contested=2, other_taken=25)
        V, lam, V_inv = diagonalize_upper_triangular(P)
        # Unit upper triangular V with det(V) == 1
        self.assertTrue(np.allclose(np.tril(V, k=-1), 0.0, atol=1e-14))
        self.assertTrue(np.allclose(np.diag(V), 1.0, atol=1e-14))
        self.assertAlmostEqual(float(np.linalg.det(V)), 1.0, places=12)
        # Exact reconstruction V D V^-1 == P
        P_rec = V @ np.diag(lam) @ V_inv
        self.assertLess(float(np.max(np.abs(P_rec - P))), 1e-11)
        # Exact power V D^n V^-1 == P^n for n = 1, 10, 25, 60
        for n in (1, 10, 25, 60):
            Pn_exact = np.linalg.matrix_power(P, n)
            Pn_diag = V @ np.diag(lam ** n) @ V_inv
            self.assertLess(float(np.max(np.abs(Pn_diag - Pn_exact))), 1e-10)

    def test_boundary_state_accumulation_at_absorbing_state_9(self):
        # Starting at i=7 (need 2 more copies) with high odds (Lv.4, 1-Gold)
        P = build_transition_matrix(level=4, cost=1, contested=0, other_taken=0)
        # Row 7 must put all mass of >=2 hits into column 9, summing to 1.0
        self.assertAlmostEqual(float(P[7].sum()), 1.0, places=14)
        self.assertGreater(P[7, 9], 0.0)
        self.assertEqual(P[7, 7] + P[7, 8] + P[7, 9], P[7].sum())

    def test_fundamental_matrix_matches_monte_carlo_validation(self):
        # Lv. 8, 3-Gold uncontested with 30 other 3-gold units removed
        stats = expected_refreshes_and_gold(level=8, cost=3, owned=0, contested=0, other_taken=30)
        self.assertTrue(stats["reachable"])
        # Expected gold = 2 * E[R] + cost * (9 - owned)
        self.assertAlmostEqual(
            stats["expected_gold"], 2.0 * stats["expected_refreshes"] + 3 * 9, places=10
        )
        mc = monte_carlo_simulate(
            level=8, cost=3, owned=0, contested=0, other_taken=30, trials=25000, seed=42
        )
        # Analytical expected refreshes must agree with 25k MC within 2%
        rel_err = abs(mc["mean_refreshes"] - stats["expected_refreshes"]) / stats["expected_refreshes"]
        self.assertLess(rel_err, 0.02)
        # CDF at n = 20 refreshes via diagonalization must agree with MC within 0.012
        p20_diag = prob_reach_target_after_n(
            level=8, cost=3, n_refreshes=20, owned=0, contested=0, other_taken=30
        )
        p20_mc = float(np.mean(mc["refreshes"] <= 20))
        self.assertLess(abs(p20_diag - p20_mc), 0.012)

    def test_infeasible_contested_and_zero_odds_cases(self):
        # 5-Gold hero has only 9 total copies: even 1 contested (8/9) makes 3-Star impossible from owned=0!
        s_5g = expected_refreshes_and_gold(level=10, cost=5, owned=0, contested=1, other_taken=0)
        self.assertFalse(s_5g["reachable"])
        self.assertTrue(math.isinf(s_5g["expected_refreshes"]))
        self.assertEqual(
            prob_reach_target_after_n(level=10, cost=5, n_refreshes=50, owned=0, contested=1), 0.0
        )
        # 4-Gold hero at 6/14 remaining (8 contested) is also impossible from owned=0
        s_4g = expected_refreshes_and_gold(level=9, cost=4, owned=0, contested=8, other_taken=19)
        self.assertFalse(s_4g["reachable"])
        # 4-Gold hero at Lv. 4 has 0% shop probability -> unreachable
        s_zero = expected_refreshes_and_gold(level=4, cost=4, owned=0, contested=0, other_taken=0)
        self.assertFalse(s_zero["reachable"])

    def test_2star_target_mode(self):
        # 5-Gold 8/9 (1 contested) IS reachable for 2-Star (target=3 copies)!
        s_2star = expected_refreshes_and_gold(
            level=9, cost=5, owned=0, contested=1, other_taken=7, target=3
        )
        self.assertTrue(s_2star["reachable"])
        self.assertGreater(s_2star["expected_refreshes"], 0.0)

    def test_all_34_feasible_level_cost_pairs_diagonalize_accurately(self):
        checked = 0
        for lvl in range(3, 11):
            for cost in range(1, 6):
                if not is_target_reachable(lvl, cost):
                    continue
                P = build_transition_matrix(lvl, cost)
                V, lam, V_inv = diagonalize_upper_triangular(P)
                Pn_diag = (V * (lam ** 30)[np.newaxis, :]) @ V_inv
                Pn_ref = np.linalg.matrix_power(P, 30)
                self.assertLess(float(np.max(np.abs(Pn_diag - Pn_ref))), 1e-6)
                checked += 1
        self.assertEqual(checked, 34)


if __name__ == "__main__":
    unittest.main()
