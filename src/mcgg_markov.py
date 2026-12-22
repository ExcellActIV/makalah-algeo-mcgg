"""
mcgg_markov.py - Exact Absorbing Markov Chain & Matrix Diagonalization engine
for Magic Chess: Go Go (MCGG) 3-Star (and 2-Star) hero shop rolling analysis.

All game parameters (shop odds, shared pool sizes, 5 slots/refresh, 2 Gold/refresh,
and live Lv. 9 Hero Library snapshot counts) are verified directly from live
in-game screenshots.
"""
from __future__ import annotations

import math
from typing import Any

import numpy as np

SLOTS_PER_REFRESH: int = 5
REFRESH_COST: int = 2
TARGET_2STAR: int = 3
TARGET_3STAR: int = 9

# Verified from Magic Chess: Go Go Hero Library (all 5 cost tiers):
# cost -> (unique_heroes_in_tier, copies_per_hero)
HERO_POOL: dict[int, tuple[int, int]] = {
    1: (8, 25),   # 200 total copies
    2: (11, 21),  # 231 total copies
    3: (12, 18),  # 216 total copies
    4: (12, 14),  # 168 total copies
    5: (9, 9),    #  81 total copies  (Grand total = 52 unique heroes, 896 copies)
}

# Verified shop tier probabilities per slot for Commander Levels 3..10:
# level -> (p_1g, p_2g, p_3g, p_4g, p_5g)
SHOP_ODDS: dict[int, tuple[float, float, float, float, float]] = {
    3:  (0.60, 0.30, 0.10, 0.00, 0.00),
    4:  (0.50, 0.35, 0.15, 0.00, 0.00),
    5:  (0.34, 0.35, 0.30, 0.01, 0.00),
    6:  (0.25, 0.30, 0.40, 0.05, 0.00),
    7:  (0.19, 0.28, 0.42, 0.10, 0.01),
    8:  (0.16, 0.26, 0.35, 0.18, 0.05),
    9:  (0.13, 0.22, 0.25, 0.26, 0.14),
    10: (0.06, 0.12, 0.22, 0.35, 0.25),
}

# Real live-match Hero Library snapshot captured at Commander Lv. 9:
# Remaining copies per unique hero in each tier (1..5 Gold).
LIVE_LV9_SNAPSHOT: dict[int, list[int]] = {
    1: [22, 15, 16, 21, 19, 25, 18, 24],                         # 160 / 200 remaining (40 taken)
    2: [18, 18, 20, 12, 21, 18, 18, 12, 20, 18, 19],             # 194 / 231 remaining (37 taken)
    3: [18, 6, 14, 12, 8, 14, 14, 13, 15, 15, 18, 18],           # 165 / 216 remaining (51 taken)
    4: [14, 11, 14, 12, 6, 11, 13, 10, 11, 14, 13, 12],          # 141 / 168 remaining (27 taken)
    5: [7, 8, 8, 8, 9, 9, 8, 7, 9],                              #  73 /  81 remaining ( 8 taken)
}


def single_refresh_hit_distribution(
    tier_prob: float,
    rem_target: int,
    rem_other: int,
    slots: int = SLOTS_PER_REFRESH,
) -> np.ndarray:
    """
    Exact distribution of k in {0, ..., slots} copies of the target hero revealed
    during one shop refresh of `slots` slots drawn WITHOUT replacement from the
    shared pool (where each slot independently rolls the hero's cost tier with
    probability `tier_prob`, then samples uniformly from remaining tier copies).
    """
    probs = np.zeros(slots + 1, dtype=np.float64)
    if tier_prob <= 0.0 or rem_target <= 0:
        probs[0] = 1.0
        return probs

    # dp[k, m] = probability after s slots of seeing k target copies and m other same-tier copies
    dp = np.zeros((slots + 1, slots + 1), dtype=np.float64)
    dp[0, 0] = 1.0

    for s in range(slots):
        nxt = np.zeros((slots + 1, slots + 1), dtype=np.float64)
        for k in range(s + 1):
            for m in range(s - k + 1):
                p = dp[k, m]
                if p == 0.0:
                    continue
                r_cur = max(0, rem_target - k)
                o_cur = max(0, rem_other - m)
                tot_cur = r_cur + o_cur
                if tot_cur == 0:
                    # Tier pool exhausted: slot cannot draw any hero from this tier
                    nxt[k, m] += p
                else:
                    p_hit = tier_prob * (r_cur / tot_cur)
                    p_other = tier_prob * (o_cur / tot_cur)
                    p_miss_tier = 1.0 - tier_prob
                    if r_cur > 0:
                        nxt[k + 1, m] += p * p_hit
                    if o_cur > 0:
                        nxt[k, m + 1] += p * p_other
                    nxt[k, m] += p * p_miss_tier
        dp = nxt

    probs = dp.sum(axis=1)
    # Guard floating-point rounding drift
    probs = np.clip(probs, 0.0, 1.0)
    probs /= probs.sum()
    return probs


def build_transition_matrix(
    level: int,
    cost: int,
    contested: int = 0,
    other_taken: int = 0,
    target: int = TARGET_3STAR,
    slots: int = SLOTS_PER_REFRESH,
) -> np.ndarray:
    """
    Build the (target + 1) x (target + 1) upper-triangular absorbing Markov
    transition matrix P for states i = 0, 1, ..., target copies owned.

    Parameters
    ----------
    level       : Commander level (3..10).
    cost        : Hero cost tier (1..5 Gold).
    contested   : Copies of the target hero held by other players (0..C_g).
    other_taken : Copies of OTHER heroes in the same cost tier held by lobby.
    target      : Target copies (9 for 3-Star, 3 for 2-Star).
    """
    if level not in SHOP_ODDS:
        raise ValueError(f"Unsupported Commander level: {level}")
    if cost not in HERO_POOL:
        raise ValueError(f"Unsupported hero cost tier: {cost}")

    n_heroes, copies_per_hero = HERO_POOL[cost]
    q = SHOP_ODDS[level][cost - 1]
    max_other = (n_heroes - 1) * copies_per_hero
    rem_other = max(0, max_other - other_taken)

    dim = target + 1
    P = np.zeros((dim, dim), dtype=np.float64)

    for i in range(target):
        rem_target = max(0, copies_per_hero - contested - i)
        hit_dist = single_refresh_hit_distribution(q, rem_target, rem_other, slots=slots)
        for k in range(slots + 1):
            j = min(target, i + k)
            P[i, j] += hit_dist[k]

    P[target, target] = 1.0
    return P


def is_target_reachable(
    level: int,
    cost: int,
    owned: int = 0,
    contested: int = 0,
    target: int = TARGET_3STAR,
) -> bool:
    """Check whether reaching `target` copies from `owned` is mathematically possible."""
    if owned >= target:
        return True
    _, copies_per_hero = HERO_POOL[cost]
    q = SHOP_ODDS[level][cost - 1]
    if q <= 0.0:
        return False
    max_obtainable = copies_per_hero - contested
    return max_obtainable >= target


def diagonalize_upper_triangular(P: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Exact analytical eigendecomposition of an upper-triangular Markov matrix P
    with strictly distinct diagonal eigenvalues lambda_k = P[k, k]:

        P = V @ diag(lam) @ V_inv

    Each eigenvector v_k is unit upper-triangular (v_{k,k} = 1, v_{m,k} = 0 for m > k)
    solved directly via back-substitution:
        v_{m,k} = (sum_{r=m+1}^{k} P_{m,r} * v_{r,k}) / (lambda_k - P_{m,m}).

    Because det(V) = 1, V_inv is also unit upper-triangular and computed directly
    by back-substitution solving V @ V_inv = I.
    """
    n = P.shape[0]
    lam = np.diag(P).copy()

    # Verify distinctness of eigenvalues
    for k in range(n):
        for m in range(k):
            if abs(lam[k] - lam[m]) < 1e-14:
                raise ValueError(
                    f"Repeated eigenvalue detected at indices ({m}, {k}): "
                    f"lam={lam[k]:.12f}; matrix is not strictly diagonalizable."
                )

    V = np.eye(n, dtype=np.float64)
    for k in range(1, n):
        for m in range(k - 1, -1, -1):
            rhs = float(np.dot(P[m, m + 1 : k + 1], V[m + 1 : k + 1, k]))
            V[m, k] = rhs / (lam[k] - P[m, m])

    # Invert unit upper-triangular matrix V by exact back-substitution
    V_inv = np.eye(n, dtype=np.float64)
    for k in range(1, n):
        for m in range(k - 1, -1, -1):
            V_inv[m, k] = -float(np.dot(V[m, m + 1 : k + 1], V_inv[m + 1 : k + 1, k]))

    return V, lam, V_inv


def matrix_power_diag(V: np.ndarray, lam: np.ndarray, V_inv: np.ndarray, n: int) -> np.ndarray:
    """Compute P^n = V @ diag(lam^n) @ V_inv in closed form."""
    return (V * (lam ** n)[np.newaxis, :]) @ V_inv


def prob_reach_target_after_n(
    level: int,
    cost: int,
    n_refreshes: int,
    owned: int = 0,
    contested: int = 0,
    other_taken: int = 0,
    target: int = TARGET_3STAR,
) -> float:
    """
    Exact cumulative probability P(reach `target` copies within `n_refreshes`
    refreshes starting from `owned` copies), computed via matrix diagonalization
    P^n = V D^n V^-1.
    """
    if owned >= target:
        return 1.0
    if not is_target_reachable(level, cost, owned=owned, contested=contested, target=target):
        return 0.0
    if n_refreshes <= 0:
        return 0.0

    P = build_transition_matrix(
        level=level, cost=cost, contested=contested, other_taken=other_taken, target=target
    )
    V, lam, V_inv = diagonalize_upper_triangular(P)
    # Only row `owned` of V and column `target` of V_inv are needed:
    # (P^n)_{owned, target} = sum_{k=owned}^{target} V[owned, k] * (lam[k]**n) * V_inv[k, target]
    val = float(np.sum(V[owned, :] * (lam ** n_refreshes) * V_inv[:, target]))
    return float(np.clip(val, 0.0, 1.0))


def cdf_curve_diagonalized(
    level: int,
    cost: int,
    max_refreshes: int,
    owned: int = 0,
    contested: int = 0,
    other_taken: int = 0,
    target: int = TARGET_3STAR,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Evaluate F(n) = (P^n)_{owned, target} for n = 0, 1, ..., max_refreshes
    using a SINGLE eigendecomposition P = V D V^-1 (O(T) scalar ops per n).
    """
    ns = np.arange(0, max_refreshes + 1, dtype=np.int64)
    if owned >= target:
        return ns, np.ones_like(ns, dtype=np.float64)
    if not is_target_reachable(level, cost, owned=owned, contested=contested, target=target):
        return ns, np.zeros_like(ns, dtype=np.float64)

    P = build_transition_matrix(
        level=level, cost=cost, contested=contested, other_taken=other_taken, target=target
    )
    V, lam, V_inv = diagonalize_upper_triangular(P)
    # Spectral weights c_k = V[owned, k] * V_inv[k, target]
    coeffs = V[owned, :] * V_inv[:, target]
    # Vectorized power evaluation: F(n) = sum_k c_k * (lam_k ** n)
    powers = lam[np.newaxis, :] ** ns[:, np.newaxis]
    cdf = np.clip(powers @ coeffs, 0.0, 1.0)
    cdf[0] = 0.0
    return ns, cdf


def expected_refreshes_and_gold(
    level: int,
    cost: int,
    owned: int = 0,
    contested: int = 0,
    other_taken: int = 0,
    target: int = TARGET_3STAR,
) -> dict[str, Any]:
    """
    Solve the absorbing Markov chain linear system (I - Q) t = 1 and fundamental
    matrix N = (I - Q)^{-1} via upper-triangular back-substitution to obtain:
      - expected_refreshes E[R]
      - std_refreshes      sigma(R)
      - expected_refresh_gold = 2 * E[R]
      - buy_gold              = cost * (target - owned)
      - expected_gold         = 2 * E[R] + buy_gold
      - median_refreshes (50% CDF), p80_refreshes (80% CDF), p90_refreshes (90% CDF)
    """
    if owned >= target:
        return {
            "reachable": True,
            "expected_refreshes": 0.0,
            "std_refreshes": 0.0,
            "expected_refresh_gold": 0.0,
            "buy_gold": 0.0,
            "expected_gold": 0.0,
            "median_refreshes": 0,
            "p80_refreshes": 0,
            "p90_refreshes": 0,
            "cond_V": 1.0,
        }

    if not is_target_reachable(level, cost, owned=owned, contested=contested, target=target):
        return {
            "reachable": False,
            "expected_refreshes": math.inf,
            "std_refreshes": math.inf,
            "expected_refresh_gold": math.inf,
            "buy_gold": float(cost * (target - owned)),
            "expected_gold": math.inf,
            "median_refreshes": None,
            "p80_refreshes": None,
            "p90_refreshes": None,
            "cond_V": math.inf,
        }

    P = build_transition_matrix(
        level=level, cost=cost, contested=contested, other_taken=other_taken, target=target
    )
    Q = P[:target, :target]
    A = np.eye(target, dtype=np.float64) - Q  # Upper-triangular, strictly positive diagonal

    # Solve A @ N = I for fundamental matrix N = (I - Q)^{-1} via back-substitution
    N = np.zeros((target, target), dtype=np.float64)
    for col in range(target):
        N[col, col] = 1.0 / A[col, col]
        for row in range(col - 1, -1, -1):
            s = float(np.dot(A[row, row + 1 : col + 1], N[row + 1 : col + 1, col]))
            N[row, col] = -s / A[row, row]

    ones = np.ones(target, dtype=np.float64)
    t_vec = N @ ones  # Expected refreshes from each state i
    # Exact variance of absorption time: var = (2N - I) t - t^2
    var_vec = (2.0 * N - np.eye(target)) @ t_vec - (t_vec ** 2)

    exp_r = float(t_vec[owned])
    std_r = float(math.sqrt(max(0.0, float(var_vec[owned]))))
    buy_gold = float(cost * (target - owned))
    exp_ref_gold = float(REFRESH_COST * exp_r)
    exp_tot_gold = exp_ref_gold + buy_gold

    # Quantiles (50%, 80%, 90%) directly from closed-form diagonalized CDF
    V, lam, V_inv = diagonalize_upper_triangular(P)
    cond_v = float(np.linalg.cond(V))
    coeffs = V[owned, :] * V_inv[:, target]

    def find_quantile(prob_target: float) -> int:
        # Geometric upper bound then exact integer scan
        hi = max(10, int(exp_r + 6.0 * std_r) + 20)
        while float(np.sum(coeffs * (lam ** hi))) < prob_target and hi < 100000:
            hi *= 2
        lo = 0
        while lo < hi:
            mid = (lo + hi) // 2
            val = float(np.sum(coeffs * (lam ** mid)))
            if val >= prob_target:
                hi = mid
            else:
                lo = mid + 1
        return lo

    return {
        "reachable": True,
        "expected_refreshes": exp_r,
        "std_refreshes": std_r,
        "expected_refresh_gold": exp_ref_gold,
        "buy_gold": buy_gold,
        "expected_gold": exp_tot_gold,
        "median_refreshes": find_quantile(0.50),
        "p80_refreshes": find_quantile(0.80),
        "p90_refreshes": find_quantile(0.90),
        "cond_V": cond_v,
        "eigenvalues": lam.tolist(),
    }


def monte_carlo_simulate(
    level: int,
    cost: int,
    owned: int = 0,
    contested: int = 0,
    other_taken: int = 0,
    target: int = TARGET_3STAR,
    trials: int = 50000,
    seed: int = 2026,
    slots: int = SLOTS_PER_REFRESH,
) -> dict[str, Any]:
    """
    Direct slot-by-slot Monte Carlo simulation of Magic Chess: Go Go shop refreshes
    without replacement (exact game rules), validating the analytical Markov model.
    """
    if not is_target_reachable(level, cost, owned=owned, contested=contested, target=target):
        return {
            "reachable": False,
            "trials": trials,
            "mean_refreshes": math.inf,
            "std_refreshes": math.inf,
            "refreshes": np.full(trials, np.inf),
        }

    rng = np.random.default_rng(seed)
    n_heroes, copies_per_hero = HERO_POOL[cost]
    q = SHOP_ODDS[level][cost - 1]
    rem_other_base = max(0, (n_heroes - 1) * copies_per_hero - other_taken)

    # Vectorized across all `trials` simultaneously for high speed
    cur_owned = np.full(trials, owned, dtype=np.int32)
    refreshes = np.zeros(trials, dtype=np.int32)
    active = cur_owned < target

    while np.any(active):
        idx = np.flatnonzero(active)
        m_act = len(idx)
        refreshes[idx] += 1

        r_cur = (copies_per_hero - contested - cur_owned[idx]).astype(np.int32)
        o_cur = np.full(m_act, rem_other_base, dtype=np.int32)
        hits = np.zeros(m_act, dtype=np.int32)

        for _ in range(slots):
            tot = r_cur + o_cur
            u = rng.random(m_act)
            in_tier = (u < q) & (tot > 0)
            if np.any(in_tier):
                # Conditional uniform draw from remaining tier pool
                p_hit_cond = np.zeros(m_act, dtype=np.float64)
                p_hit_cond[in_tier] = r_cur[in_tier] / tot[in_tier]
                u2 = rng.random(m_act)
                is_hit = in_tier & (u2 < p_hit_cond) & (r_cur > 0)
                is_other = in_tier & (~is_hit) & (o_cur > 0)
                hits[is_hit] += 1
                r_cur[is_hit] -= 1
                o_cur[is_other] -= 1

        cur_owned[idx] = np.minimum(target, cur_owned[idx] + hits)
        active = cur_owned < target

    return {
        "reachable": True,
        "trials": trials,
        "mean_refreshes": float(np.mean(refreshes)),
        "std_refreshes": float(np.std(refreshes, ddof=1)),
        "refreshes": refreshes,
    }
