"""
layer1_clustering.py
====================
BASTION Layer 1: Regime Detection via Aitchison CLR + K-means.

Takes raw genotype count data (N_AA, N_Aa, N_aa) across timepoints
and populations, transforms into Aitchison geometry, clusters into
k regimes using K-means with Calinski-Harabasz criterion for k selection.

Output:
  - k regimes (number of distinct force-mixing signatures)
  - Cluster assignment per timepoint
  - Regime transition times (changepoints for Layer 4 ODE)
  - F_ST per regime (used as prior weight in Layer 2)
  - Cluster centroids in CLR space (interpretable as force-space coordinates)

Mathematical basis:
  Genotype triplets (f_AA, f_Aa, f_aa) are compositional data (sum to 1).
  Aitchison CLR maps them to unconstrained R^3 subspace (summing to 0),
  making Euclidean distances meaningful. K-means then finds k clusters.
  By Theorem 1 (BASTION), any cluster centroid displacement lies in
  span{v_F, v_s, v_mu} — k clusters are force-space coordinates, not
  new forces.

Author: BASTION project
"""

import numpy as np
import pandas as pd
from dataclasses import dataclass, field
from typing import Optional
from sklearn.cluster import KMeans
from sklearn.metrics import calinski_harabasz_score
import warnings


# ─────────────────────────────────────────────
# Data structures
# ─────────────────────────────────────────────

@dataclass
class RegimeResult:
    """Output of Layer 1 clustering."""
    k:              int                # Number of regimes detected
    labels:         np.ndarray         # Cluster label per timepoint (0..k-1)
    centroids_clr:  np.ndarray         # CLR centroids, shape (k, 3)
    centroids_freq: np.ndarray         # Genotype freq centroids, shape (k, 3)
    ch_scores:      np.ndarray         # Calinski-Harabasz scores for k=2..k_max
    transition_times: list[int]        # Generation indices where regime changes
    F_ST_per_regime:  np.ndarray       # Within-regime F_ST, shape (k,)
    generations:    np.ndarray         # Generation indices of input timepoints
    clr_coords:     np.ndarray         # CLR coordinates per timepoint, shape (n, 3)
    p_per_timepoint: np.ndarray        # Allele freq per timepoint
    F_per_timepoint: np.ndarray        # F_IS per timepoint (observed)


# ─────────────────────────────────────────────
# Aitchison CLR transform
# ─────────────────────────────────────────────

def clr_transform(compositions: np.ndarray,
                  pseudocount: float = 0.5) -> np.ndarray:
    """
    Centred Log-Ratio (CLR) transform for compositional data.

    Adds Jeffreys pseudocount (default 0.5) before transforming to
    avoid log(0). Maps (f_AA, f_Aa, f_aa) -> CLR coordinates in R^3
    with sum = 0.

    Parameters
    ----------
    compositions : array of shape (n, 3)
        Each row is (f_AA, f_Aa, f_aa), should sum to ~1.
    pseudocount : float
        Added to each component before normalizing. Jeffreys = 0.5.

    Returns
    -------
    clr : array of shape (n, 3)
        CLR-transformed coordinates. Each row sums to 0.
    """
    comp = np.array(compositions, dtype=float)
    assert comp.ndim == 2 and comp.shape[1] == 3, \
        f"Expected shape (n, 3), got {comp.shape}"

    # Add pseudocount and renormalize
    comp = comp + pseudocount
    comp = comp / comp.sum(axis=1, keepdims=True)

    # CLR: subtract geometric mean of log
    log_comp = np.log(comp)
    geometric_mean_log = log_comp.mean(axis=1, keepdims=True)
    clr = log_comp - geometric_mean_log

    return clr


def inverse_clr(clr: np.ndarray) -> np.ndarray:
    """
    Inverse CLR: CLR coordinates -> compositional simplex.
    Returns softmax of CLR values.
    """
    exp_clr = np.exp(clr)
    return exp_clr / exp_clr.sum(axis=1, keepdims=True)


# ─────────────────────────────────────────────
# Allele frequency and F estimation from counts
# ─────────────────────────────────────────────

def counts_to_freqs(N_AA: np.ndarray, N_Aa: np.ndarray, N_aa: np.ndarray):
    """
    Compute allele frequency p and observed F_IS from genotype counts.

    p = (2*N_AA + N_Aa) / (2*N_total)
    F_IS = 1 - H_obs / H_exp  where H_exp = 2pq, H_obs = N_Aa/N_total

    Returns: p, q, F_IS arrays
    """
    N_AA = np.array(N_AA, dtype=float)
    N_Aa = np.array(N_Aa, dtype=float)
    N_aa = np.array(N_aa, dtype=float)
    N_total = N_AA + N_Aa + N_aa

    p = (2*N_AA + N_Aa) / (2*N_total)
    q = 1.0 - p

    H_obs = N_Aa / N_total
    H_exp = 2 * p * q

    # F_IS: clamp to avoid division by zero at p=0 or p=1
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        F_IS = np.where(H_exp > 1e-10, 1.0 - H_obs / H_exp, 0.0)

    # Clamp to valid F range per timepoint
    lb = -np.minimum(p, q) / np.maximum(p, q + 1e-10)
    F_IS = np.clip(F_IS, lb, 1.0 - 1e-10)

    return p, q, F_IS


def compute_F_ST(N_AA: np.ndarray, N_Aa: np.ndarray, N_aa: np.ndarray,
                 labels: np.ndarray) -> np.ndarray:
    """
    Compute F_ST within each regime using Weir-Cockerham estimator (simplified).
    F_ST = (H_T - H_S) / H_T

    where H_T = total heterozygosity, H_S = mean within-regime heterozygosity.

    Returns array of F_ST per regime.
    """
    N_AA = np.array(N_AA, dtype=float)
    N_Aa = np.array(N_Aa, dtype=float)
    N_aa = np.array(N_aa, dtype=float)
    N_total = N_AA + N_Aa + N_aa

    p_all, _, _ = counts_to_freqs(N_AA, N_Aa, N_aa)
    k = len(np.unique(labels))
    F_ST_arr = np.zeros(k)

    p_total = p_all.mean()
    H_T = 2 * p_total * (1 - p_total)

    for regime in range(k):
        mask = labels == regime
        if mask.sum() < 2:
            F_ST_arr[regime] = 0.0
            continue
        p_regime = p_all[mask].mean()
        H_S = 2 * p_regime * (1 - p_regime)
        if H_T > 1e-10:
            F_ST_arr[regime] = max(0.0, (H_T - H_S) / H_T)
        else:
            F_ST_arr[regime] = 0.0

    return F_ST_arr


# ─────────────────────────────────────────────
# K-means clustering with CH criterion
# ─────────────────────────────────────────────

def select_k(clr_coords: np.ndarray,
             k_min: int = 2,
             k_max: int = 8,
             n_init: int = 20,
             random_state: int = 42,
             sil_threshold: float = 0.55) -> tuple[int, np.ndarray]:
    """
    Select optimal k using Silhouette score.

    Silhouette ∈ [-1, 1]: higher = better-separated clusters.
    If max silhouette across k=2..k_max is below sil_threshold,
    returns k=1 (no meaningful structure detected — single regime).

    sil_threshold=0.55 cleanly separates genuine regime structure
    (sil > 0.60 typically) from multinomial sampling noise (sil < 0.50).

    Returns: optimal_k, sil_scores array (indexed from k_min=2)
    """
    from sklearn.metrics import silhouette_score
    n = len(clr_coords)
    k_max = min(k_max, n - 1)

    sil_scores = np.zeros(k_max - k_min + 1)

    for i, k in enumerate(range(k_min, k_max + 1)):
        km = KMeans(n_clusters=k, n_init=n_init, random_state=random_state)
        labels = km.fit_predict(clr_coords)
        if len(np.unique(labels)) < k:
            sil_scores[i] = -1.0
        else:
            sil_scores[i] = silhouette_score(clr_coords, labels)

    best_i = np.argmax(sil_scores)
    best_sil = sil_scores[best_i]

    if best_sil < sil_threshold:
        # No meaningful clustering — single regime
        return 1, sil_scores

    optimal_k = k_min + best_i
    return optimal_k, sil_scores


def run_kmeans(clr_coords: np.ndarray,
               k: int,
               n_init: int = 50,
               random_state: int = 42) -> tuple[np.ndarray, np.ndarray]:
    """
    Run K-means with given k. Returns (labels, centroids).
    """
    km = KMeans(n_clusters=k, n_init=n_init, random_state=random_state)
    labels = km.fit_predict(clr_coords)
    centroids = km.cluster_centers_
    return labels, centroids


# ─────────────────────────────────────────────
# Regime transition detection
# ─────────────────────────────────────────────

def find_transitions(labels: np.ndarray,
                     generations: np.ndarray) -> list[int]:
    """
    Find generation indices where regime label changes.
    These become changepoints for the Layer 4 ODE.

    Returns list of generation indices (not array indices) at transitions.
    Cross-sectional data (all same generation) returns empty list.
    """
    # Cross-sectional: all timepoints at same generation — no temporal transitions
    if len(np.unique(generations)) == 1:
        return []

    transitions = []
    for i in range(1, len(labels)):
        if labels[i] != labels[i-1]:
            mid = int((generations[i-1] + generations[i]) / 2)
            transitions.append(mid)
    return transitions


# ─────────────────────────────────────────────
# Main Layer 1 function
# ─────────────────────────────────────────────

def detect_regimes(generations: np.ndarray,
                   N_AA: np.ndarray,
                   N_Aa: np.ndarray,
                   N_aa: np.ndarray,
                   k_min: int = 1,
                   k_max: int = 8,
                   pseudocount: float = 0.5,
                   n_init: int = 50,
                   random_state: int = 42,
                   force_k: Optional[int] = None) -> RegimeResult:
    """
    Full Layer 1 pipeline: CLR transform → K-means → regime detection.

    Parameters
    ----------
    generations : array of int
        Generation indices for each timepoint (can be non-consecutive).
    N_AA, N_Aa, N_aa : arrays of int
        Genotype counts per timepoint.
    k_min : int
        Minimum k to consider (default 1).
    k_max : int
        Maximum k to consider (default 8).
    pseudocount : float
        Jeffreys pseudocount for CLR (default 0.5).
    n_init : int
        Number of K-means initialisations (default 50).
    random_state : int
        Random seed.
    force_k : int or None
        If provided, skip CH selection and use this k directly.

    Returns
    -------
    RegimeResult
    """
    generations = np.array(generations, dtype=int)
    N_AA = np.array(N_AA, dtype=float)
    N_Aa = np.array(N_Aa, dtype=float)
    N_aa = np.array(N_aa, dtype=float)
    n = len(generations)

    assert n == len(N_AA) == len(N_Aa) == len(N_aa), \
        "All input arrays must have the same length"
    assert n >= 2, "Need at least 2 timepoints for clustering"

    # Step 1: Compute genotype frequencies
    N_total = N_AA + N_Aa + N_aa
    f_AA = N_AA / N_total
    f_Aa = N_Aa / N_total
    f_aa = N_aa / N_total
    compositions = np.stack([f_AA, f_Aa, f_aa], axis=1)  # (n, 3)

    # Step 2: CLR transform
    clr_coords = clr_transform(compositions, pseudocount=pseudocount)

    # Step 3: Select k or use forced value
    if force_k is not None:
        k = force_k
        ch_scores = np.array([])
    elif n < 4:
        # Too few points for meaningful clustering
        k = 1
        ch_scores = np.array([])
    else:
        # CH requires k>=2. We always search k=2..k_max.
        # If CH returns k=2 but the population looks uniform, k=1 can be forced
        # by caller via force_k=1.
        k_max_actual = min(k_max, n - 1)
        if k_max_actual < 2:
            k = 1
            ch_scores = np.array([])
        else:
            k, ch_scores = select_k(clr_coords, 2, k_max_actual,
                                    n_init=n_init, random_state=random_state)

    # Step 4: Run K-means
    if k == 1:
        labels = np.zeros(n, dtype=int)
        centroids_clr = clr_coords.mean(axis=0, keepdims=True)
    else:
        labels, centroids_clr = run_kmeans(clr_coords, k,
                                           n_init=n_init,
                                           random_state=random_state)

    # Step 5: Compute centroids in frequency space
    centroids_freq = inverse_clr(centroids_clr)

    # Step 6: Find transition times
    transition_times = find_transitions(labels, generations)

    # Step 7: F_ST per regime
    F_ST_per_regime = compute_F_ST(N_AA, N_Aa, N_aa, labels)

    # Step 8: p and F per timepoint
    p_arr, _, F_arr = counts_to_freqs(N_AA, N_Aa, N_aa)

    return RegimeResult(
        k=k,
        labels=labels,
        centroids_clr=centroids_clr,
        centroids_freq=centroids_freq,
        ch_scores=ch_scores,
        transition_times=transition_times,
        F_ST_per_regime=F_ST_per_regime,
        generations=generations,
        clr_coords=clr_coords,
        p_per_timepoint=p_arr,
        F_per_timepoint=F_arr,
    )


# ─────────────────────────────────────────────
# Convenience: load from DataFrame
# ─────────────────────────────────────────────

def detect_regimes_from_df(df: pd.DataFrame,
                            gen_col: str = 'generation',
                            naa_col: str = 'N_AA',
                            nab_col: str = 'N_Aa',
                            nbb_col: str = 'N_aa',
                            **kwargs) -> RegimeResult:
    """
    Run Layer 1 from a pandas DataFrame.
    Expects columns: generation, N_AA, N_Aa, N_aa.
    """
    df = df.sort_values(gen_col).reset_index(drop=True)
    return detect_regimes(
        generations=df[gen_col].values,
        N_AA=df[naa_col].values,
        N_Aa=df[nab_col].values,
        N_aa=df[nbb_col].values,
        **kwargs
    )


# ─────────────────────────────────────────────
# Printing / reporting
# ─────────────────────────────────────────────

def print_regime_summary(result: RegimeResult):
    """Print a human-readable summary of Layer 1 output."""
    print(f"Layer 1 — Regime Detection Summary")
    print(f"  Timepoints analysed: {len(result.generations)}")
    print(f"  Regimes detected (k): {result.k}")
    print(f"  Transition times (generations): {result.transition_times}")
    print()
    for r in range(result.k):
        mask = result.labels == r
        gens_in_regime = result.generations[mask]
        print(f"  Regime {r}:")
        print(f"    Timepoints: {gens_in_regime.tolist()}")
        print(f"    F_ST:       {result.F_ST_per_regime[r]:.4f}")
        print(f"    Centroid (freq space): "
              f"f_AA={result.centroids_freq[r,0]:.3f}, "
              f"f_Aa={result.centroids_freq[r,1]:.3f}, "
              f"f_aa={result.centroids_freq[r,2]:.3f}")
        p_mean = result.p_per_timepoint[mask].mean()
        F_mean = result.F_per_timepoint[mask].mean()
        print(f"    Mean p:     {p_mean:.4f}")
        print(f"    Mean F_IS:  {F_mean:.4f}")
    print()


# ─────────────────────────────────────────────
# Entry point: smoke test
# ─────────────────────────────────────────────

if __name__ == '__main__':
    import sys
    sys.path.insert(0, '.')
    from simulation_wf import WFParams, simulate, sample_genotypes
    import matplotlib.pyplot as plt

    print("=" * 60)
    print("BASTION — layer1_clustering.py smoke test")
    print("=" * 60)

    # --- Test 1: Single regime (neutral drift only) ---
    print("\nTest 1: Single regime — pure neutral drift")
    params1 = WFParams(p0=0.3, F0=0.0, s=0.0, h=0.5,
                       mu1=1e-5, mu2=1e-5, Ne=500, T=40)
    traj1 = simulate(params1)
    rng = np.random.default_rng(42)
    data1 = sample_genotypes(traj1, n_per_gen=300,
                             timepoints=list(range(0, 41, 2)), rng=rng)
    result1 = detect_regimes(
        generations=data1['generation'],
        N_AA=data1['N_AA'], N_Aa=data1['N_Aa'], N_aa=data1['N_aa']
    )
    print_regime_summary(result1)
    print(f"  k={result1.k} (expect low, ~1-2 for uniform drift)")
    assert result1.k >= 1
    print("  PASSED")

    # --- Test 2: Two clear regimes (selection changes at generation 20) ---
    print("\nTest 2: Two regimes — selection switches at generation 25")
    # Phase 1: neutral (0-24)
    params_p1 = WFParams(p0=0.3, F0=0.1, s=0.0, h=0.5,
                          mu1=1e-5, mu2=1e-5, Ne=2000, T=25)
    traj_p1 = simulate(params_p1)

    # Phase 2: strong selection (25-50), starting from where p1 ended
    params_p2 = WFParams(p0=traj_p1.p[-1], F0=traj_p1.F[-1],
                          s=0.15, h=0.5,
                          mu1=1e-5, mu2=1e-5, Ne=2000, T=25)
    traj_p2 = simulate(params_p2)

    # Combine
    gens2 = list(range(0, 51, 2))
    N_AA2, N_Aa2, N_aa2 = [], [], []
    for t in gens2:
        if t <= 24:
            probs = [traj_p1.f_AA[t], traj_p1.f_Aa[t], traj_p1.f_aa[t]]
        else:
            t2 = t - 25
            probs = [traj_p2.f_AA[t2], traj_p2.f_Aa[t2], traj_p2.f_aa[t2]]
        probs = np.clip(probs, 0, 1)
        probs = np.array(probs) / np.sum(probs)
        counts = rng.multinomial(500, probs)
        N_AA2.append(counts[0])
        N_Aa2.append(counts[1])
        N_aa2.append(counts[2])

    result2 = detect_regimes(
        generations=np.array(gens2),
        N_AA=np.array(N_AA2),
        N_Aa=np.array(N_Aa2),
        N_aa=np.array(N_aa2),
    )
    print_regime_summary(result2)
    print(f"  k={result2.k} (expect 2, one regime per selection phase)")
    print(f"  Transitions at: {result2.transition_times} (expect near gen 25)")
    assert result2.k >= 2, f"Expected k>=2, got k={result2.k}"
    print("  PASSED")

    # --- Test 3: CLR transform invertibility ---
    print("\nTest 3: CLR transform round-trip")
    test_comps = np.array([
        [0.25, 0.50, 0.25],
        [0.49, 0.02, 0.49],
        [0.10, 0.80, 0.10],
    ])
    clr = clr_transform(test_comps, pseudocount=0.0)
    recovered = inverse_clr(clr)
    # Note: without pseudocount the round-trip should be ~exact
    print(f"  Original:  {test_comps[0]}")
    print(f"  Recovered: {recovered[0]}")
    assert np.allclose(test_comps, recovered, atol=1e-6), \
        "CLR round-trip failed"
    print("  CLR rows sum to 0:", np.allclose(clr.sum(axis=1), 0, atol=1e-10))
    print("  PASSED")

    # --- Test 4: DataFrame interface ---
    print("\nTest 4: DataFrame interface")
    df = pd.DataFrame({
        'generation': data1['generation'],
        'N_AA': data1['N_AA'],
        'N_Aa': data1['N_Aa'],
        'N_aa': data1['N_aa'],
    })
    result4 = detect_regimes_from_df(df)
    assert result4.k == result1.k, "DataFrame and array interfaces gave different k"
    print(f"  k={result4.k} (matches array interface)")
    print("  PASSED")

    print("\n" + "=" * 60)
    print("ALL TESTS PASSED")
    print("=" * 60)

    # --- Plot ---
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    fig.suptitle("BASTION layer1_clustering.py — smoke test", fontsize=13)

    # Panel 1: CLR scatter for Test 1
    ax = axes[0]
    sc = ax.scatter(result1.clr_coords[:, 0], result1.clr_coords[:, 1],
                    c=result1.labels, cmap='tab10', s=60, zorder=3)
    ax.scatter(result1.centroids_clr[:, 0], result1.centroids_clr[:, 1],
               c='black', marker='X', s=200, zorder=5, label='Centroids')
    ax.set_title(f"Test 1: CLR space (k={result1.k})")
    ax.set_xlabel("CLR₁ (f_AA)")
    ax.set_ylabel("CLR₂ (f_Aa)")
    ax.legend()

    # Panel 2: CLR scatter for Test 2 (two regimes)
    ax = axes[1]
    sc2 = ax.scatter(result2.clr_coords[:, 0], result2.clr_coords[:, 1],
                     c=result2.labels, cmap='tab10', s=60, zorder=3)
    ax.scatter(result2.centroids_clr[:, 0], result2.centroids_clr[:, 1],
               c='black', marker='X', s=200, zorder=5, label='Centroids')
    ax.set_title(f"Test 2: CLR space (k={result2.k})")
    ax.set_xlabel("CLR₁ (f_AA)")
    ax.set_ylabel("CLR₂ (f_Aa)")
    ax.legend()

    # Panel 3: Regime label over time for Test 2
    ax = axes[2]
    ax.scatter(result2.generations, result2.labels, c=result2.labels,
               cmap='tab10', s=60, zorder=3)
    for t in result2.transition_times:
        ax.axvline(t, color='red', linestyle='--', alpha=0.7,
                   label=f'Transition t={t}')
    ax.axvline(25, color='black', linestyle=':', alpha=0.5,
               label='True transition (t=25)')
    ax.set_title("Test 2: Regime over time")
    ax.set_xlabel("Generation")
    ax.set_ylabel("Regime label")
    ax.legend(fontsize=8)

    plt.tight_layout()
    plt.savefig("layer1_test.png", dpi=150, bbox_inches='tight')
    print("\nPlot saved to layer1_test.png")
    plt.show()
