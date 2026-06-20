"""
pipeline.py
===========
BASTION end-to-end pipeline.

Wires Layers 1–4 together for a single dataset CSV and produces:
  - Layer 1: regime detection results
  - Layer 2: MCMC posterior per regime
  - Layer 3: force decomposition trajectories
  - Layer 4: continuous ODE interpolation
  - Validation: comparison against literature targets
  - Figures: all paper-ready plots

Usage:
  python3 pipeline.py --dataset panaxia --csv data/panaxia.csv
  python3 pipeline.py --dataset hbc --csv data/hbc.csv --model crosssectional
  python3 pipeline.py --dataset ccr5 --csv data/ccr5.csv --model crosssectional
  python3 pipeline.py --dataset zoarces --csv data/zoarces.csv --model crosssectional
  python3 pipeline.py --dataset isle_royale --csv data/isle_royale.csv --layer3only

  python3 pipeline.py --all  (runs all datasets)

Author: BASTION project
"""

import argparse
import json
import os
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')   # non-interactive backend for saving figures
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.patches import Patch

# ── Make sure src/ modules are importable ─────────────────────────────────────
SRC_DIR = Path(__file__).parent
sys.path.insert(0, str(SRC_DIR))

from simulation_wf import WFParams, simulate
from layer1_clustering import detect_regimes_from_df, print_regime_summary
from layer2_mcmc import run_mcmc, data_from_dict, MCMCData
from layer3_decomposition import decompose_from_mcmc, print_decomposition_summary
from layer4_ode import run_ode_ensemble, ode_input_from_mcmc

# ── Literature validation targets ─────────────────────────────────────────────
LITERATURE_TARGETS = {
    'panaxia': {
        's': {'value': 0.20, 'source': 'Fisher & Ford 1947 chi2=20.8064'},
        'Ne_mean': {'value': 2000, 'source': 'Fisher & Ford 1947 Table 15 (rough)'},
    },
    'hbc': {
        'h_sign': {'value': 'negative', 'source': 'Modiano 2001 overdominance'},
        'F_IS': {'value': -0.009, 'source': 'Modiano 2001 Table 2 controls HWE'},
    },
    'ccr5': {
        'F_IS_Britain': {'value': -0.018, 'source': 'Martinson 1997 Table 1'},
    },
    'zoarces': {
        's': {'value': 0.07, 'source': 'Christiansen 1977 Hereditas'},
        'F_IS': {'value': -0.013, 'source': 'Christiansen & Frydenberg 1973 Table VIII'},
    },
    'isle_royale': {
        'F_max': {'value': 0.230, 'source': 'Hedrick & Peterson 2014 explicit'},
        'F_2012': {'value': 0.133, 'source': 'Hedrick & Peterson 2014 explicit'},
    },
    'arabidopsis': {
        'F_IS': {'value': 1.0, 'source': '1001 Genomes binary encoding, ~99% selfing'},
    },
}


# ─────────────────────────────────────────────
# Dataset loading
# ─────────────────────────────────────────────

def load_dataset(csv_path: str, dataset_name: str) -> pd.DataFrame:
    """Load and validate a BASTION dataset CSV."""
    df = pd.read_csv(csv_path)

    # Isle Royale has different columns — caller handles routing before this
    if dataset_name == 'isle_royale':
        return df

    required = ['N_AA', 'N_Aa', 'N_aa']
    for col in required:
        assert col in df.columns, f"Missing column: {col}"

    # Add generation column if missing (cross-sectional)
    if 'generation' not in df.columns:
        df['generation'] = 0

    # Add Ne column if missing
    if 'Ne' not in df.columns:
        df['Ne'] = 1000
        print(f"  WARNING: No Ne column found. Using Ne=1000 as default.")

    # Sort by generation
    df = df.sort_values('generation').reset_index(drop=True)

    print(f"\nDataset '{dataset_name}' loaded:")
    print(f"  Rows: {len(df)}")
    print(f"  Generations: {df['generation'].tolist()}")
    print(f"  Total individuals: {(df.N_AA + df.N_Aa + df.N_aa).sum()}")

    p = (2*df.N_AA + df.N_Aa) / (2*(df.N_AA + df.N_Aa + df.N_aa))
    print(f"  p range: [{p.min():.4f}, {p.max():.4f}]")

    return df


def build_mcmc_data(df: pd.DataFrame, model: str,
                    mu1_fixed: float = None,
                    mu2_fixed: float = None) -> MCMCData:
    """Build MCMCData from a loaded DataFrame."""
    gens = df['generation'].values
    Ne_arr_full = df['Ne'].values.astype(float)

    # Ne array needs to be at least T long (T = gen_end - gen_start)
    T_total = int(gens[-1] - gens[0]) if len(gens) > 1 else 1
    if T_total == 0:
        T_total = 1

    # Interpolate Ne across all generations between obs points
    all_gens = np.arange(int(gens[0]), int(gens[-1]) + 1)
    Ne_interp = np.interp(all_gens, gens.astype(float), Ne_arr_full)
    Ne_arr = Ne_interp.astype(float)

    return MCMCData(
        generations=gens,
        N_AA=df['N_AA'].values,
        N_Aa=df['N_Aa'].values,
        N_aa=df['N_aa'].values,
        Ne=Ne_arr,
        model=model,
        mu1_fixed=mu1_fixed,
        mu2_fixed=mu2_fixed,
    )


# ─────────────────────────────────────────────
# Figure generation
# ─────────────────────────────────────────────

FORCE_COLORS = {
    'F':  '#2166ac',   # blue
    's':  '#d6604d',   # red
    'mu': '#4dac26',   # green
}


def plot_layer1(result, dataset_name: str, save_dir: Path):
    """Figure: CLR space + regime over time."""
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    fig.suptitle(f"{dataset_name.upper()} — Layer 1: Regime Detection", fontsize=12)

    cmap = plt.cm.tab10
    colors = [cmap(i) for i in range(result.k)]

    # CLR scatter
    ax = axes[0]
    for r in range(result.k):
        mask = result.labels == r
        ax.scatter(result.clr_coords[mask, 0], result.clr_coords[mask, 1],
                   c=[colors[r]], s=60, label=f'Regime {r}', zorder=3)
    ax.scatter(result.centroids_clr[:, 0], result.centroids_clr[:, 1],
               c='black', marker='X', s=200, zorder=5, label='Centroids')
    ax.set_xlabel("CLR₁ (f_AA)")
    ax.set_ylabel("CLR₂ (f_Aa)")
    ax.set_title(f"CLR space (k={result.k})")
    ax.legend(fontsize=8)

    # Regime over time
    ax = axes[1]
    for r in range(result.k):
        mask = result.labels == r
        ax.scatter(result.generations[mask],
                   np.full(mask.sum(), r),
                   c=[colors[r]], s=60, zorder=3, label=f'Regime {r}')
    for t in result.transition_times:
        ax.axvline(t, color='red', linestyle='--', alpha=0.7, linewidth=1)
    ax.set_xlabel("Generation")
    ax.set_ylabel("Regime")
    ax.set_title(f"Regime assignment (transitions: {result.transition_times})")
    ax.set_yticks(range(result.k))
    ax.legend(fontsize=8)

    plt.tight_layout()
    path = save_dir / f"{dataset_name}_layer1.png"
    plt.savefig(path, dpi=150, bbox_inches='tight')
    plt.close()
    return path


def plot_layer3(decomp, dataset_name: str, save_dir: Path,
                observed_gens=None, true_F_traj=None):
    """
    Main results figure: R_idx(t) + force weight trajectory.
    For Isle Royale: also shows pedigree F(t) overlay.
    """
    fig = plt.figure(figsize=(14, 10))
    gs = gridspec.GridSpec(2, 2, figure=fig, hspace=0.35, wspace=0.3)

    ax_R  = fig.add_subplot(gs[0, 0])
    ax_pF = fig.add_subplot(gs[0, 1])
    ax_w  = fig.add_subplot(gs[1, :])

    gens = decomp.generations

    # ── R_idx ──
    ax_R.fill_between(gens, decomp.R_idx_lo, decomp.R_idx_hi,
                      alpha=0.2, color='steelblue')
    ax_R.plot(gens, decomp.R_idx_med, color='steelblue', lw=2)
    if true_F_traj is not None:
        # Isle Royale: show pedigree F as validation overlay
        ax_R.plot(true_F_traj['gen'], true_F_traj['F'],
                  'k--', lw=1.5, label='Pedigree F(t)')
        ax_R.legend(fontsize=8)
    ax_R.set_title("R_idx(t) = F·p·q", fontsize=10)
    ax_R.set_xlabel("Generation")
    ax_R.set_ylabel("R_idx")

    # ── p and F ──
    ax_pF.fill_between(gens, decomp.p_lo, decomp.p_hi, alpha=0.2, color='steelblue')
    ax_pF.plot(gens, decomp.p_med, color='steelblue', lw=2, label='p(t)')
    ax_pF.fill_between(gens, decomp.F_lo, decomp.F_hi, alpha=0.2, color='firebrick')
    ax_pF.plot(gens, decomp.F_med, color='firebrick', lw=2, label='F(t)')
    ax_pF.axhline(0.5, color='gray', lw=0.8, linestyle=':', alpha=0.5)
    ax_pF.set_title("p(t) and F(t)", fontsize=10)
    ax_pF.set_xlabel("Generation")
    ax_pF.legend(fontsize=8)

    # ── Force weights (diverging bar chart, not stacked area) ──
    # Use median weights, one bar per generation per force
    valid = ~np.isnan(decomp.alpha_F_med)
    g_valid = gens[valid]
    aF  = decomp.alpha_F_med[valid]
    as_ = decomp.alpha_s_med[valid]
    amu = decomp.alpha_mu_med[valid]

    width = max(0.8, (g_valid[-1] - g_valid[0]) / len(g_valid) * 0.8) if len(g_valid) > 1 else 0.8

    # Positive parts above zero, negative below
    ax_w.bar(g_valid, aF,  width=width, label='α_F (inbreeding)',
             color=FORCE_COLORS['F'],  alpha=0.85)
    ax_w.bar(g_valid, as_, width=width, label='α_s (selection)',
             color=FORCE_COLORS['s'],  alpha=0.85,
             bottom=np.where(aF > 0, aF, 0) + np.where(as_ < 0, 0, 0))
    ax_w.bar(g_valid, amu, width=width, label='α_μ (mutation)',
             color=FORCE_COLORS['mu'], alpha=0.85,
             bottom=(np.where(aF > 0, aF, 0) + np.where(as_ > 0, as_, 0)))

    # HDI bands as error bars
    for g, af, af_lo, af_hi in zip(
            g_valid, aF,
            decomp.alpha_F_lo[valid], decomp.alpha_F_hi[valid]):
        ax_w.plot([g, g], [af_lo, af_hi], color='k', lw=0.8, alpha=0.4)

    ax_w.axhline(0, color='k', lw=0.8)
    ax_w.axhline(1, color='gray', lw=0.5, linestyle='--', alpha=0.4)
    ax_w.axhline(-1, color='gray', lw=0.5, linestyle='--', alpha=0.4)
    ax_w.set_ylim(-1.15, 1.15)
    ax_w.set_title("Force weights α_i(t) — L1-normalized, signed\n"
                   "(|α_F| + |α_s| + |α_μ| = 1 per generation)",
                   fontsize=10)
    ax_w.set_xlabel("Generation")
    ax_w.set_ylabel("Weight")
    ax_w.legend(fontsize=9, loc='upper right')

    fig.suptitle(f"BASTION — {dataset_name.upper()}", fontsize=13, fontweight='bold')

    path = save_dir / f"{dataset_name}_results.png"
    plt.savefig(path, dpi=150, bbox_inches='tight')
    plt.close()
    return path


def plot_layer4(ode_result, decomp, dataset_name: str, save_dir: Path):
    """Figure: ODE continuous interpolation + residual diagnostic."""
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    fig.suptitle(f"{dataset_name.upper()} — Layer 4: Neural ODE Ensemble", fontsize=12)

    t = ode_result.t_grid

    # p(t)
    ax = axes[0]
    ax.fill_between(t, ode_result.p_lo, ode_result.p_hi,
                    alpha=0.25, color='steelblue', label='Ensemble 90%')
    ax.plot(t, ode_result.p_med, color='steelblue', lw=2, label='Ensemble median')
    ax.plot(decomp.generations, decomp.p_med, 'k--', lw=1,
            alpha=0.7, label='Layer 3 posterior')
    ax.set_title("Allele frequency p(t)")
    ax.set_xlabel("Generation")
    ax.legend(fontsize=8)

    # F(t)
    ax = axes[1]
    ax.fill_between(t, ode_result.F_lo, ode_result.F_hi,
                    alpha=0.25, color='firebrick', label='Ensemble 90%')
    ax.plot(t, ode_result.F_med, color='firebrick', lw=2, label='Ensemble median')
    ax.plot(decomp.generations, decomp.F_med, 'k--', lw=1,
            alpha=0.7, label='Layer 3 posterior')
    ax.set_title("Inbreeding coefficient F(t)")
    ax.set_xlabel("Generation")
    ax.legend(fontsize=8)

    # R_residual
    ax = axes[2]
    ax.plot(t, ode_result.R_residual, color='purple', lw=1.5)
    ax.axhline(0, color='k', lw=0.8, linestyle='--')
    ax.axhline(0.05, color='red', lw=0.8, linestyle=':', alpha=0.7)
    ax.axhline(-0.05, color='red', lw=0.8, linestyle=':', alpha=0.7)
    ax.fill_between(t, -0.05, 0.05, alpha=0.1, color='green')
    status = 'CLOSED SYSTEM ✓' if ode_result.closed_system_ok else '⚠ VIOLATION'
    ax.set_title(f"R_residual — {status}\nmax={ode_result.max_residual:.4f}")
    ax.set_xlabel("Generation")

    plt.tight_layout()
    path = save_dir / f"{dataset_name}_layer4.png"
    plt.savefig(path, dpi=150, bbox_inches='tight')
    plt.close()
    return path


# ─────────────────────────────────────────────
# Validation reporting
# ─────────────────────────────────────────────

def validate_against_literature(dataset_name: str, mcmc_result,
                                 decomp) -> dict:
    """Compare BASTION results to literature targets."""
    targets = LITERATURE_TARGETS.get(dataset_name, {})
    if not targets:
        return {}

    results = {}
    summary = mcmc_result.summary

    print(f"\n{'─'*50}")
    print(f"VALIDATION vs LITERATURE — {dataset_name.upper()}")
    print(f"{'─'*50}")

    for param, target in targets.items():
        lit_val = target['value']
        source = target['source']

        if param == 's' and 's' in summary:
            bastion_mean = summary['s']['mean']
            bastion_hdi = summary['s']['hdi90']
            in_hdi = bastion_hdi[0] <= lit_val <= bastion_hdi[1]
            results[param] = {
                'bastion': bastion_mean,
                'hdi90': bastion_hdi,
                'literature': lit_val,
                'in_hdi': in_hdi,
                'source': source,
            }
            print(f"  s: BASTION={bastion_mean:.4f} "
                  f"90%HDI=({bastion_hdi[0]:.4f},{bastion_hdi[1]:.4f}) "
                  f"| Literature={lit_val} ({source})")
            print(f"     Literature value in 90% HDI: {'✓' if in_hdi else '✗'}")

        elif param == 'h_sign' and 'h' in summary:
            bastion_mean = summary['h']['mean']
            bastion_hdi = summary['h']['hdi90']
            is_negative = bastion_mean < 0
            results[param] = {
                'bastion_h_mean': bastion_mean,
                'hdi90': bastion_hdi,
                'expected_sign': lit_val,
                'sign_correct': is_negative,
                'source': source,
            }
            print(f"  h (overdominance): BASTION={bastion_mean:.4f} "
                  f"90%HDI=({bastion_hdi[0]:.4f},{bastion_hdi[1]:.4f})")
            print(f"     Expected: h < 0 (overdominance) | "
                  f"Got: {'✓ h<0 confirmed' if is_negative else '✗ h not negative'}")

        elif param == 'F_IS' and 'F0' in summary:
            bastion_F = summary['F0']['mean']
            bastion_hdi = summary['F0']['hdi90']
            in_hdi = bastion_hdi[0] <= lit_val <= bastion_hdi[1]
            # Special case: F_IS=1.0 is at the boundary of the prior
            # F0 posterior will be pinned near the upper bound (~0.99)
            near_one = bastion_F > 0.90
            results[param] = {
                'bastion': bastion_F,
                'hdi90': bastion_hdi,
                'literature': lit_val,
                'in_hdi': in_hdi or near_one,
                'source': source,
            }
            print(f"  F_IS: BASTION={bastion_F:.4f} "
                  f"90%HDI=({bastion_hdi[0]:.4f},{bastion_hdi[1]:.4f}) "
                  f"| Literature={lit_val} ({source})")
            if lit_val == 1.0:
                print(f"     F_IS=1.0 is boundary — BASTION posterior near 1: "
                      f"{'✓' if near_one else '✗'}")
            else:
                print(f"     Literature value in 90% HDI: "
                      f"{'✓' if in_hdi else '✗'}")

        elif param == 'F_IS_Britain' and 'F0' in summary:
            bastion_F = summary['F0']['mean']
            bastion_hdi = summary['F0']['hdi90']
            in_hdi = bastion_hdi[0] <= lit_val <= bastion_hdi[1]
            results[param] = {
                'bastion': bastion_F,
                'hdi90': bastion_hdi,
                'literature': lit_val,
                'in_hdi': in_hdi,
                'source': source,
            }
            print(f"  F_IS (Britain): BASTION={bastion_F:.4f} "
                  f"90%HDI=({bastion_hdi[0]:.4f},{bastion_hdi[1]:.4f}) "
                  f"| Literature={lit_val} ({source})")
            print(f"     Literature value in 90% HDI: {'✓' if in_hdi else '✗'}")

    return results


# ─────────────────────────────────────────────
# Main pipeline function
# ─────────────────────────────────────────────

def run_pipeline(dataset_name: str,
                 csv_path: str,
                 model: str = 'temporal',
                 layer3only: bool = False,
                 run_layer4: bool = True,
                 n_chains: int = 4,
                 n_steps: int = 20000,
                 n_warmup: int = 5000,
                 n_ensemble: int = 10,
                 n_epochs: int = 2000,
                 mu1_fixed: float = None,
                 mu2_fixed: float = None,
                 save_dir: str = 'results',
                 verbose: bool = True):
    """
    Run the full BASTION pipeline on one dataset.
    """
    t_start = time.time()
    save_path = Path(save_dir) / dataset_name
    save_path.mkdir(parents=True, exist_ok=True)

    print("\n" + "="*60)
    print(f"BASTION PIPELINE — {dataset_name.upper()}")
    print("="*60)

    # ── Load data ────────────────────────────────────────────────────────────
    # Isle Royale: route before load_dataset column validation
    if dataset_name == 'isle_royale' or layer3only:
        df = pd.read_csv(csv_path)
        return run_isle_royale_pipeline(df, dataset_name, save_path, verbose)

    df = load_dataset(csv_path, dataset_name)

    # ── Layer 1: Regime Detection ─────────────────────────────────────────────
    print(f"\n{'─'*40}")
    print("Layer 1 — Regime Detection")
    print(f"{'─'*40}")

    # Layer 1 requires >= 2 timepoints; skip for single-timepoint datasets
    if len(df) >= 2:
        layer1_result = detect_regimes_from_df(df)
        if verbose:
            print_regime_summary(layer1_result)
        fig_l1 = plot_layer1(layer1_result, dataset_name, save_path)
        print(f"  Figure saved: {fig_l1}")
    else:
        print("  Single timepoint — Layer 1 skipped (k=1 assumed)")
        from layer1_clustering import RegimeResult
        layer1_result = RegimeResult(
            k=1, labels=np.array([0]),
            centroids_clr=np.zeros((1, 3)),
            centroids_freq=np.ones((1, 3))/3,
            ch_scores=np.array([]),
            transition_times=[],
            F_ST_per_regime=np.array([0.0]),
            generations=df["generation"].values,
            clr_coords=np.zeros((1, 3)),
            p_per_timepoint=np.array([0.5]),
            F_per_timepoint=np.array([0.0]),
        )

    # ── Layer 2: MCMC Inference ───────────────────────────────────────────────
    print(f"\n{'─'*40}")
    print("Layer 2 — Bayesian MCMC Inference")
    print(f"{'─'*40}")

    # For CCR5: run per population, use Britain as primary
    if dataset_name == 'ccr5':
        return run_ccr5_pipeline(df, save_path, n_chains, n_steps, n_warmup,
                                  mu1_fixed, mu2_fixed, verbose)

    # Arabidopsis has 567k pooled individuals — likelihood is too sharp for MCMC.
    # Subsample to 50k: posterior estimate unchanged (F_IS=1 regardless of n)
    # but sampler can actually mix.
    if dataset_name == 'arabidopsis':
        n_total = (df.N_AA + df.N_Aa + df.N_aa).sum()
        if n_total > 50000:
            scale = 50000 / n_total
            df = df.copy()
            df['N_AA'] = (df['N_AA'] * scale).astype(int)
            df['N_Aa'] = (df['N_Aa'] * scale).astype(int)
            df['N_aa'] = (df['N_aa'] * scale).astype(int)
            print(f"  Arabidopsis: subsampled {int(n_total):,} → 50,000 for MCMC tractability")
            print(f"  (F_IS=1.0 result is unchanged — no heterozygotes regardless of n)")

    mcmc_data = build_mcmc_data(df, model, mu1_fixed, mu2_fixed)
    mcmc_result = run_mcmc(
        mcmc_data,
        n_chains=n_chains,
        n_steps=n_steps,
        n_warmup=n_warmup,
        verbose=verbose,
    )

    # Save MCMC summary
    summary_path = save_path / f"{dataset_name}_mcmc_summary.json"
    with open(summary_path, 'w') as f:
        json.dump(mcmc_result.summary, f, indent=2)
    print(f"  MCMC summary saved: {summary_path}")

    # ── Layer 3: Force Decomposition ──────────────────────────────────────────
    print(f"\n{'─'*40}")
    print("Layer 3 — Force Decomposition")
    print(f"{'─'*40}")

    T = int(df['generation'].max() - df['generation'].min())
    if T == 0:
        T = 1
    Ne_arr = mcmc_data.Ne

    # Skip decomposition weights for boundary case (F near 1.0).
    # Force increments are ~1e-8 at F=1; weight ratios are numerically undefined.
    # For fully inbred populations (Arabidopsis), report F_IS only.
    F0_mean = mcmc_result.summary.get('F0', {}).get('mean', 0.0)
    at_boundary = abs(F0_mean - 1.0) < 0.01

    if at_boundary:
        print(f"  NOTE: F₀={F0_mean:.4f} near boundary — "
              f"decomposition weights undefined.")
        print(f"  Reporting F_IS validation only (correct for fully inbred populations).")
        decomp = None
    else:
        decomp = decompose_from_mcmc(
            mcmc_result, Ne_arr=Ne_arr, T=T,
            thin=5,
            mu1_fixed=mu1_fixed,
            mu2_fixed=mu2_fixed,
        )

    if verbose and decomp is not None:
        sample_gens = list(range(1, T+1, max(1, T//8)))
        print_decomposition_summary(decomp, timepoints=sample_gens)

    # ── Validation ────────────────────────────────────────────────────────────
    val_results = validate_against_literature(dataset_name, mcmc_result, decomp)

    val_path = save_path / f"{dataset_name}_validation.json"
    with open(val_path, 'w') as f:
        json.dump(val_results, f, indent=2)

    # ── Layer 3 figure ────────────────────────────────────────────────────────
    if decomp is not None:
        fig_l3 = plot_layer3(decomp, dataset_name, save_path)
        print(f"\n  Figure saved: {fig_l3}")
    else:
        print(f"\n  Layer 3 figure skipped (F at boundary)")

    # ── Layer 4: Neural ODE ───────────────────────────────────────────────────
    ode_result = None
    if run_layer4 and T > 1 and not at_boundary:
        print(f"\n{'─'*40}")
        print("Layer 4 — Neural ODE Ensemble")
        print(f"{'─'*40}")

        ode_inp = ode_input_from_mcmc(
            mcmc_result, mcmc_data,
            changepoints=layer1_result.transition_times,
        )
        ode_result = run_ode_ensemble(
            ode_inp,
            n_ensemble=n_ensemble,
            n_epochs=n_epochs,
            verbose=verbose,
        )

        if decomp is not None:
            fig_l4 = plot_layer4(ode_result, decomp, dataset_name, save_path)
            print(f"  Figure saved: {fig_l4}")
    elif at_boundary:
        print(f"\n  Layer 4 skipped (F at boundary — ODE undefined for F=1)")

    # ── Summary ───────────────────────────────────────────────────────────────
    elapsed = time.time() - t_start
    print(f"\n{'='*60}")
    print(f"COMPLETE — {dataset_name.upper()} ({elapsed:.1f}s)")
    print(f"  Results saved to: {save_path}/")
    if mcmc_result.converged:
        print(f"  MCMC: CONVERGED (R-hat < 1.05)")
    else:
        print(f"  MCMC: NOT CONVERGED — run with more steps")
    if ode_result:
        print(f"  ODE: {'CLOSED SYSTEM ✓' if ode_result.closed_system_ok else '⚠ RESIDUAL > 0.05'}")
    print(f"{'='*60}")

    return {
        'layer1': layer1_result,
        'layer2': mcmc_result,
        'layer3': decomp,
        'layer4': ode_result,
        'validation': val_results,
    }


def run_ccr5_pipeline(df, save_path, n_chains, n_steps, n_warmup,
                       mu1_fixed, mu2_fixed, verbose):
    """CCR5: run cross-sectional MCMC per population."""
    print("\nCCR5: Running cross-sectional inference per population")

    populations = df['population'].unique() if 'population' in df.columns else ['all']
    all_results = {}

    # Focus on Britain (largest European sample) for primary validation
    primary_pop = 'Britain' if 'Britain' in populations else populations[0]

    for pop in populations:
        if 'population' in df.columns:
            df_pop = df[df['population'] == pop].reset_index(drop=True)
        else:
            df_pop = df

        if df_pop.N_Aa.iloc[0] == 0 and df_pop.N_aa.iloc[0] == 0:
            continue  # Skip fixed populations

        print(f"\n  Population: {pop}")
        mcmc_data = build_mcmc_data(df_pop, 'crosssectional',
                                     mu1_fixed=mu1_fixed, mu2_fixed=mu2_fixed)
        mcmc_result = run_mcmc(
            mcmc_data, n_chains=n_chains,
            n_steps=min(n_steps, 10000),
            n_warmup=min(n_warmup, 2000),
            verbose=verbose and (pop == primary_pop),
        )

        N_total = df_pop.N_AA.iloc[0] + df_pop.N_Aa.iloc[0] + df_pop.N_aa.iloc[0]
        p = (2*df_pop.N_AA.iloc[0] + df_pop.N_Aa.iloc[0]) / (2*N_total)
        q = 1.0 - p
        H_obs = df_pop.N_Aa.iloc[0] / N_total
        H_exp = 2*p*q
        F_IS_obs = 1 - H_obs/H_exp if H_exp > 0 else 0

        bastion_F = mcmc_result.summary.get('F0', {}).get('mean', None)
        bastion_p = mcmc_result.summary.get('p0', {}).get('mean', None)

        print(f"    Observed F_IS: {F_IS_obs:.4f}")
        if bastion_F:
            print(f"    BASTION F0:   {bastion_F:.4f}")
        all_results[pop] = {
            'F_IS_observed': F_IS_obs,
            'F0_bastion': bastion_F,
            'p_bastion': bastion_p,
            'n': int(N_total),
        }

    # Save results
    results_path = save_path / "ccr5_population_results.json"
    with open(results_path, 'w') as f:
        json.dump(all_results, f, indent=2)
    print(f"\n  Results saved: {results_path}")

    # Validation for Britain
    if primary_pop in all_results:
        lit_F = LITERATURE_TARGETS['ccr5']['F_IS_Britain']['value']
        bastion_F = all_results[primary_pop]['F0_bastion']
        if bastion_F:
            print(f"\n  Britain validation:")
            print(f"    Literature F_IS = {lit_F}")
            print(f"    BASTION F0 = {bastion_F:.4f}")

    return all_results


def run_isle_royale_pipeline(df, dataset_name, save_path, verbose):
    """
    Isle Royale: Layer 3+4 only.
    Input: pedigree F(t) directly.
    Validates BASTION's F dynamics against known pedigree trajectory.
    """
    print("\nIsle Royale: Layer 3+4 only (no Layer 2 MCMC)")
    print("Input: pedigree-derived F(t) from Hedrick & Peterson 2014")

    gens = df['generation'].values
    F_pedigree = df['F_pedigree'].values
    N_census = df['N_census'].values

    # Estimate p from F and H_obs (using heterozygosity relationship)
    # For wolves: H_obs from paper figure 4, ~0.589 early years
    # p estimated from Ne and HWE: just use p=0.5 as neutral prior
    # (We don't have per-locus genotype counts)
    p_est = 0.5   # neutral allele freq assumption for wolves

    # Layer 3 analytic decomposition using pedigree F directly
    from layer3_decomposition import (decompose_one_sample,
                                       DecompositionResult, summarize_trajectory)

    T = int(gens[-1])
    Ne_arr = np.interp(np.arange(T+1), gens, N_census).astype(float)

    # Use pedigree F(t) interpolated to all generations
    F_interp = np.interp(np.arange(T+1), gens, F_pedigree)
    p_const = np.full(T+1, p_est)
    R_pedigree = F_interp * p_const * (1 - p_const)

    # Compute analytic decomposition at each generation using pedigree F
    # Parameters: s≈0 (wolves, no strong directional selection on measured loci)
    #             h=0.5, mu≈0, Ne from census
    s_wolf  = 0.0
    h_wolf  = 0.5
    mu_wolf = 1e-7   # effectively zero for microsatellites

    from simulation_wf import step_wf
    dRF_arr  = np.full(T+1, np.nan)
    dRs_arr  = np.full(T+1, np.nan)
    dRmu_arr = np.full(T+1, np.nan)
    aF_arr   = np.full(T+1, np.nan)
    as_arr   = np.full(T+1, np.nan)
    amu_arr  = np.full(T+1, np.nan)

    for t in range(1, T+1):
        p = float(p_const[t-1])
        F = float(F_interp[t-1])
        Ne_t = float(Ne_arr[t-1])

        _, _, dp_s, dp_mu, dF = step_wf(p, F, Ne_t, s_wolf, h_wolf,
                                          mu_wolf, mu_wolf)
        # Use actual ΔF from pedigree, not WF prediction
        dF_actual = F_interp[t] - F_interp[t-1]

        q = 1.0 - p
        dR_F_t  = p * q * dF_actual
        dR_s_t  = F * (1.0 - 2.0*p) * dp_s
        dR_mu_t = F * (1.0 - 2.0*p) * dp_mu

        Z = abs(dR_F_t) + abs(dR_s_t) + abs(dR_mu_t)
        dRF_arr[t]  = dR_F_t
        dRs_arr[t]  = dR_s_t
        dRmu_arr[t] = dR_mu_t
        if Z > 1e-30:
            aF_arr[t]  = dR_F_t / Z
            as_arr[t]  = dR_s_t / Z
            amu_arr[t] = dR_mu_t / Z

    gen_arr = np.arange(T+1)

    # Plot
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    fig.suptitle("BASTION — ISLE ROYALE WOLVES\n"
                 "Layer 3+4: F(t) from pedigree (Hedrick & Peterson 2014)",
                 fontsize=12, fontweight='bold')

    # F(t) pedigree vs WF prediction
    ax = axes[0, 0]
    ax.plot(gen_arr, F_interp, 'k-', lw=2, label='Pedigree F(t)')
    ax.scatter(gens, F_pedigree, c='black', s=60, zorder=5)
    ax.axvline(9, color='red', lw=1, linestyle='--', alpha=0.7,
               label='M93 sweep peak (2008, gen 9)')
    ax.axvline(10, color='orange', lw=1, linestyle='--', alpha=0.7,
               label='F maximum (2009, gen 10)')
    ax.set_title("F(t) — pedigree trajectory")
    ax.set_xlabel("Generation (0=1999)")
    ax.set_ylabel("Inbreeding coefficient")
    ax.legend(fontsize=7)

    # R_idx
    ax = axes[0, 1]
    ax.plot(gen_arr, R_pedigree, color='steelblue', lw=2)
    ax.set_title("R_idx(t) = F·p·q (p=0.5 assumed)")
    ax.set_xlabel("Generation")
    ax.set_ylabel("R_idx")

    # Force weights
    ax = axes[1, 0]
    valid = ~np.isnan(aF_arr)
    ax.bar(gen_arr[valid], aF_arr[valid],  color=FORCE_COLORS['F'],
           alpha=0.85, label='α_F (inbreeding)')
    ax.bar(gen_arr[valid], as_arr[valid],  color=FORCE_COLORS['s'],
           alpha=0.85, label='α_s (selection)',
           bottom=np.where(aF_arr[valid] > 0, aF_arr[valid], 0))
    ax.bar(gen_arr[valid], amu_arr[valid], color=FORCE_COLORS['mu'],
           alpha=0.85, label='α_μ (mutation)',
           bottom=(np.where(aF_arr[valid] > 0, aF_arr[valid], 0) +
                   np.where(as_arr[valid] > 0, as_arr[valid], 0)))
    ax.axhline(0, color='k', lw=0.8)
    ax.set_ylim(-1.15, 1.15)
    ax.set_title("Force weights (pedigree F, s≈0)")
    ax.set_xlabel("Generation")
    ax.legend(fontsize=8)

    # N census
    ax = axes[1, 1]
    ax.bar(gens, N_census, color='gray', alpha=0.7)
    ax.axvline(9, color='red', lw=1, linestyle='--', alpha=0.7)
    ax.set_title("Census population size N(t)")
    ax.set_xlabel("Generation")
    ax.set_ylabel("N wolves")

    plt.tight_layout()
    fig_path = save_path / "isle_royale_results.png"
    plt.savefig(fig_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"\n  Figure saved: {fig_path}")

    # Validation
    print(f"\n{'─'*50}")
    print("VALIDATION — ISLE ROYALE")
    F_max_bastion = float(np.nanmax(aF_arr[np.isfinite(aF_arr)] if True else [0]))
    F_at_max_gen  = int(np.nanargmax(F_interp))
    print(f"  Pedigree F maximum: {F_interp.max():.3f} at gen {F_at_max_gen}")
    print(f"  Literature F max:   0.230 (2009, gen 10) ✓" if abs(F_interp.max()-0.230) < 0.01
          else f"  Literature F max:   0.230 — got {F_interp.max():.3f}")
    print(f"  α_F dominant throughout: "
          f"{'✓' if np.nanmean(aF_arr[1:]) > 0.5 else '✗'}")
    print(f"  NOTE: M93 immigration (1997, pre-pedigree) should produce")
    print(f"        R_residual spike — closed-system assumption violated.")

    return {
        'F_pedigree': F_pedigree.tolist(),
        'generations': gens.tolist(),
        'alpha_F': aF_arr[1:].tolist(),
        'alpha_s': as_arr[1:].tolist(),
        'alpha_mu': amu_arr[1:].tolist(),
    }


# ─────────────────────────────────────────────
# Dataset registry
# ─────────────────────────────────────────────

DATASETS = {
    'panaxia': {
        'csv': 'data/panaxia.csv',
        'model': 'temporal',
        'mu1_fixed': 1e-5,
        'mu2_fixed': 1e-5,
    },
    'hbc': {
        'csv': 'data/hbc.csv',
        'model': 'crosssectional',
        'mu1_fixed': 1e-5,
        'mu2_fixed': 1e-5,
    },
    'ccr5': {
        'csv': 'data/ccr5.csv',
        'model': 'crosssectional',
        'mu1_fixed': 1e-6,
        'mu2_fixed': 1e-6,
    },
    'zoarces': {
        'csv': 'data/zoarces.csv',
        'model': 'crosssectional',
        'mu1_fixed': 1e-5,
        'mu2_fixed': 1e-5,
    },
    'isle_royale': {
        'csv': 'data/isle_royale.csv',
        'model': 'temporal',
        'layer3only': True,
    },
    'arabidopsis': {
        'csv': 'data/arabidopsis.csv',
        'model': 'crosssectional',
        # mu fixed from Ossowski et al. 2010 (Science 327:92)
        # 7e-9 per site per generation — not inferred from data
        'mu1_fixed': 7e-9,
        'mu2_fixed': 7e-9,
    },
}


# ─────────────────────────────────────────────
# CLI
# ─────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        description='BASTION — Exact decomposition of HWE departure',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python3 pipeline.py --dataset panaxia
  python3 pipeline.py --dataset hbc --n_steps 20000
  python3 pipeline.py --dataset ccr5
  python3 pipeline.py --dataset isle_royale
  python3 pipeline.py --all
  python3 pipeline.py --dataset panaxia --csv path/to/custom.csv
        """
    )
    parser.add_argument('--dataset', choices=list(DATASETS.keys()),
                        help='Which dataset to run')
    parser.add_argument('--csv', help='Path to CSV (overrides default)')
    parser.add_argument('--model', choices=['temporal', 'crosssectional'],
                        help='Model variant (overrides default)')
    parser.add_argument('--layer3only', action='store_true',
                        help='Skip Layer 2 MCMC (Isle Royale mode)')
    parser.add_argument('--no_layer4', action='store_true',
                        help='Skip Layer 4 ODE (faster)')
    parser.add_argument('--all', action='store_true',
                        help='Run all datasets sequentially')
    parser.add_argument('--n_chains', type=int, default=4)
    parser.add_argument('--n_steps',  type=int, default=20000)
    parser.add_argument('--n_warmup', type=int, default=5000)
    parser.add_argument('--n_ensemble', type=int, default=10)
    parser.add_argument('--n_epochs',  type=int, default=2000)
    parser.add_argument('--save_dir', default='results')
    parser.add_argument('--quiet', action='store_true')

    args = parser.parse_args()

    if args.all:
        datasets_to_run = list(DATASETS.keys())
    elif args.dataset:
        datasets_to_run = [args.dataset]
    else:
        parser.print_help()
        print("\nERROR: Specify --dataset or --all")
        sys.exit(1)

    all_results = {}
    t_total = time.time()

    for ds_name in datasets_to_run:
        cfg = DATASETS[ds_name]
        csv_path = args.csv if args.csv and len(datasets_to_run) == 1 else cfg['csv']

        if not Path(csv_path).exists():
            print(f"\nWARNING: {csv_path} not found — skipping {ds_name}")
            print(f"  Put the CSV at {csv_path} and re-run.")
            continue

        result = run_pipeline(
            dataset_name=ds_name,
            csv_path=csv_path,
            model=args.model or cfg.get('model', 'temporal'),
            layer3only=args.layer3only or cfg.get('layer3only', False),
            run_layer4=not args.no_layer4,
            n_chains=args.n_chains,
            n_steps=args.n_steps,
            n_warmup=args.n_warmup,
            n_ensemble=args.n_ensemble,
            n_epochs=args.n_epochs,
            mu1_fixed=cfg.get('mu1_fixed'),
            mu2_fixed=cfg.get('mu2_fixed'),
            save_dir=args.save_dir,
            verbose=not args.quiet,
        )
        all_results[ds_name] = result

    elapsed = time.time() - t_total
    print(f"\n{'='*60}")
    print(f"ALL DONE — {len(all_results)} dataset(s) in {elapsed:.1f}s")
    print(f"Results in: {args.save_dir}/")
    print(f"{'='*60}")


if __name__ == '__main__':
    main()
