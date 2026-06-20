"""
simulation_calibration.py
=========================
BASTION Section 4: Simulation-Based Calibration Study.

Generates 200 synthetic populations with known ground-truth parameters
from the WF recursion, runs the full BASTION pipeline on each, and
computes:

  1. Coverage rates: fraction of 200 runs where true value ∈ 90% HDI
     Target: 85–95% for each parameter
  2. Bias: mean(posterior_median - true_value) per parameter
     Target: < 5% of parameter range
  3. Decomposition weight recovery: MSE between recovered α_i(t)
     and analytically computed true α_i(t)
     Target: mean MSE < 0.05 per weight
  4. R_idx coverage: fraction where true R_idx(t) ∈ 90% posterior HDI
     Target: ≥ 90%
  5. Regime detection rate: fraction where Layer 1 detects k ≥ 2
     for datasets with a known regime change at generation 25
     Target: > 80% detection rate

Outputs:
  - results/calibration/coverage_table.csv
  - results/calibration/decomp_mse.csv
  - results/calibration/calibration_figure.png
  - results/calibration/summary.json

Runtime: ~2-4 hours on CPU for n=200.
         Use --n_sims 20 for a fast smoke test (~10 min).

Usage:
  python3 simulation_calibration.py --n_sims 200 --n_steps 10000
  python3 simulation_calibration.py --n_sims 20 --n_steps 5000  # fast test

Author: BASTION project
"""

import argparse
import json
import warnings
from pathlib import Path
import time

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec

import sys
sys.path.insert(0, str(Path(__file__).parent))

from simulation_wf import WFParams, simulate, sample_genotypes
from layer2_mcmc import run_mcmc, data_from_dict
from layer3_decomposition import decompose_from_mcmc


# ─────────────────────────────────────────────
# Parameter sampling
# ─────────────────────────────────────────────

PARAM_RANGES = {
    'p0':  (0.1,  0.9),
    'F0':  (0.0,  0.4),    # Stay away from boundary
    's':   (-0.2, 0.2),    # Include neutral and selected
    'h':   (0.0,  1.0),    # Standard dominance range
    'Ne':  (200,  5000),   # Realistic small-medium populations
    'T':   (20,   50),     # Generations
}


def sample_parameters(rng: np.random.Generator) -> dict:
    """
    Sample one set of ground-truth parameters.
    Returns a dict with p0, F0, s, h, Ne, T.
    """
    p0 = float(rng.uniform(*PARAM_RANGES['p0']))
    F0 = float(rng.uniform(*PARAM_RANGES['F0']))

    # Clamp F0 to admissible range for sampled p0
    q0 = 1.0 - p0
    lb = -min(p0, q0) / max(p0, q0)
    F0 = max(F0, lb + 0.01)
    F0 = min(F0, 0.95)

    s  = float(rng.uniform(*PARAM_RANGES['s']))
    h  = float(rng.uniform(*PARAM_RANGES['h']))
    Ne = int(rng.integers(*[int(x) for x in PARAM_RANGES['Ne']]))
    T  = int(rng.integers(*[int(x) for x in PARAM_RANGES['T']]))

    return {'p0': p0, 'F0': F0, 's': s, 'h': h, 'Ne': Ne, 'T': T}


# ─────────────────────────────────────────────
# Single simulation run
# ─────────────────────────────────────────────

def run_one_simulation(params: dict,
                        n_per_gen: int = 300,
                        n_steps: int = 10000,
                        n_warmup: int = 2000,
                        rng_seed: int = 0) -> dict:
    """
    Run one full BASTION calibration trial.

    Parameters
    ----------
    params : dict with p0, F0, s, h, Ne, T
    n_per_gen : genotype sample size per observed generation
    n_steps : MCMC steps
    n_warmup : MCMC warmup steps
    rng_seed : random seed for this trial

    Returns
    -------
    dict with:
        params, coverage (per param), bias (per param),
        decomp_mse (per weight), R_idx_coverage
    """
    rng = np.random.default_rng(rng_seed)

    # ── Simulate ground truth ─────────────────────────────────────────────────
    wf_params = WFParams(
        p0=params['p0'], F0=params['F0'],
        s=params['s'], h=params['h'],
        mu1=1e-5, mu2=1e-5,
        Ne=params['Ne'], T=params['T']
    )
    traj = simulate(wf_params)

    # Sample every 5th generation (sparse observations like real data)
    T = params['T']
    obs_gens = list(range(0, T+1, 5))
    data_dict = sample_genotypes(traj, n_per_gen=n_per_gen,
                                  timepoints=obs_gens, rng=rng)

    # ── Layer 2: MCMC ─────────────────────────────────────────────────────────
    mcmc_data = data_from_dict(data_dict, Ne=params['Ne'],
                                model='temporal',
                                mu1_fixed=1e-5, mu2_fixed=1e-5)

    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        mcmc_result = run_mcmc(
            mcmc_data,
            n_chains=2,          # 2 chains for speed in calibration study
            n_steps=n_steps,
            n_warmup=n_warmup,
            rng_seed=rng_seed,
            verbose=False,
        )

    summary = mcmc_result.summary

    # ── Coverage and bias ─────────────────────────────────────────────────────
    true_vals = {
        'p0': params['p0'],
        'F0': params['F0'],
        's':  params['s'],
        'h':  params['h'],
    }

    coverage = {}
    bias = {}
    for pname, true_val in true_vals.items():
        if pname not in summary:
            coverage[pname] = None
            bias[pname] = None
            continue
        hdi_lo = summary[pname]['hdi90'][0]
        hdi_hi = summary[pname]['hdi90'][1]
        post_med = summary[pname]['q50']
        coverage[pname] = int(hdi_lo <= true_val <= hdi_hi)
        bias[pname] = post_med - true_val

    # ── Layer 3: Force decomposition ─────────────────────────────────────────
    Ne_arr = np.full(T + 1, float(params['Ne']))
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        decomp = decompose_from_mcmc(
            mcmc_result, Ne_arr=Ne_arr, T=T,
            thin=10,
            mu1_fixed=1e-5, mu2_fixed=1e-5,
        )

    # Compare recovered weights to true analytic weights from simulation
    # True weights from traj (computed during simulation)
    true_aF  = traj.alpha_F[1:]    # skip t=0 (NaN)
    true_as  = traj.alpha_s[1:]
    true_amu = traj.alpha_mu[1:]

    # Posterior median weights (length T)
    pred_aF  = decomp.alpha_F_med[1:]
    pred_as  = decomp.alpha_s_med[1:]
    pred_amu = decomp.alpha_mu_med[1:]

    # Only compare at non-NaN timepoints
    valid = (np.isfinite(true_aF) & np.isfinite(pred_aF) &
             np.isfinite(true_as) & np.isfinite(pred_as))

    if valid.sum() > 0:
        mse_F   = float(np.mean((true_aF[valid]  - pred_aF[valid])**2))
        mse_s   = float(np.mean((true_as[valid]  - pred_as[valid])**2))
        mse_mu  = float(np.mean((true_amu[valid] - pred_amu[valid])**2))
    else:
        mse_F = mse_s = mse_mu = np.nan

    # R_idx coverage: fraction of true R_idx values in posterior HDI
    true_R = traj.R_idx
    R_lo = decomp.R_idx_lo
    R_hi = decomp.R_idx_hi
    valid_R = np.isfinite(R_lo) & np.isfinite(R_hi)
    if valid_R.sum() > 0:
        in_hdi_R = ((R_lo[valid_R] <= true_R[valid_R]) &
                    (true_R[valid_R] <= R_hi[valid_R]))
        R_idx_coverage = float(in_hdi_R.mean())
    else:
        R_idx_coverage = np.nan

    return {
        'params':         params,
        'coverage':       coverage,
        'bias':           bias,
        'decomp_mse':     {'F': mse_F, 's': mse_s, 'mu': mse_mu},
        'R_idx_coverage': R_idx_coverage,
        'converged':      mcmc_result.converged,
        'r_hat':          {k: float(mcmc_result.r_hat[i])
                           for i, k in enumerate(mcmc_result.param_names)},
    }


# ─────────────────────────────────────────────
# Regime detection validation
# ─────────────────────────────────────────────

def run_regime_detection_study(n_sims: int = 100,
                                rng_seed: int = 0) -> dict:
    """
    Test Layer 1 regime detection on synthetic two-regime datasets.

    Generates populations where selection changes at generation 25.
    Checks whether Layer 1 detects k=2 regimes.

    Returns: detection_rate, false_positive_rate, timing_errors
    """
    from layer1_clustering import detect_regimes

    rng = np.random.default_rng(rng_seed)
    detected = []
    timing_errors = []
    false_positives = []

    for i in range(n_sims):
        # Phase 1: neutral (gens 0-25)
        p0 = float(rng.uniform(0.2, 0.8))
        params1 = WFParams(p0=p0, F0=0.05, s=0.0, h=0.5,
                           mu1=1e-5, mu2=1e-5, Ne=2000, T=25)
        traj1 = simulate(params1)

        # Phase 2: selection kicks in (gens 25-50)
        s2 = float(rng.choice([-1, 1]) * rng.uniform(0.05, 0.20))
        params2 = WFParams(p0=traj1.p[-1], F0=traj1.F[-1],
                           s=s2, h=0.5,
                           mu1=1e-5, mu2=1e-5, Ne=2000, T=25)
        traj2 = simulate(params2)

        # Sample both phases
        all_gens, NAA, NAa, Naa = [], [], [], []
        for t in range(0, 51, 2):
            if t <= 25:
                probs = [traj1.f_AA[t], traj1.f_Aa[t], traj1.f_aa[t]]
            else:
                probs = [traj2.f_AA[t-25], traj2.f_Aa[t-25], traj2.f_aa[t-25]]
            probs = np.clip(probs, 0, 1)
            probs /= probs.sum()
            counts = rng.multinomial(300, probs)
            all_gens.append(t)
            NAA.append(counts[0])
            NAa.append(counts[1])
            Naa.append(counts[2])

        result = detect_regimes(
            generations=np.array(all_gens),
            N_AA=np.array(NAA),
            N_Aa=np.array(NAa),
            N_aa=np.array(Naa),
        )

        detected.append(result.k >= 2)
        if result.transition_times:
            timing_errors.append(
                abs(result.transition_times[0] - 25)
            )

        # Also test false positive rate: uniform neutral data
        params_null = WFParams(p0=p0, F0=0.05, s=0.0, h=0.5,
                               mu1=1e-5, mu2=1e-5, Ne=2000, T=50)
        traj_null = simulate(params_null)
        gens_n, NAA_n, NAa_n, Naa_n = [], [], [], []
        for t in range(0, 51, 2):
            probs = np.clip(
                [traj_null.f_AA[t], traj_null.f_Aa[t], traj_null.f_aa[t]],
                0, 1)
            probs /= probs.sum()
            counts = rng.multinomial(300, probs)
            gens_n.append(t); NAA_n.append(counts[0])
            NAa_n.append(counts[1]); Naa_n.append(counts[2])

        null_result = detect_regimes(
            np.array(gens_n), np.array(NAA_n),
            np.array(NAa_n), np.array(Naa_n)
        )
        false_positives.append(null_result.k >= 2)

    return {
        'detection_rate':    float(np.mean(detected)),
        'false_positive_rate': float(np.mean(false_positives)),
        'median_timing_error': float(np.median(timing_errors))
                               if timing_errors else np.nan,
        'n_sims':            n_sims,
    }


# ─────────────────────────────────────────────
# Aggregate results
# ─────────────────────────────────────────────

def aggregate_results(results: list[dict]) -> dict:
    """Aggregate coverage rates, bias, MSE across all simulation runs."""
    param_names = ['p0', 'F0', 's', 'h']
    coverage_rates = {p: [] for p in param_names}
    biases         = {p: [] for p in param_names}
    mse_F, mse_s, mse_mu = [], [], []
    R_idx_coverages = []
    converged_count = 0

    for r in results:
        for p in param_names:
            c = r['coverage'].get(p)
            b = r['bias'].get(p)
            if c is not None:
                coverage_rates[p].append(c)
            if b is not None:
                biases[p].append(b)

        dm = r['decomp_mse']
        if not np.isnan(dm['F']):
            mse_F.append(dm['F'])
        if not np.isnan(dm['s']):
            mse_s.append(dm['s'])
        if not np.isnan(dm['mu']):
            mse_mu.append(dm['mu'])

        if not np.isnan(r['R_idx_coverage']):
            R_idx_coverages.append(r['R_idx_coverage'])

        if r['converged']:
            converged_count += 1

    n = len(results)
    summary = {
        'n_sims': n,
        'convergence_rate': converged_count / n,
        'coverage': {
            p: {
                'rate': float(np.mean(coverage_rates[p])),
                'n':    len(coverage_rates[p]),
                'pass': 0.85 <= np.mean(coverage_rates[p]) <= 0.95,
            }
            for p in param_names if coverage_rates[p]
        },
        'bias': {
            p: {
                'mean': float(np.mean(biases[p])),
                'sd':   float(np.std(biases[p])),
            }
            for p in param_names if biases[p]
        },
        'decomp_mse': {
            'alpha_F':  float(np.mean(mse_F))  if mse_F  else np.nan,
            'alpha_s':  float(np.mean(mse_s))  if mse_s  else np.nan,
            'alpha_mu': float(np.mean(mse_mu)) if mse_mu else np.nan,
            'pass':     (np.mean(mse_F) < 0.05 and
                         np.mean(mse_s) < 0.05) if mse_F else False,
        },
        'R_idx_coverage': {
            'mean': float(np.mean(R_idx_coverages)) if R_idx_coverages else np.nan,
            'pass': np.mean(R_idx_coverages) >= 0.90 if R_idx_coverages else False,
        },
    }
    return summary


# ─────────────────────────────────────────────
# Figure
# ─────────────────────────────────────────────

def plot_calibration(results: list[dict],
                     summary: dict,
                     regime_summary: dict,
                     save_path: Path):
    """Generate the Section 4 calibration figure."""
    fig = plt.figure(figsize=(16, 12))
    gs = gridspec.GridSpec(2, 3, figure=fig, hspace=0.4, wspace=0.35)

    param_names = ['p0', 'F0', 's', 'h']
    param_labels = ['p₀', 'F₀', 's', 'h']
    colors = ['#2166ac', '#d6604d', '#4dac26', '#8073ac']

    # ── Panel 1: Coverage rates bar chart ─────────────────────────────────────
    ax = fig.add_subplot(gs[0, 0])
    cov_rates = [summary['coverage'].get(p, {}).get('rate', np.nan)
                 for p in param_names]
    bars = ax.bar(param_labels, cov_rates, color=colors, alpha=0.85)
    ax.axhline(0.90, color='black', lw=1.5, linestyle='--', label='Target 90%')
    ax.axhline(0.85, color='gray',  lw=1,   linestyle=':',  alpha=0.6)
    ax.axhline(0.95, color='gray',  lw=1,   linestyle=':',  alpha=0.6)
    ax.fill_between([-0.5, 3.5], 0.85, 0.95, alpha=0.08, color='green',
                    label='85–95% target band')
    for bar, rate in zip(bars, cov_rates):
        if not np.isnan(rate):
            ax.text(bar.get_x() + bar.get_width()/2, rate + 0.01,
                    f'{rate:.2f}', ha='center', va='bottom', fontsize=9)
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("90% HDI Coverage Rate")
    ax.set_title("Parameter Coverage\n(n=" + str(summary['n_sims']) + " simulations)")
    ax.legend(fontsize=8)

    # ── Panel 2: Bias distributions ───────────────────────────────────────────
    ax = fig.add_subplot(gs[0, 1])
    biases_all = [[r['bias'].get(p) for r in results
                   if r['bias'].get(p) is not None]
                  for p in param_names]
    bp = ax.boxplot(biases_all, tick_labels=param_labels, patch_artist=True,
                    medianprops={'color': 'black', 'lw': 2})
    for patch, color in zip(bp['boxes'], colors):
        patch.set_facecolor(color)
        patch.set_alpha(0.7)
    ax.axhline(0, color='black', lw=1, linestyle='--')
    ax.set_ylabel("Posterior median − True value")
    ax.set_title("Parameter Bias")

    # ── Panel 3: Decomposition MSE ────────────────────────────────────────────
    ax = fig.add_subplot(gs[0, 2])
    mse_vals = [
        summary['decomp_mse'].get('alpha_F',  np.nan),
        summary['decomp_mse'].get('alpha_s',  np.nan),
        summary['decomp_mse'].get('alpha_mu', np.nan),
    ]
    mse_labels = ['α_F', 'α_s', 'α_μ']
    mse_colors = ['#2166ac', '#d6604d', '#4dac26']
    bars2 = ax.bar(mse_labels, mse_vals, color=mse_colors, alpha=0.85)
    ax.axhline(0.05, color='red', lw=1.5, linestyle='--',
               label='Target MSE < 0.05')
    for bar, val in zip(bars2, mse_vals):
        if not np.isnan(val):
            ax.text(bar.get_x() + bar.get_width()/2, val + 0.001,
                    f'{val:.4f}', ha='center', va='bottom', fontsize=9)
    ax.set_ylabel("Mean Squared Error")
    ax.set_title("Decomposition Weight Recovery\n(α_i posterior median vs true)")
    ax.legend(fontsize=8)

    # ── Panel 4: R_idx coverage across runs ───────────────────────────────────
    ax = fig.add_subplot(gs[1, 0])
    R_covs = [r['R_idx_coverage'] for r in results
               if not np.isnan(r['R_idx_coverage'])]
    ax.hist(R_covs, bins=20, color='steelblue', alpha=0.8, edgecolor='white')
    ax.axvline(0.90, color='red', lw=1.5, linestyle='--',
               label=f'Target ≥ 90%')
    mean_cov = np.mean(R_covs) if R_covs else 0
    ax.axvline(mean_cov, color='black', lw=1.5, linestyle='-',
               label=f'Mean = {mean_cov:.2f}')
    ax.set_xlabel("Fraction of true R_idx(t) within 90% HDI")
    ax.set_ylabel("Count")
    ax.set_title("R_idx Posterior Coverage")
    ax.legend(fontsize=8)

    # ── Panel 5: Regime detection ──────────────────────────────────────────────
    ax = fig.add_subplot(gs[1, 1])
    regime_bars = [
        regime_summary.get('detection_rate', 0),
        1 - regime_summary.get('false_positive_rate', 0),
    ]
    regime_labels = ['Detection Rate\n(true k=2)', 'Specificity\n(null k=1)']
    regime_colors = ['#4dac26', '#d6604d']
    b3 = ax.bar(regime_labels, regime_bars, color=regime_colors, alpha=0.85)
    ax.axhline(0.80, color='black', lw=1.5, linestyle='--',
               label='Target ≥ 80%')
    for bar, val in zip(b3, regime_bars):
        ax.text(bar.get_x() + bar.get_width()/2, val + 0.01,
                f'{val:.2f}', ha='center', va='bottom', fontsize=10)
    ax.set_ylim(0, 1.15)
    ax.set_ylabel("Rate")
    ax.set_title(f"Regime Detection\n(n={regime_summary.get('n_sims',0)} simulations)")
    ax.legend(fontsize=8)
    timing = regime_summary.get('median_timing_error', np.nan)
    if not np.isnan(timing):
        ax.text(0.5, 0.05, f"Median timing error: {timing:.1f} gen",
                ha='center', transform=ax.transAxes, fontsize=8, color='gray')

    # ── Panel 6: Summary table ────────────────────────────────────────────────
    ax = fig.add_subplot(gs[1, 2])
    ax.axis('off')
    table_data = []
    for p, pl in zip(param_names, param_labels):
        cov = summary['coverage'].get(p, {})
        bias = summary['bias'].get(p, {})
        row = [
            pl,
            f"{cov.get('rate', np.nan):.2f}",
            '✓' if cov.get('pass', False) else '✗',
            f"{bias.get('mean', np.nan):+.4f}",
        ]
        table_data.append(row)

    # Add decomp MSE rows
    table_data.append(['α_F MSE',
                        f"{summary['decomp_mse'].get('alpha_F', np.nan):.4f}",
                        '✓' if summary['decomp_mse'].get('alpha_F', 1) < 0.05 else '✗',
                        '—'])
    table_data.append(['α_s MSE',
                        f"{summary['decomp_mse'].get('alpha_s', np.nan):.4f}",
                        '✓' if summary['decomp_mse'].get('alpha_s', 1) < 0.05 else '✗',
                        '—'])
    table_data.append(['R_idx cov',
                        f"{summary['R_idx_coverage'].get('mean', np.nan):.2f}",
                        '✓' if summary['R_idx_coverage'].get('pass', False) else '✗',
                        '—'])
    table_data.append(['Regime det',
                        f"{regime_summary.get('detection_rate', np.nan):.2f}",
                        '✓' if regime_summary.get('detection_rate', 0) >= 0.80 else '✗',
                        '—'])

    col_labels = ['Metric', 'Value', 'Pass', 'Bias']
    table = ax.table(cellText=table_data, colLabels=col_labels,
                     loc='center', cellLoc='center')
    table.auto_set_font_size(False)
    table.set_fontsize(9)
    table.scale(1, 1.5)

    # Colour pass/fail cells
    for (row, col), cell in table.get_celld().items():
        if col == 2 and row > 0:
            text = cell.get_text().get_text()
            cell.set_facecolor('#d4edda' if text == '✓' else '#f8d7da')

    ax.set_title("Summary", fontsize=11, fontweight='bold')

    fig.suptitle("BASTION — Simulation-Based Calibration Study\n"
                 f"n={summary['n_sims']} populations, "
                 f"T=20–50 generations, "
                 f"Ne=200–5000",
                 fontsize=12, fontweight='bold')

    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"Figure saved: {save_path}")


# ─────────────────────────────────────────────
# Module-level worker (must be at module level for multiprocessing pickling)
# ─────────────────────────────────────────────

def _calibration_worker(args_tuple):
    """Single calibration trial — module-level so multiprocessing can pickle it."""
    i, params, seed, n_per_gen, n_steps, n_warmup = args_tuple
    try:
        result = run_one_simulation(
            params, n_per_gen=n_per_gen,
            n_steps=n_steps, n_warmup=n_warmup,
            rng_seed=seed,
        )
        return i, result, None
    except Exception as e:
        return i, None, str(e)


# ─────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        description='BASTION simulation-based calibration study'
    )
    parser.add_argument('--n_sims',    type=int, default=200,
                        help='Number of synthetic populations (default 200)')
    parser.add_argument('--n_regime',  type=int, default=100,
                        help='Number of regime detection trials (default 100)')
    parser.add_argument('--n_steps',   type=int, default=10000,
                        help='MCMC steps per simulation (default 10000)')
    parser.add_argument('--n_warmup',  type=int, default=2000,
                        help='MCMC warmup steps (default 2000)')
    parser.add_argument('--n_per_gen', type=int, default=300,
                        help='Genotype sample size per generation (default 300)')
    parser.add_argument('--save_dir',  default='results/calibration')
    parser.add_argument('--seed',      type=int, default=42)
    parser.add_argument('--n_workers', type=int, default=None,
                        help='Parallel workers (default: all CPU cores)')
    args = parser.parse_args()

    save_path = Path(args.save_dir)
    save_path.mkdir(parents=True, exist_ok=True)

    import os
    n_workers = args.n_workers or os.cpu_count()

    t_total = time.time()

    print("=" * 60)
    print("BASTION — Simulation-Based Calibration Study")
    print("=" * 60)
    print(f"  n_sims:    {args.n_sims}")
    print(f"  n_regime:  {args.n_regime}")
    print(f"  n_steps:   {args.n_steps}")
    print(f"  n_per_gen: {args.n_per_gen}")
    print(f"  n_workers: {n_workers}")
    print(f"  seed:      {args.seed}")

    rng = np.random.default_rng(args.seed)

    # ── Part 1: Coverage study ────────────────────────────────────────────────
    print(f"\n{'─'*40}")
    print("Part 1: Coverage and Bias Study")
    print(f"{'─'*40}")

    param_list = [sample_parameters(rng) for _ in range(args.n_sims)]
    seeds = [int(rng.integers(0, 1_000_000)) for _ in range(args.n_sims)]

    worker_args = [
        (i, param_list[i], seeds[i], args.n_per_gen, args.n_steps, args.n_warmup)
        for i in range(args.n_sims)
    ]

    results = [None] * args.n_sims

    if n_workers == 1:
        # Sequential fallback
        for i, wa in enumerate(worker_args):
            idx, result, err = _calibration_worker(wa)
            if err:
                print(f"  [{i+1:3d}/{args.n_sims}] FAILED: {err}")
            else:
                results[idx] = result
                cov_s = result['coverage'].get('s', '?')
                cov_p = result['coverage'].get('p0', '?')
                print(f"  [{i+1:3d}/{args.n_sims}] "
                      f"p0={param_list[i]['p0']:.2f} s={param_list[i]['s']:+.2f} "
                      f"Ne={param_list[i]['Ne']:4d} | "
                      f"cov(p0)={cov_p} cov(s)={cov_s} | "
                      f"R_cov={result['R_idx_coverage']:.2f}")
    else:
        from multiprocessing import Pool
        print(f"  Running {args.n_sims} simulations across {n_workers} workers...")
        completed = 0
        with Pool(processes=n_workers) as pool:
            for idx, result, err in pool.imap_unordered(_calibration_worker, worker_args):
                completed += 1
                if err:
                    print(f"  [{completed:3d}/{args.n_sims}] sim {idx} FAILED: {err}")
                else:
                    results[idx] = result
                    cov_s = result['coverage'].get('s', '?')
                    cov_p = result['coverage'].get('p0', '?')
                    print(f"  [{completed:3d}/{args.n_sims}] sim {idx} done | "
                          f"cov(p0)={cov_p} cov(s)={cov_s} | "
                          f"R_cov={result['R_idx_coverage']:.2f}")

    results = [r for r in results if r is not None]

    results = [r for r in results if r is not None]

    # ── Part 2: Regime detection study ───────────────────────────────────────
    print(f"\n{'─'*40}")
    print("Part 2: Regime Detection Study")
    print(f"{'─'*40}")
    print(f"  Running {args.n_regime} trials...")

    regime_summary = run_regime_detection_study(
        n_sims=args.n_regime,
        rng_seed=args.seed + 999,
    )

    print(f"  Detection rate:     {regime_summary['detection_rate']:.2f} "
          f"({'✓' if regime_summary['detection_rate'] >= 0.80 else '✗'} target ≥ 0.80)")
    print(f"  False positive:     {regime_summary['false_positive_rate']:.2f}")
    print(f"  Median timing err:  {regime_summary['median_timing_error']:.1f} gen")

    # ── Aggregate ─────────────────────────────────────────────────────────────
    print(f"\n{'─'*40}")
    print("Aggregating results")
    print(f"{'─'*40}")

    summary = aggregate_results(results)

    print(f"\n  Convergence rate: {summary['convergence_rate']:.2f}")
    print(f"\n  Coverage rates (target 85–95%):")
    for p, pl in zip(['p0', 'F0', 's', 'h'], ['p₀', 'F₀', 's', 'h']):
        cov = summary['coverage'].get(p, {})
        rate = cov.get('rate', np.nan)
        passed = '✓' if cov.get('pass', False) else '✗'
        print(f"    {pl}: {rate:.2f} {passed}")

    print(f"\n  Decomposition MSE (target < 0.05):")
    dm = summary['decomp_mse']
    print(f"    α_F: {dm.get('alpha_F', np.nan):.4f} "
          f"{'✓' if dm.get('alpha_F', 1) < 0.05 else '✗'}")
    print(f"    α_s: {dm.get('alpha_s', np.nan):.4f} "
          f"{'✓' if dm.get('alpha_s', 1) < 0.05 else '✗'}")
    print(f"    α_μ: {dm.get('alpha_mu', np.nan):.4f} "
          f"{'✓' if dm.get('alpha_mu', 1) < 0.05 else '✗'}")

    print(f"\n  R_idx coverage: {summary['R_idx_coverage']['mean']:.2f} "
          f"{'✓' if summary['R_idx_coverage']['pass'] else '✗'} (target ≥ 0.90)")

    # ── Save outputs ──────────────────────────────────────────────────────────
    # Coverage table CSV
    cov_rows = []
    for p, pl in zip(['p0', 'F0', 's', 'h'], ['p0', 'F0', 's', 'h']):
        cov = summary['coverage'].get(p, {})
        bias = summary['bias'].get(p, {})
        cov_rows.append({
            'parameter': pl,
            'coverage_rate': cov.get('rate', np.nan),
            'passes_target': cov.get('pass', False),
            'bias_mean': bias.get('mean', np.nan),
            'bias_sd': bias.get('sd', np.nan),
        })
    pd.DataFrame(cov_rows).to_csv(
        save_path / 'coverage_table.csv', index=False)

    # Decomp MSE CSV
    pd.DataFrame([{
        'weight': 'alpha_F',
        'mse': dm.get('alpha_F', np.nan),
        'passes': dm.get('alpha_F', 1) < 0.05,
    }, {
        'weight': 'alpha_s',
        'mse': dm.get('alpha_s', np.nan),
        'passes': dm.get('alpha_s', 1) < 0.05,
    }, {
        'weight': 'alpha_mu',
        'mse': dm.get('alpha_mu', np.nan),
        'passes': dm.get('alpha_mu', 1) < 0.05,
    }]).to_csv(save_path / 'decomp_mse.csv', index=False)

    # Full summary JSON
    full_summary = {
        'calibration': summary,
        'regime_detection': regime_summary,
    }
    with open(save_path / 'summary.json', 'w') as f:
        json.dump(full_summary, f, indent=2, default=str)

    # Figure
    plot_calibration(results, summary, regime_summary,
                     save_path / 'calibration_figure.png')

    elapsed_total = time.time() - t_total
    print(f"\n{'='*60}")
    print(f"CALIBRATION COMPLETE ({elapsed_total/60:.1f} min)")
    print(f"Results saved to: {save_path}/")
    print(f"{'='*60}")


if __name__ == '__main__':
    main()
