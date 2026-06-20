"""
arabidopsis_preprocess.py
=========================
Extract per-locus biallelic genotype counts from the 1001 Genomes
imputed SNP matrix (imputed_snps_binary.hdf5) for BASTION Layer 2.

The HDF5 file uses BINARY haplotype encoding:
  0 = homozygous reference (AA)
  1 = homozygous alt (aa)
No heterozygote state exists because A. thaliana accessions are
fully inbred lines (~99% selfing rate). F_IS = 1.0 at every locus.

Usage:
    python3 arabidopsis_preprocess.py \
        --hdf5 ~/Downloads/1001_SNP_MATRIX/imputed_snps_binary.hdf5 \
        --out data/arabidopsis.csv \
        --n_loci 500 \
        --maf_min 0.05

Author: BASTION project
"""

import argparse
import numpy as np
import pandas as pd
import h5py
from pathlib import Path

MU_OSSOWSKI = 7e-9   # Ossowski et al. 2010, Science 327:92


def inspect_hdf5(path):
    print(f"Inspecting: {path}")
    with h5py.File(path, 'r') as f:
        def _print(name, obj):
            shape = obj.shape if hasattr(obj, 'shape') else ''
            dtype = obj.dtype if hasattr(obj, 'dtype') else ''
            print(f"  {name}: {shape} {dtype}")
        f.visititems(_print)


def extract_genotype_counts(hdf5_path, n_loci=500, maf_min=0.05,
                             maf_max=0.45, seed=42, chunk_size=10000):
    rng = np.random.default_rng(seed)

    print(f"\nReading HDF5: {hdf5_path}")
    with h5py.File(hdf5_path, 'r') as f:
        snp_matrix = f['snps']
        n_snps, n_acc = snp_matrix.shape
        print(f"  Matrix shape: {n_snps} SNPs x {n_acc} accessions")
        print(f"  Binary encoding: 0=AA, 1=aa (no heterozygotes)")
        print(f"  Sampling {n_loci} loci with MAF in [{maf_min}, {maf_max}]...")

        # Pass 1: scan to find candidate loci by MAF
        scan_limit = min(n_snps, 2_000_000)
        candidates = []

        for start in range(0, scan_limit, chunk_size):
            end = min(start + chunk_size, scan_limit)
            chunk = snp_matrix[start:end, :].astype(np.float32)

            # Binary encoding: mean = alt allele frequency directly
            alt_freq = chunk.mean(axis=1)
            maf = np.minimum(alt_freq, 1.0 - alt_freq)

            ok = (maf >= maf_min) & (maf <= maf_max)
            ok_idx = np.where(ok)[0] + start
            candidates.extend(ok_idx.tolist())

            if len(candidates) >= n_loci * 10:
                break

            if (start // chunk_size) % 10 == 0:
                print(f"  Scanned {end:,}/{scan_limit:,} SNPs, "
                      f"{len(candidates)} candidates...", end='\r')

        print(f"\n  Found {len(candidates)} candidate loci in MAF range")

        if len(candidates) < n_loci:
            print(f"  WARNING: only {len(candidates)} candidates, using all")
            selected_idx = sorted(candidates)
        else:
            selected_idx = sorted(
                rng.choice(candidates, size=n_loci, replace=False).tolist()
            )

        # Pass 2: extract selected loci
        print(f"  Loading {len(selected_idx)} selected loci...")
        records = []
        for i, locus_idx in enumerate(selected_idx):
            geno = snp_matrix[locus_idx, :].astype(np.int8)

            # Binary haplotype encoding:
            #   0 -> homozygous reference (AA)
            #   1 -> homozygous alt (aa)
            # No heterozygote state in fully inbred Arabidopsis accessions.
            N_AA = int((geno == 0).sum())
            N_Aa = 0
            N_aa = int((geno == 1).sum())
            n_total = N_AA + N_aa

            if n_total == 0:
                continue

            p = N_AA / n_total          # frequency of ref allele
            q = 1.0 - p                 # frequency of alt allele
            H_obs = 0.0                 # no heterozygotes
            H_exp = 2.0 * p * q
            F_IS = 1.0                  # fully inbred: F_IS = 1 - 0/H_exp

            records.append({
                'locus_id': int(locus_idx),
                'N_AA': N_AA,
                'N_Aa': N_Aa,
                'N_aa': N_aa,
                'p': round(p, 6),
                'F_IS': F_IS,
                'n_total': n_total,
            })

            if (i + 1) % 100 == 0:
                print(f"  Processed {i+1}/{len(selected_idx)}...", end='\r')

        print(f"\n  Done. {len(records)} loci extracted.")

    return pd.DataFrame(records)


def compute_summary_stats(df):
    print(f"\nExtracted loci summary:")
    print(f"  n_loci:          {len(df)}")
    print(f"  n_accessions:    {df.n_total.iloc[0]}")
    print(f"  p range:         [{df.p.min():.4f}, {df.p.max():.4f}]")
    print(f"  F_IS:            {df.F_IS.iloc[0]:.4f} (all loci, fully inbred)")
    print(f"  N_Aa (any locus):{df.N_Aa.sum()} <- should be 0")
    print(f"  Expected F_IS:   1.0000 (binary = fully inbred homozygotes)")
    print(f"  Biology:         A. thaliana ~99% selfing -> F_IS -> 1")


def build_bastion_csv(df, out_path):
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    # Per-locus CSV
    perlocus_path = out_path.parent / f"{out_path.stem}_per_locus.csv"
    df_out = df[['locus_id', 'N_AA', 'N_Aa', 'N_aa']].copy()
    df_out.insert(0, 'generation', 0)
    df_out['Ne'] = 250000
    df_out['dataset'] = 'arabidopsis'
    df_out.to_csv(perlocus_path, index=False)
    print(f"\nPer-locus CSV saved: {perlocus_path}")

    # Aggregate CSV (pooled across loci)
    N_AA_total = int(df.N_AA.sum())
    N_Aa_total = int(df.N_Aa.sum())   # 0
    N_aa_total = int(df.N_aa.sum())
    n_total = N_AA_total + N_Aa_total + N_aa_total
    p_agg = N_AA_total / n_total
    F_IS_agg = 1.0

    print(f"\nAggregate counts (pooled across {len(df)} loci):")
    print(f"  N_AA={N_AA_total}, N_Aa={N_Aa_total}, N_aa={N_aa_total}")
    print(f"  p={p_agg:.4f}, F_IS={F_IS_agg:.4f}")
    print(f"  mu fixed = {MU_OSSOWSKI:.2e} (Ossowski et al. 2010)")

    agg_df = pd.DataFrame([{
        'generation': 0,
        'N_AA': N_AA_total,
        'N_Aa': N_Aa_total,
        'N_aa': N_aa_total,
        'Ne': 250000,
        'dataset': 'arabidopsis',
        'notes': (f'1001Genomes_GMI-MPI_v3.1_binary_haplotype_'
                  f'{len(df)}_loci_MAF>0.05_'
                  f'N_Aa=0_fully_inbred_F_IS=1.0_'
                  f'mu_fixed_Ossowski2010_{MU_OSSOWSKI:.0e}'),
    }])
    agg_df.to_csv(out_path, index=False)
    print(f"Aggregate CSV saved: {out_path}")
    print(f"\nTo run BASTION:")
    print(f"  python3 pipeline.py --dataset arabidopsis "
          f"--csv {out_path} --model crosssectional")


def main():
    parser = argparse.ArgumentParser(
        description='Preprocess 1001 Genomes binary HDF5 for BASTION'
    )
    parser.add_argument('--hdf5', required=True)
    parser.add_argument('--out', default='data/arabidopsis.csv')
    parser.add_argument('--n_loci', type=int, default=500)
    parser.add_argument('--maf_min', type=float, default=0.05)
    parser.add_argument('--maf_max', type=float, default=0.45)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--inspect', action='store_true')
    args = parser.parse_args()

    if args.inspect:
        inspect_hdf5(args.hdf5)
        return

    df = extract_genotype_counts(
        args.hdf5,
        n_loci=args.n_loci,
        maf_min=args.maf_min,
        maf_max=args.maf_max,
        seed=args.seed,
    )

    compute_summary_stats(df)
    build_bastion_csv(df, args.out)


if __name__ == '__main__':
    main()
