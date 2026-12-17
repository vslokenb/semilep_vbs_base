#!/usr/bin/env python3
"""
Learning-curve diagnostic for the WW_EWK-vs-WZ_EWK BDT (bdt_kfold_WWvsWZ.py).

Trains on increasing fractions of the available WW_EWK/WZ_EWK statistics,
always evaluating against the SAME held-out test set, to check whether test
AUC is still climbing with more events (stats-limited) or has plateaued
(feature/physics-limited, e.g. capped by the intrinsic W/Z mistag rate of
the ParticleNet WvsZ tagger).
"""
import argparse
import os
import numpy as np
import pandas as pd
import xgboost as xgb
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.metrics import roc_auc_score
import mplhep as hep

import bdt_kfold_WWvsWZ as wwvswz

hep.style.use("CMS")


def load_signal_pool(args):
    df_list = []
    norm = {}
    factor_absweight_to_weight = {}
    for category in args.category:
        for process in wwvswz.processes_parquet:
            df, norm_dict, table_absweight_to_weight = wwvswz.load_process_category_from_parquet(
                    args.parquet_dir, args.parquet_table_dir, category, process, args.year)
            df_list.append(df)
            tag = f"{process}_{args.year}_{category}"
            norm[tag] = norm_dict[tag]
            factor_absweight_to_weight[tag] = table_absweight_to_weight[tag]

    df = pd.concat(df_list, ignore_index=True)
    print(f"Combined DataFrame shape: {df.shape}")

    if any(c in ("boosted_mu", "boosted_e") for c in args.category):
        mask = (df["candidate_boost1_tau21"] < 0.45)
        print(f"Applying tau21 < 0.45 cut: {mask.sum()} / {len(df)} events pass")
        df = df[mask].reset_index(drop=True)

    df, wvsz_cols = wwvswz.add_particlenet_wvsz_tagger(df)
    print(f"Constructed ParticleNet WvsZ tagger column(s): {wvsz_cols}")

    _, _, idx_train, idx_test, df_sig, feature_cols, _ = wwvswz.setup_dmatrix(
            df, norm, factor_absweight_to_weight, test_size=args.test_size, random_state=43)

    df_trainval_full = df_sig.loc[idx_train]
    df_test = df_sig.loc[idx_test]
    return df_trainval_full, df_test, feature_cols


def train_and_eval(df_trainval_sub, df_test, feature_cols, num_round, seed, val_frac=0.2):
    X = df_trainval_sub[feature_cols]
    y = df_trainval_sub["label"].to_numpy()
    w = df_trainval_sub["weight"].to_numpy()

    X_tr, X_val, y_tr, y_val, w_tr, w_val = train_test_split(
            X, y, w, test_size=val_frac, random_state=seed, stratify=y)

    dtrain = xgb.DMatrix(X_tr, label=y_tr, weight=abs(w_tr))
    dtrain = wwvswz.balance_ww_wz_weights(dtrain)
    dval = xgb.DMatrix(X_val, label=y_val, weight=abs(w_val))
    dtest = xgb.DMatrix(df_test[feature_cols], label=df_test["label"].to_numpy(), weight=abs(df_test["weight"].to_numpy()))

    params = {
        "objective": "binary:logistic",
        "eval_metric": "logloss",
        "max_depth": 3,
        "eta": 0.1,
        "verbosity": 0,
        "seed": seed,
        # event weights are cross-section-normalized (tiny, e.g. sum ~O(1-10)
        # rather than ~O(n_events)); xgboost's default min_child_weight=1 is
        # measured in summed-Hessian units (~0.25*sum(weight) for logistic
        # loss), so with small samples the DEFAULT can block every split and
        # silently produce a constant (AUC=0.5) tree. Disable that guard.
        "min_child_weight": 0,
    }
    bdt = xgb.train(params, dtrain, num_boost_round=num_round,
                     evals=[(dtrain, "train"), (dval, "eval")],
                     early_stopping_rounds=5, verbose_eval=False)
    bdt_best = bdt[: bdt.best_iteration + 1]

    train_auc = roc_auc_score(y_tr, bdt_best.predict(dtrain))
    test_auc = roc_auc_score(df_test["label"].to_numpy(), bdt_best.predict(dtest))
    return train_auc, test_auc, bdt.best_iteration


def main():
    parser = argparse.ArgumentParser(description="Learning-curve diagnostic for the WW_EWK-vs-WZ_EWK BDT")
    parser.add_argument("--category", nargs="+", default=["resolved_mu"],
                         help="Event category key(s), same as bdt_kfold_WWvsWZ.py (e.g. "
                              "--category boosted_mu boosted_e to merge channels).")
    parser.add_argument("--year", default="2022_postEE")
    parser.add_argument("--parquet_dir", required=True)
    parser.add_argument("--parquet_table_dir", required=True)
    parser.add_argument("--outdir", default="bdt_wwvswz_learning_curve")
    parser.add_argument("--fractions", type=float, nargs="+", default=[0.1, 0.25, 0.5, 0.75, 1.0])
    parser.add_argument("--n_repeats", type=int, default=5)
    parser.add_argument("--test_size", type=float, default=0.2)
    parser.add_argument("--num_round", type=int, default=1000)
    args = parser.parse_args()
    os.makedirs(args.outdir, exist_ok=True)
    channel_tag = "_".join(args.category)

    df_trainval_full, df_test, feature_cols = load_signal_pool(args)
    print(f"Trainval pool: {len(df_trainval_full)} events, held-out test set: {len(df_test)} events (fixed across all fractions)")

    rows = []
    for frac in args.fractions:
        train_aucs, test_aucs, best_iters = [], [], []
        for rep in range(args.n_repeats):
            if frac >= 1.0:
                df_sub = df_trainval_full
            else:
                df_sub, _ = train_test_split(
                        df_trainval_full, train_size=frac, random_state=rep, stratify=df_trainval_full["label"])
            train_auc, test_auc, best_iter = train_and_eval(df_sub, df_test, feature_cols, args.num_round, rep)
            train_aucs.append(train_auc)
            test_aucs.append(test_auc)
            best_iters.append(best_iter)
            print(f"  fraction={frac:.2f} rep={rep} n={len(df_sub)} train_auc={train_auc:.4f} test_auc={test_auc:.4f} best_iter={best_iter}")

        n_events = int(round(frac * len(df_trainval_full)))
        rows.append({
            "fraction": frac,
            "n_events": n_events,
            "train_auc_mean": np.mean(train_aucs),
            "train_auc_std": np.std(train_aucs),
            "test_auc_mean": np.mean(test_aucs),
            "test_auc_std": np.std(test_aucs),
            "best_iter_mean": np.mean(best_iters),
        })
        print(f"fraction={frac:.2f} n_events~{n_events}: "
              f"train AUC = {np.mean(train_aucs):.4f} +/- {np.std(train_aucs):.4f}, "
              f"test AUC = {np.mean(test_aucs):.4f} +/- {np.std(test_aucs):.4f}")

    results_df = pd.DataFrame(rows)
    csv_path = f"{args.outdir}/learning_curve_{channel_tag}.csv"
    results_df.to_csv(csv_path, index=False)
    print(f"Saved learning-curve results to {csv_path}")

    plt.figure(figsize=(8, 6))
    plt.errorbar(results_df["n_events"], results_df["train_auc_mean"], yerr=results_df["train_auc_std"],
                 marker="o", linestyle="--", label="Train AUC", color="orange")
    plt.errorbar(results_df["n_events"], results_df["test_auc_mean"], yerr=results_df["test_auc_std"],
                 marker="o", linestyle="-", label="Test AUC", color="royalblue")
    plt.xlabel("Number of training events (WW_EWK+WZ_EWK)", fontsize=14)
    plt.ylabel("AUC", fontsize=14)
    plt.title(f"WW_EWK-vs-WZ_EWK learning curve ({channel_tag})", fontsize=14)
    plt.legend(fontsize=10)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    outpath = f"{args.outdir}/learning_curve_{channel_tag}.png"
    plt.savefig(outpath, dpi=300)
    plt.close()
    print(f"Saved learning-curve plot: {outpath}")


if __name__ == "__main__":
    main()
