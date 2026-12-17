#!/usr/bin/env python3
"""
Train a WW_EWK-vs-WZ_EWK BDT (trained on signal MC only) and apply it to every
process, so its score can be used as the 2nd dimension next to the existing
signal-vs-background BDT (bdt_kfold_WW.py / bdt_kfold_WZ.py) for a 2D template.
"""
import xgboost as xgb
import pandas as pd
import coffea.util
import awkward as ak
import argparse
import numpy as np
import matplotlib
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split, StratifiedKFold
from sklearn.metrics import roc_auc_score, accuracy_score, roc_curve
import mplhep as hep
import os
print(xgb.__version__)
hep.style.use("CMS")
scale_run3 = False
if scale_run3:
    scale_lumi = 196.4/26.337
    lumi = 196.4
else:
    scale_lumi = 1
    lumi = 26.337


colors = {
    "WW_EWK": "#bd1f01",
    "WZ_EWK": "#DF6859",
    "TT": "#832db6",
    "SingleTop": "#F38AA5",
    "W+0J": "#3f90da",
    "W+1J": "#92dadd",
    "W+2J": "#94a4a2",
    "DY": "#ffa90e",
    "QCD-VV": "#b9ac70",
    "VGamma-VBF": "#e76300",
    "Other": "#a96b59"
}

process_groups = {
    "WW_EWK": [
        "osWWunpolarized_Wptojj_Wmtolv_TuneCP5_13p6TeV_amcatnloFXFX-pythia8",
        "osWWunpolarized_Wptolv_Wmtojj_TuneCP5_13p6TeV_amcatnloFXFX-pythia8",
        "ssWWunpolarized_TuneCP5_13p6TeV_amcatnloFXFX-pythia8"
        ],
    "WZ_EWK": [
        "WZunpolarized_Wmtolv_Ztojj_TuneCP5_13p6TeV_amcatnloFXFX-pythia8",
        "WZunpolarized_Wptolv_Ztojj_TuneCP5_13p6TeV_amcatnloFXFX-pythia8"
        ],
    "TT": [
        "TTtoLNu2Q_TuneCP5_13p6TeV_powheg-pythia8",
        "TTto2L2Nu_TuneCP5_13p6TeV_powheg-pythia8"
        ],
    "SingleTop": [
        "TbarBQ_t-channel_4FS_TuneCP5_13p6TeV_powheg-madspin-pythia8",
        "TBbarQ_t-channel_4FS_TuneCP5_13p6TeV_powheg-madspin-pythia8",
        "TBbartoLplusNuBbar-s-channel-4FS_TuneCP5_13p6TeV_amcatnlo-pythia8",
        "TbarBtoLminusNuB-s-channel-4FS_TuneCP5_13p6TeV_amcatnlo-pythia8",
        "TbarWplus_DR_AtLeastOneLepton_TuneCP5_13p6TeV_powheg-pythia8",
        "TWminus_DR_AtLeastOneLepton_TuneCP5_13p6TeV_powheg-pythia8"
        ],
    "W+0J":[
        "WtoLNu-2Jets_0J_TuneCP5_13p6TeV_amcatnloFXFX-pythia8"
        ],
    "W+1J":[
        "WtoLNu-2Jets_1J_TuneCP5_13p6TeV_amcatnloFXFX-pythia8",
        "WtoLNu-2Jets_PTLNu-40to100_1J_TuneCP5_13p6TeV_amcatnloFXFX-pythia8",
        "WtoLNu-2Jets_PTLNu-100to200_1J_TuneCP5_13p6TeV_amcatnloFXFX-pythia8",
        "WtoLNu-2Jets_PTLNu-200to400_1J_TuneCP5_13p6TeV_amcatnloFXFX-pythia8",
        "WtoLNu-2Jets_PTLNu-400to600_1J_TuneCP5_13p6TeV_amcatnloFXFX-pythia8",
        "WtoLNu-2Jets_PTLNu-600_1J_TuneCP5_13p6TeV_amcatnloFXFX-pythia8"
    ],
    "W+2J":[
        "WtoLNu-2Jets_2J_TuneCP5_13p6TeV_amcatnloFXFX-pythia8",
        "WtoLNu-2Jets_PTLNu-40to100_2J_TuneCP5_13p6TeV_amcatnloFXFX-pythia8",
        "WtoLNu-2Jets_PTLNu-100to200_2J_TuneCP5_13p6TeV_amcatnloFXFX-pythia8",
        "WtoLNu-2Jets_PTLNu-200to400_2J_TuneCP5_13p6TeV_amcatnloFXFX-pythia8",
        "WtoLNu-2Jets_PTLNu-400to600_2J_TuneCP5_13p6TeV_amcatnloFXFX-pythia8",
        "WtoLNu-2Jets_PTLNu-600_2J_TuneCP5_13p6TeV_amcatnloFXFX-pythia8"
    ],
    "DY": [
        "DYto2L-2Jets_MLL-10to50_TuneCP5_13p6TeV_amcatnloFXFX-pythia8",
        "DYto2L-2Jets_MLL-50_0J_TuneCP5_13p6TeV_amcatnloFXFX-pythia8",
        "DYto2L-2Jets_MLL-50_1J_TuneCP5_13p6TeV_amcatnloFXFX-pythia8",
        "DYto2L-2Jets_MLL-50_2J_TuneCP5_13p6TeV_amcatnloFXFX-pythia8",
        "DYto2L-2Jets_MLL-50_PTLL-40to100_1J_TuneCP5_13p6TeV_amcatnloFXFX-pythia8",
        "DYto2L-2Jets_MLL-50_PTLL-600_1J_TuneCP5_13p6TeV_amcatnloFXFX-pythia8",
        "DYto2L-2Jets_MLL-50_PTLL-200to400_2J_TuneCP5_13p6TeV_amcatnloFXFX-pythia8",
        "DYto2L-2Jets_MLL-50_PTLL-100to200_1J_TuneCP5_13p6TeV_amcatnloFXFX-pythia8",
        "DYto2L-2Jets_MLL-50_PTLL-200to400_1J_TuneCP5_13p6TeV_amcatnloFXFX-pythia8",
        "DYto2L-2Jets_MLL-50_PTLL-400to600_1J_TuneCP5_13p6TeV_amcatnloFXFX-pythia8",
        "DYto2L-2Jets_MLL-50_PTLL-40to100_2J_TuneCP5_13p6TeV_amcatnloFXFX-pythia8",
        "DYto2L-2Jets_MLL-50_PTLL-100to200_2J_TuneCP5_13p6TeV_amcatnloFXFX-pythia8",
        "DYto2L-2Jets_MLL-50_PTLL-400to600_2J_TuneCP5_13p6TeV_amcatnloFXFX-pythia8",
        "DYto2L-2Jets_MLL-50_PTLL-600_2J_TuneCP5_13p6TeV_amcatnloFXFX-pythia8"
        ],
    "QCD-VV": [
        "WW_TuneCP5_13p6TeV_pythia8",
        "WZ_TuneCP5_13p6TeV_pythia8",
        "ZZ_TuneCP5_13p6TeV_pythia8",
        "ZZZ_TuneCP5_13p6TeV_amcatnlo-pythia8"
        ],
    "VGamma-VBF":[
        "WGtoLNuG-1Jets_TuneCP5_13p6TeV_amcatnloFXFX-pythia8",
        "ZGto2LG-1Jets_ntgc_5f_TuneCP5_13p6TeV_madgraphMLM-pythia8",
        "VBFtoLNu_TuneCP5_13p6TeV_madgraph-pythia8"
        ]
}
processes_parquet = [
        "TTto2L2Nu_TuneCP5_13p6TeV_powheg-pythia8",
        "TTtoLNu2Q_TuneCP5_13p6TeV_powheg-pythia8",
        "WtoLNu-2Jets_PTLNu-200to400_2J_TuneCP5_13p6TeV_amcatnloFXFX-pythia8",
        "WtoLNu-2Jets_PTLNu-400to600_2J_TuneCP5_13p6TeV_amcatnloFXFX-pythia8",
        "WtoLNu-2Jets_PTLNu-40to100_2J_TuneCP5_13p6TeV_amcatnloFXFX-pythia8",
        "WtoLNu-2Jets_PTLNu-100to200_2J_TuneCP5_13p6TeV_amcatnloFXFX-pythia8",
        "WtoLNu-2Jets_PTLNu-600_2J_TuneCP5_13p6TeV_amcatnloFXFX-pythia8",
        "WtoLNu-2Jets_1J_TuneCP5_13p6TeV_amcatnloFXFX-pythia8",
        "WtoLNu-2Jets_2J_TuneCP5_13p6TeV_amcatnloFXFX-pythia8",
        "DYto2L-2Jets_MLL-50_0J_TuneCP5_13p6TeV_amcatnloFXFX-pythia8",
        "DYto2L-2Jets_MLL-50_1J_TuneCP5_13p6TeV_amcatnloFXFX-pythia8",
        "DYto2L-2Jets_MLL-50_2J_TuneCP5_13p6TeV_amcatnloFXFX-pythia8",
        "DYto2L-2Jets_MLL-50_PTLL-100to200_1J_TuneCP5_13p6TeV_amcatnloFXFX-pythia8",
        "DYto2L-2Jets_MLL-50_PTLL-100to200_2J_TuneCP5_13p6TeV_amcatnloFXFX-pythia8",
        "DYto2L-2Jets_MLL-50_PTLL-200to400_1J_TuneCP5_13p6TeV_amcatnloFXFX-pythia8",
        "DYto2L-2Jets_MLL-50_PTLL-200to400_2J_TuneCP5_13p6TeV_amcatnloFXFX-pythia8",
        "DYto2L-2Jets_MLL-50_PTLL-400to600_1J_TuneCP5_13p6TeV_amcatnloFXFX-pythia8",
        "DYto2L-2Jets_MLL-50_PTLL-400to600_2J_TuneCP5_13p6TeV_amcatnloFXFX-pythia8",
        "DYto2L-2Jets_MLL-50_PTLL-40to100_1J_TuneCP5_13p6TeV_amcatnloFXFX-pythia8",
        "DYto2L-2Jets_MLL-50_PTLL-40to100_2J_TuneCP5_13p6TeV_amcatnloFXFX-pythia8",
        "DYto2L-2Jets_MLL-50_PTLL-600_1J_TuneCP5_13p6TeV_amcatnloFXFX-pythia8",
        "DYto2L-2Jets_MLL-50_PTLL-600_2J_TuneCP5_13p6TeV_amcatnloFXFX-pythia8",
        "WtoLNu-2Jets_0J_TuneCP5_13p6TeV_amcatnloFXFX-pythia8",
        "WtoLNu-2Jets_PTLNu-40to100_1J_TuneCP5_13p6TeV_amcatnloFXFX-pythia8",
        "WtoLNu-2Jets_PTLNu-100to200_1J_TuneCP5_13p6TeV_amcatnloFXFX-pythia8",
        "WtoLNu-2Jets_PTLNu-200to400_1J_TuneCP5_13p6TeV_amcatnloFXFX-pythia8",
        "WtoLNu-2Jets_PTLNu-400to600_1J_TuneCP5_13p6TeV_amcatnloFXFX-pythia8",
        "WtoLNu-2Jets_PTLNu-600_1J_TuneCP5_13p6TeV_amcatnloFXFX-pythia8",
        "WW_TuneCP5_13p6TeV_pythia8",
        "WZ_TuneCP5_13p6TeV_pythia8",
        "ZZ_TuneCP5_13p6TeV_pythia8",
        "ZZZ_TuneCP5_13p6TeV_amcatnlo-pythia8",
        "TbarBQ_t-channel_4FS_TuneCP5_13p6TeV_powheg-madspin-pythia8",
        "TbarWplus_DR_AtLeastOneLepton_TuneCP5_13p6TeV_powheg-pythia8",
        "TBbarQ_t-channel_4FS_TuneCP5_13p6TeV_powheg-madspin-pythia8",
        "TWminus_DR_AtLeastOneLepton_TuneCP5_13p6TeV_powheg-pythia8",
        "TBbartoLplusNuBbar-s-channel-4FS_TuneCP5_13p6TeV_amcatnlo-pythia8",
        "TbarBtoLminusNuB-s-channel-4FS_TuneCP5_13p6TeV_amcatnlo-pythia8",
        "WGtoLNuG-1Jets_TuneCP5_13p6TeV_amcatnloFXFX-pythia8",
        "ZGto2LG-1Jets_ntgc_5f_TuneCP5_13p6TeV_madgraphMLM-pythia8",
        "VBFtoLNu_TuneCP5_13p6TeV_madgraph-pythia8",
        "osWWunpolarized_Wptojj_Wmtolv_TuneCP5_13p6TeV_amcatnloFXFX-pythia8",
        "osWWunpolarized_Wptolv_Wmtojj_TuneCP5_13p6TeV_amcatnloFXFX-pythia8",
        "ssWWunpolarized_TuneCP5_13p6TeV_amcatnloFXFX-pythia8",
        "WZunpolarized_Wmtolv_Ztojj_TuneCP5_13p6TeV_amcatnloFXFX-pythia8",
        "WZunpolarized_Wptolv_Ztojj_TuneCP5_13p6TeV_amcatnloFXFX-pythia8"
        ]


def map_to_group(proc):
    for group_name, members in process_groups.items():
        if proc in members:
            return group_name
    return "Other"


def average_predict(models, dmatrix):
    preds = np.zeros(dmatrix.num_row())
    for m in models:
        preds += m.predict(dmatrix)
    return preds / len(models)


def load_process_category_from_parquet(parquet_dir, parquet_table_dir, category_name, process, year):
    # NOTE: tag is keyed by (process, year, category) -- not just (process,
    # year) -- because table_absweight_to_weight is computed from THIS
    # category's own selected events and can differ across categories (e.g.
    # boosted_mu vs boosted_e). Keying by process_year alone would let one
    # category's normalization silently overwrite another's when merging
    # multiple categories in the same training (see main()).
    tag = f"{process}_{year}_{category_name}"
    df = pd.read_parquet(f"{parquet_dir}/{category_name}/{process}_{year}.parquet")
    df["process"] = process
    df["year_tag"] = tag
    df["category"] = category_name
    file_table = coffea.util.load(f"{parquet_table_dir}/output_{process}_{year}.coffea")
    table_weight = {tag: file_table['sum_genweights'][f"{process}_{year}"]}
    table_absweight_to_weight = {tag: sum(df['weight'])/sum(abs(df['weight'])) if len(df['weight'])>0 else 0}
    print(f"Processing {process} ({tag}) from {parquet_dir}/{category_name}/{process}_{year}.parquet")
    print("events",len(df['weight']), ", sum_genweights",table_weight[tag], ", absweight_to_weight",table_absweight_to_weight[tag])
    return df,table_weight,table_absweight_to_weight


def add_particlenet_wvsz_tagger(df, eps=1e-6):
    """
    Replace each pair of ParticleNet "...WvsQCD"/"...ZvsQCD" columns (e.g.
    candidate_boost1_particleNetWithMass_WvsQCD/ZvsQCD) with a single combined
    "...WvsZ" column, instead of feeding both vsQCD scores into the training.

    Both vsQCD scores share the same QCD reference class, i.e.
    a = WvsQCD = P(W)/(P(W)+P(QCD)), b = ZvsQCD = P(Z)/(P(Z)+P(QCD)), so the
    odds P(W)/P(QCD) = a/(1-a) and P(Z)/P(QCD) = b/(1-b) can be combined into
    a genuine W-vs-Z score: WvsZ = P(W)/(P(W)+P(Z)) = a(1-b) / (a(1-b)+b(1-a)).
    """
    w_cols = [c for c in df.columns if c.endswith("particleNetWithMass_WvsQCD")]
    added = []
    for w_col in w_cols:
        prefix = w_col[: -len("WvsQCD")]
        z_col = prefix + "ZvsQCD"
        if z_col not in df.columns:
            continue
        a = df[w_col].clip(0, 1 - eps)
        b = df[z_col].clip(0, 1 - eps)
        num = a * (1 - b)
        den = num + b * (1 - a)
        wvsz_col = prefix + "WvsZ"
        df[wvsz_col] = np.where(den > eps, num / den, 0.5)
        df.drop(columns=[w_col, z_col], inplace=True)
        added.append(wvsz_col)
    return df, added


# Base exclusions shared with bdt_kfold_WW.py / bdt_kfold_WZ.py.
# Unlike those two scripts, we deliberately KEEP XqqVsQCD, tau21, and the
# derived WvsZ tagger (see add_particlenet_wvsz_tagger) as features here:
# those are exactly what should separate a hadronic-W jet (WW_EWK) from a
# hadronic-Z jet (WZ_EWK).
BASE_EXCLUDE_PATTERNS = ["weight_variation", "vbsjets", "dphi", "DeepFlavQG", "XbbVsQCD", "XccVsQCD"]
BASE_EXCLUDE_COLS = ["label", "group", "year_tag", "category", "weight", "events_genWeight", "process",
                      "events_nJetGood", "events_nCentralJetsGood", "events_nFatJetGood"]


def get_feature_cols(df):
    exclude_cols = set(BASE_EXCLUDE_COLS)
    for pattern in BASE_EXCLUDE_PATTERNS:
        exclude_cols.update(c for c in df.columns if c.startswith(pattern) or pattern in c)
    exclude_cols.update(c for c in df.columns if c.startswith("deta") and "MET" in c)
    return [c for c in df.columns if c not in exclude_cols]


def setup_dmatrix(input_df, norm_table, table_absweight_to_weight, label_column="process",
                   weight_column="weight", test_size=0.2, random_state=43):
    if isinstance(input_df, str):
        if input_df.endswith(".csv"):
            df = pd.read_csv(input_df)
        elif input_df.endswith(".parquet"):
            df = pd.read_parquet(input_df)
        else:
            raise ValueError("Input must be a CSV or Parquet file.")
    else:
        df = input_df.copy()

    df["group"] = df[label_column].apply(map_to_group)

    if weight_column in df.columns:
        print(df["year_tag"], " year and scaled correction ", norm_table)
        df[weight_column] = df.apply(lambda row: abs(row[weight_column]) * table_absweight_to_weight.get(row["year_tag"], 1.0) / norm_table.get(row["year_tag"], 1.0), axis=1)

    # label: 1 = WW_EWK, 0 = WZ_EWK; everything else is excluded from training
    df["label"] = df["group"].map({"WW_EWK": 1, "WZ_EWK": 0})

    feature_cols = get_feature_cols(df)

    # NOTE: index is intentionally NOT reset here, so idx_train/idx_test stay
    # valid row labels into the full (all-processes) `df` returned below --
    # needed to pick out the held-out signal test split for plotting.
    df_sig = df[df["label"].isin([0, 1])]
    features = df_sig[feature_cols]
    labels = df_sig["label"].to_numpy()
    weights = df_sig[weight_column].to_numpy()

    scale_to_full_run2 = 1/test_size * scale_lumi
    X_train, X_test, y_train, y_test, w_train, w_test, idx_train, idx_test = train_test_split(
            features, labels, weights, df_sig.index,
            test_size=test_size, random_state=random_state, stratify=labels
            )

    print("start loading training matrix")
    dtrain = xgb.DMatrix(X_train, label=y_train, weight=scale_to_full_run2*abs(w_train))
    dtest  = xgb.DMatrix(X_test,  label=y_test,  weight=scale_to_full_run2*abs(w_test))
    print(f"Train: {X_train.shape[0]} events, Test: {X_test.shape[0]} events")
    print(f"Number of features: {features.shape[1]}")

    sum_ww = df_sig.loc[df_sig["label"] == 1, weight_column].sum()
    sum_wz = df_sig.loc[df_sig["label"] == 0, weight_column].sum()
    print("sum_WW_EWK", sum_ww)
    print("sum_WZ_EWK", sum_wz)
    if sum_ww == 0 or sum_wz == 0:
        raise ValueError("Error: One of WW_EWK/WZ_EWK has zero total weight!")

    return dtrain, dtest, idx_train, idx_test, df_sig, feature_cols, df


def training_bdt(dtrain, dval, features, num_round=10, channel='whad_withbveto_mu', outdir='bdt', fold=0):
    params = {
        "objective": "binary:logistic",
        "eval_metric": "logloss",
        "max_depth": 3,
        "eta": 0.1,
        "verbosity": 1
    }
    evals_result = {}
    evallist = [(dtrain, 'train'), (dval, 'eval')]
    bdt = xgb.train(params, dtrain, num_boost_round=num_round, evals=evallist, evals_result=evals_result, maximize=False, early_stopping_rounds=5)
    bdt.feature_names = features
    bdt_best = bdt[: bdt.best_iteration + 1]

    model_path = f"{outdir}/bdt_wwvswz_{channel}_{fold}_iter_{bdt.best_iteration}.json"
    bdt_best.save_model(model_path)
    print(f"Saved best model to {model_path}")

    return bdt, evals_result


def plot_training_curves(evals_result, outpath="bdt/training_curves.png"):
    epochs = len(evals_result["train"]["logloss"])
    x_axis = range(0, epochs)

    plt.figure(figsize=(8, 6))
    plt.plot(x_axis, evals_result["train"]["logloss"], label="Train")
    plt.plot(x_axis, evals_result["eval"]["logloss"], label="Validation")
    plt.xlabel("iteration")
    plt.ylabel("Log Loss")
    plt.title("Training vs Validation Loss")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(outpath, dpi=300)
    plt.close()
    print(f"Saved training curve to {outpath}")


def plot_feature_importance(bdt_best, outpath="bdt/feature_importance.png"):
    ax = xgb.plot_importance(bdt_best, max_num_features=25, importance_type="gain", values_format='{v:.2f}')
    fig = ax.figure
    fig.tight_layout()
    fig.savefig(outpath, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved feature importance plot to {outpath}")


def print_wwwz_info(dmatrix, name="dataset"):
    y = dmatrix.get_label()
    w = dmatrix.get_weight()
    if w is None or len(w) == 0:
        w = [1.0] * len(y)

    n_ww = sum(w[i] for i, label in enumerate(y) if label == 1)
    n_wz = sum(w[i] for i, label in enumerate(y) if label == 0)

    print(f"{name}:")
    print(f"   Total events: {len(y)}")
    print(f"   Weighted WW_EWK events: {n_ww:.2f}")
    print(f"   Weighted WZ_EWK events: {n_wz:.2f}")
    print(f"   WW fraction: {n_ww / (n_ww + n_wz):.3f}")


def balance_ww_wz_weights(dmatrix, balance_to="WZ_EWK"):
    y = dmatrix.get_label()
    w = dmatrix.get_weight()
    if w is None or len(w) == 0:
        w = np.ones_like(y)

    ww_mask = y == 1
    wz_mask = y == 0

    sum_ww = np.sum(w[ww_mask])
    sum_wz = np.sum(w[wz_mask])

    if sum_ww == 0 or sum_wz == 0:
        raise ValueError("Error: One of WW_EWK/WZ_EWK has zero total weight!")

    if balance_to == "WZ_EWK":
        scale = sum_wz / sum_ww
        w[ww_mask] *= scale
        print(f"Scaled WW_EWK weights by {scale:.3f} to match WZ_EWK total.")
    elif balance_to == "WW_EWK":
        scale = sum_ww / sum_wz
        w[wz_mask] *= scale
        print(f"Scaled WZ_EWK weights by {scale:.3f} to match WW_EWK total.")
    else:
        raise ValueError("balance_to must be either 'WW_EWK' or 'WZ_EWK'.")

    dmatrix.set_weight(w)
    print(f"After reweighting: sum(WW_EWK)={np.sum(w[ww_mask]):.3f}, sum(WZ_EWK)={np.sum(w[wz_mask]):.3f}")
    return dmatrix


def test_bdt_wwvswz(models, dtest, dtrain, channel, df_test, df_train, tag="wwvswz", outdir="bdt"):
    ypred = average_predict(models, dtest)
    ytrue = dtest.get_label()
    auc = roc_auc_score(ytrue, ypred)
    acc = accuracy_score(ytrue, ypred > 0.5)
    fpr, tpr, _ = roc_curve(ytrue, ypred)

    ypred_training = average_predict(models, dtrain)
    ytrue_training = dtrain.get_label()
    auc_t = roc_auc_score(ytrue_training, ypred_training)
    acc_t = accuracy_score(ytrue_training, ypred_training > 0.5)
    fpr_t, tpr_t, _ = roc_curve(ytrue_training, ypred_training)

    print(f" WW_EWK-vs-WZ_EWK Test AUC: {auc:.4f}, Accuracy: {acc:.4f}")
    print(f" WW_EWK-vs-WZ_EWK Train AUC: {auc_t:.4f}, Accuracy: {acc_t:.4f}")

    plt.figure(figsize=(6, 6))
    plt.plot(fpr, tpr, label=f"Test AUC = {auc:.3f}")
    plt.plot(fpr_t, tpr_t, linestyle='--', label=f"Train AUC = {auc_t:.3f}")
    plt.plot([0, 1], [0, 1], "k--")
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title("BDT: WW_EWK vs WZ_EWK", fontsize=16)
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(f"{outdir}/roc_curve_{channel}_{tag}.png", dpi=300)
    plt.close()
    print("Saved ROC curve")

    df_plot = df_test.copy()
    df_plot["bdt_score"] = ypred
    df_plot_t = df_train.copy()
    df_plot_t["bdt_score"] = ypred_training

    bins = np.linspace(0, 1, 40)
    bin_centers = 0.5 * (bins[:-1] + bins[1:])
    plt.figure(figsize=(8, 6))
    for group in ["WZ_EWK", "WW_EWK"]:
        sub = df_plot[df_plot["group"] == group]
        if len(sub) and np.sum(sub["weight"]) > 0:
            scale = 1 / np.sum(sub["weight"])
            values, _ = np.histogram(sub["bdt_score"], bins=bins, weights=scale*sub["weight"])
            plt.step(bin_centers, values, where='mid', label=f"{group} (test)", color=colors[group], linewidth=1.8)

        sub_t = df_plot_t[df_plot_t["group"] == group]
        if len(sub_t) and np.sum(sub_t["weight"]) > 0:
            scale_t = 1 / np.sum(sub_t["weight"])
            values_t, _ = np.histogram(sub_t["bdt_score"], bins=bins, weights=scale_t*sub_t["weight"])
            plt.step(bin_centers, values_t, where='mid', label=f"{group} (train)", color=colors[group], linewidth=1.8, linestyle='--')

    hep.cms.label("Preliminary", data=False, loc=0, fontsize=16, lumi=lumi, com=13.6)
    plt.xlabel("WW_EWK-vs-WZ_EWK Discriminator Output", fontsize=14)
    plt.ylabel("Normalized Yields", fontsize=14)
    plt.legend(fontsize=8)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    outpath = f"{outdir}/bdt_discriminator_{channel}_{tag}.png"
    plt.savefig(outpath, dpi=300)
    plt.close()
    print(f"Saved discriminator plot: {outpath}")

    return auc, acc


def plot_background_stack_with_signals(df_bkg, df_sig, channel, outdir="bdt", tag="xsec",
                                        score_column="bdt_wwvswz_score",
                                        bkg_weight_scale=1.0, sig_weight_scale=1.0, sig_vis_scale=50):
    """
    Stack all backgrounds (cross-section-weighted yields) against the
    WW_EWK-vs-WZ_EWK BDT score, with WW_EWK and WZ_EWK overlaid as separate
    unfilled step histograms scaled by `sig_vis_scale` for visibility --
    mirrors bdt_discriminator_*_xsec.png from bdt_kfold_WW.py/bdt_kfold_WZ.py.
    """
    bins = np.linspace(0, 1, 40)
    bin_centers = 0.5 * (bins[:-1] + bins[1:])

    background_groups = sorted(g for g in df_bkg["group"].unique() if g not in ("WW_EWK", "WZ_EWK", "Other"))

    plt.figure(figsize=(8, 6))
    stack_values, stack_labels, stack_colors = [], [], []
    for group in background_groups:
        sub = df_bkg[df_bkg["group"] == group]
        values, _ = np.histogram(sub[score_column], bins=bins, weights=bkg_weight_scale*sub["weight"])
        stack_values.append(values)
        stack_labels.append(group)
        stack_colors.append(colors[group])

    if stack_values:
        plt.hist(
            [bin_centers] * len(stack_values),
            bins=bins,
            weights=stack_values,
            stacked=True,
            color=stack_colors,
            label=stack_labels,
            edgecolor="none",
        )

    for group in ["WW_EWK", "WZ_EWK"]:
        sub = df_sig[df_sig["group"] == group]
        if len(sub) == 0:
            continue
        values, _ = np.histogram(sub[score_column], bins=bins, weights=sig_weight_scale*sub["weight"])
        plt.hist(
            bin_centers,
            bins=bins,
            weights=values*sig_vis_scale,
            histtype="step",
            color=colors[group],
            linewidth=1.8,
            label=f"{group}*{sig_vis_scale}",
        )

    hep.cms.label("Preliminary", data=False, loc=0, fontsize=16, lumi=lumi, com=13.6)
    plt.xlabel("WW_EWK-vs-WZ_EWK BDT Discriminator Output", fontsize=14)
    plt.ylabel("Yields", fontsize=14)
    plt.legend(fontsize=8)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    outpath = f"{outdir}/bdt_discriminator_bkgstack_{channel}_{tag}.png"
    plt.savefig(outpath, dpi=300)
    plt.close()
    print(f"Saved background-stack + signal-overlay plot: {outpath}")
    return outpath


def score_full_dataset(models, df_full, feature_cols, score_column="bdt_wwvswz_score"):
    """Apply the trained WW_EWK-vs-WZ_EWK ensemble to every event (signal AND
    background), so every process gets a 2nd-dimension score alongside the
    signal-vs-background BDT score from bdt_kfold_WW.py/bdt_kfold_WZ.py."""
    dfull = xgb.DMatrix(df_full[feature_cols])
    score = average_predict(models, dfull)
    df_out = df_full.copy()
    df_out[score_column] = score
    return df_out


def main():
    parser = argparse.ArgumentParser(description="Train a WW_EWK-vs-WZ_EWK discriminant and score all processes")
    parser.add_argument("--category", nargs="+", default=["resolved_mu"],
                         help="Event category key(s) (e.g. resolved_mu). Pass more than one (e.g. "
                              "--category boosted_mu boosted_e) to merge their events into one "
                              "training sample; do not mix boosted_* with resolved_* categories.")
    parser.add_argument("--year", help="year", default="2022_postEE")
    parser.add_argument("--parquet_dir", help="Path to parquet files", default=None)
    parser.add_argument("--parquet_table_dir", help="Path to tables(sum of genweights) corresponding to the parquet files", default=None)
    parser.add_argument("--out", help="Optional output parquet/csv file with bdt_wwvswz_score for ALL processes", default=None)
    parser.add_argument("--outdir", help="output dir", default="bdt_wwvswz")
    parser.add_argument('--evaluate-only', action='store_true', help='Enable feature')
    parser.add_argument("--model", help="path of the json file for the model", default=None)
    parser.add_argument("--nfold", type=int, default=5)
    parser.add_argument("--testsize", type=float, default=0.1)
    args = parser.parse_args()
    os.makedirs(args.outdir, exist_ok=True)

    channel_tag = "_".join(args.category)

    df_list = []
    norm = {}
    factor_absweight_to_weight = {}
    for category in args.category:
        for process in processes_parquet:
            df, norm_dict, table_absweight_to_weight = load_process_category_from_parquet(args.parquet_dir, args.parquet_table_dir, category, process, args.year)
            df_list.append(df)
            tag = f"{process}_{args.year}_{category}"
            norm[tag] = norm_dict[tag]
            factor_absweight_to_weight[tag] = table_absweight_to_weight[tag]

    df = pd.concat(df_list, ignore_index=True)
    print(f"Combined DataFrame shape: {df.shape}")
    print(df.head())

    if any(c in ("boosted_mu", "boosted_e") for c in args.category):
        mask = (df["candidate_boost1_tau21"] < 0.45)
        print(f"Applying tau21 < 0.45 cut: {mask.sum()} / {len(df)} events pass")
        df = df[mask].reset_index(drop=True)

    df, wvsz_cols = add_particlenet_wvsz_tagger(df)
    print(f"Constructed ParticleNet WvsZ tagger column(s): {wvsz_cols}")

    if args.evaluate_only and args.model is not None:
        model = xgb.XGBClassifier()
        model.load_model(args.model)
        bdt = model.get_booster()
        models = [bdt]
        feature_cols = bdt.feature_names
        df["group"] = df["process"].apply(map_to_group)
        df_scored = score_full_dataset(models, df, feature_cols)

        # No train/test split exists in evaluate-only mode: every row is
        # already "held out" (the model was trained elsewhere), so use the
        # full stats for both backgrounds and signals.
        df_bkg_plot = df_scored[~df_scored["group"].isin(["WW_EWK", "WZ_EWK"])]
        df_sig_plot = df_scored[df_scored["group"].isin(["WW_EWK", "WZ_EWK"])]
        plot_background_stack_with_signals(
                df_bkg_plot, df_sig_plot, channel_tag, outdir=args.outdir,
                bkg_weight_scale=scale_lumi, sig_weight_scale=scale_lumi)
    else:
        dtrain, dtest, idx_train, idx_test, df_sig, feature_cols, df_full = setup_dmatrix(
                df, norm, factor_absweight_to_weight, test_size=args.testsize)
        df_train_sig = df_sig.loc[idx_train]
        df_test_sig = df_sig.loc[idx_test]

        print_wwwz_info(dtrain, "Training set")
        dtrain_pure = balance_ww_wz_weights(dtrain)
        X_trainval = dtrain_pure.get_data()
        y_trainval = dtrain_pure.get_label()
        w_trainval = dtrain_pure.get_weight()
        feature_names = dtrain_pure.feature_names

        kf = StratifiedKFold(n_splits=args.nfold, shuffle=True, random_state=43)
        models = []
        for fold, (train_idx, val_idx) in enumerate(kf.split(X_trainval, y_trainval)):
            print(f"\n===== Fold {fold} =====")
            dtrain_fold = xgb.DMatrix(X_trainval[train_idx], label=y_trainval[train_idx], weight=w_trainval[train_idx])
            dval_fold = xgb.DMatrix(X_trainval[val_idx], label=y_trainval[val_idx], weight=w_trainval[val_idx])
            bdt, evals_result = training_bdt(dtrain_fold, dval_fold, feature_names, num_round=1000, channel=channel_tag, outdir=args.outdir, fold=fold)
            models.append(bdt)
            plot_training_curves(evals_result, outpath=f"{args.outdir}/training_curves_{channel_tag}_fold{fold}.png")
            plot_feature_importance(bdt, outpath=f"{args.outdir}/feature_importance_{channel_tag}_fold{fold}.png")

        print_wwwz_info(dtest, "Test set")
        dtest_pure = balance_ww_wz_weights(dtest)
        test_bdt_wwvswz(models, dtest_pure, dtrain_pure, channel_tag, df_test_sig, df_train_sig, outdir=args.outdir)

        df_full["group"] = df_full["process"].apply(map_to_group)
        df_scored = score_full_dataset(models, df_full, feature_cols)

        # Backgrounds were never split (100% stats already, untouched by
        # WW_EWK/WZ_EWK training) -- only the signals need the held-out test
        # split, scaled back up by 1/testsize to represent full-lumi yields.
        df_bkg_plot = df_scored[~df_scored["group"].isin(["WW_EWK", "WZ_EWK"])]
        df_sig_plot = df_scored.loc[idx_test]
        plot_background_stack_with_signals(
                df_bkg_plot, df_sig_plot, channel_tag, outdir=args.outdir,
                bkg_weight_scale=scale_lumi, sig_weight_scale=(1/args.testsize)*scale_lumi)

    if args.out:
        if args.out.endswith(".parquet"):
            df_scored.to_parquet(args.out, index=False)
        elif args.out.endswith(".csv"):
            df_scored.to_csv(args.out, index=False)
        else:
            raise ValueError("Output file must end with .csv or .parquet")
        print(f"Saved scored DataFrame (bdt_wwvswz_score for ALL processes) to {args.out}")


if __name__ == "__main__":
    main()
