"""
Train the Siamese projection head on FaceNet embeddings and tune the stranger threshold.

    python -m src.train_faceid [--trials 50]

Runs an Optuna search (macro-F1 on validation IDs + strangers, with a false-accept rate <= 5% constraint),
refits the best configuration, saves models/faceid/{siamese_model.pt, prototypes.csv}, and reports
validation/test metrics plus ROC curves in results/faceid/.
Requires data/emb_csv/ from `python -m src.prepare_faces`.
"""

import argparse
import shutil

import matplotlib
matplotlib.use("Agg")  # scripts save figures instead of opening windows
import matplotlib.pyplot as plt
import numpy as np
import optuna
import pandas as pd
from sklearn.metrics import f1_score, accuracy_score, roc_curve, auc

from src import config
from src.faceid.contrastive_siamese import Cfg, Siamese

TRAIN = config.EMB_DIR / "train_embeddings.csv"
VAL = config.EMB_DIR / "val_embeddings.csv"
TEST = config.EMB_DIR / "test_embeddings.csv"
STR = config.EMB_DIR / "strangers_embeddings.csv"

VAL_STR = config.EMB_DIR / "val_strangers_embeddings.csv"
TEST_STR = config.EMB_DIR / "test_strangers_embeddings.csv"

OUT_RESULTS = config.RESULTS_DIR / "faceid"
FAR_MAX = 0.05  # 5%


# --- evaluate open-set macro-F1 (known IDs + Stranger) ---
def open_set_macro_f1(model: Siamese, known_csv, str_csv, sim_th: float) -> float:
    k = model.predict_csv(known_csv)
    u = model.predict_csv(str_csv)

    k_pred = np.where(k["similarity_percent"].to_numpy() < sim_th, "Stranger",
                      k["pred_folder_name"].astype(str).to_numpy())
    u_pred = np.where(u["similarity_percent"].to_numpy() < sim_th, "Stranger",
                      u["pred_folder_name"].astype(str).to_numpy())

    y_true = np.concatenate([k["folder_name"].astype(str).to_numpy(),
                             np.array(["Stranger"] * len(u))])
    y_pred = np.concatenate([k_pred, u_pred])

    return float(f1_score(y_true, y_pred, average="macro"))


# --- binary known-vs-unknown metrics at threshold ---
def known_unknown_metrics(model: Siamese, known_csv, str_csv, sim_th: float):
    model.cfg.sim_threshold = float(sim_th)
    k = model.predict_csv(known_csv)
    u = model.predict_csv(str_csv)

    ks = k["similarity_percent"].to_numpy()
    us = u["similarity_percent"].to_numpy()

    y_true = np.concatenate([np.ones(len(ks)), np.zeros(len(us))]).astype(int)  # 1=Known
    y_pred = np.concatenate([(ks >= sim_th).astype(int),
                             (us >= sim_th).astype(int)])

    return {
        "acc": float(accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro")),
        "known_scores": ks,
        "str_scores": us,
    }


def plot_roc(known_scores, str_scores, title, out_path):
    y_true = np.concatenate([np.ones(len(known_scores)), np.zeros(len(str_scores))]).astype(int)
    scores = np.concatenate([known_scores, str_scores])
    fpr, tpr, _ = roc_curve(y_true, scores)
    roc_auc = auc(fpr, tpr)

    plt.figure()
    plt.plot(fpr, tpr, label=f"AUC={roc_auc:.3f}")
    plt.plot([0, 1], [0, 1], "--")
    plt.xlabel("FPR (stranger accepted as known)")
    plt.ylabel("TPR (known accepted)")
    plt.title(title)
    plt.legend()
    plt.savefig(out_path, dpi=150)
    plt.close()


def far_on_strangers(model: Siamese, str_csv, sim_th: float) -> float:
    out = model.predict_csv(str_csv)
    return float((out["similarity_percent"].to_numpy() >= sim_th).mean())  # accepted-as-known rate


def tpr_at_far(known_scores, str_scores, far_max=0.05):
    # accept known if sim >= th
    # FAR(th) = fraction of strangers accepted as known
    ths = np.linspace(0, 100, 1001)
    best = {"tpr": -1, "th": None, "far": None}
    for th in ths:
        far = float((str_scores >= th).mean())
        if far <= far_max:
            tpr = float((known_scores >= th).mean())
            if tpr > best["tpr"]:
                best = {"tpr": tpr, "th": float(th), "far": far}
    return best


def full_openset_accuracy(model, known_csv, str_csv, th):
    k = model.predict_csv(known_csv)
    u = model.predict_csv(str_csv)

    # apply thresholded "Stranger" gating ourselves
    k_pred = np.where(k["similarity_percent"].to_numpy() < th, "Stranger",
                      k["pred_folder_name"].astype(str).to_numpy())
    u_pred = np.where(u["similarity_percent"].to_numpy() < th, "Stranger",
                      u["pred_folder_name"].astype(str).to_numpy())

    y_true = np.concatenate([k["folder_name"].astype(str).to_numpy(),
                             np.array(["Stranger"] * len(u))])
    y_pred = np.concatenate([k_pred, u_pred])
    return float(accuracy_score(y_true, y_pred))


def make_stranger_splits(seed: int):
    """Fixed 50/50 val/test split of the strangers (only created once)."""
    if (not VAL_STR.exists()) or (not TEST_STR.exists()):
        df = pd.read_csv(STR).sample(frac=1, random_state=seed).reset_index(drop=True)
        mid = len(df) // 2
        df.iloc[:mid].to_csv(VAL_STR, index=False)
        df.iloc[mid:].to_csv(TEST_STR, index=False)
        print("Created:", VAL_STR, TEST_STR)


def make_objective(seed: int):
    def objective(trial: optuna.Trial) -> float:
        hidden = 256  # trial.suggest_categorical("hidden", [256, 512])
        outdim = 128  # trial.suggest_categorical("outdim", [64, 128])

        hp = dict(
            sizes=(512, hidden, outdim),
            dropout=trial.suggest_float("dropout", 0.0, 0.3),
            margin=trial.suggest_float("margin", 0.5, 1.6),
            lr=trial.suggest_float("lr", 1e-4, 3e-3, log=True),
            weight_decay=trial.suggest_float("weight_decay", 1e-6, 1e-3, log=True),
            epochs=trial.suggest_categorical("epochs", [10, 15, 20]),
            batch_size=trial.suggest_categorical("batch_size", [128, 256]),
            num_pairs_per_epoch=trial.suggest_categorical("num_pairs_per_epoch", [15000, 30000]),
            pos_fraction=1/3,
            prefix="e", folder_col="folder_name", file_col="file_name",
            seed=seed,
            sim_threshold=trial.suggest_float("sim_threshold", 80.0, 99.0),
        )

        tmp = OUT_RESULTS / "optuna_tmp"
        shutil.rmtree(tmp, ignore_errors=True)

        m = Siamese(Cfg(**hp), device=config.DEVICE)
        m.fit(TRAIN, val_csv=VAL, out_dir=tmp)
        m.load_prototypes(tmp / "prototypes.csv")

        # --- constraint: FAR <= 5% on val strangers ---
        far = far_on_strangers(m, VAL_STR, hp["sim_threshold"])
        raw_f1 = open_set_macro_f1(m, VAL, VAL_STR, sim_th=hp["sim_threshold"])
        print(f"FAR on Strangers: {far*100}%")

        trial.set_user_attr("FAR", float(far))
        trial.set_user_attr("raw_open_f1", float(raw_f1))

        # penalty if FAR constraint is violated
        violation = max(0.0, far - FAR_MAX)
        penalty = 5.0
        trial.set_user_attr("violation", float(violation))

        plt.close("all")
        return raw_f1 - penalty * violation

    return objective


def report(m: Siamese, name: str, known_csv, str_csv):
    open_f1 = open_set_macro_f1(m, known_csv, str_csv, m.cfg.sim_threshold)
    binm = known_unknown_metrics(m, known_csv, str_csv, m.cfg.sim_threshold)
    full_acc = full_openset_accuracy(m, known_csv, str_csv, m.cfg.sim_threshold)
    opt = tpr_at_far(binm["known_scores"], binm["str_scores"], far_max=FAR_MAX)

    print(f"\n{name} (at tuned threshold)")
    print("  open-set macro_f1 (IDs+Stranger):", open_f1)
    print("  known-vs-unknown acc:", binm["acc"])
    print("  known-vs-unknown macro_f1:", binm["macro_f1"])
    print("  full open-set accuracy (IDs+Stranger):", full_acc)

    print(f"\n{name} (best TPR subject to FAR<=5%)")
    print("  th:", opt["th"], " FAR:", opt["far"], " TPR_known:", opt["tpr"])

    plot_roc(binm["known_scores"], binm["str_scores"], f"{name} ROC (known vs unknown)",
             OUT_RESULTS / f"roc_{name.lower()}.png")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--trials", type=int, default=50, help="number of Optuna trials")
    parser.add_argument("--seed", type=int, default=config.SEED)
    args = parser.parse_args()

    for p in (TRAIN, VAL, TEST, STR):
        if not p.exists():
            parser.error(f"missing {p} - run `python -m src.prepare_faces` first")

    OUT_RESULTS.mkdir(parents=True, exist_ok=True)
    make_stranger_splits(args.seed)

    # --- hyperparameter search ---
    study = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=args.seed))
    study.optimize(make_objective(args.seed), n_trials=args.trials)
    shutil.rmtree(OUT_RESULTS / "optuna_tmp", ignore_errors=True)

    df = study.trials_dataframe(attrs=("number", "value", "params", "user_attrs", "state"))
    df.to_csv(OUT_RESULTS / "optuna_results.csv", index=False)
    print("Saved optuna_results.csv with", len(df), "trials")

    print("Best score:", study.best_value)
    print("Best params:", study.best_params)
    print("Best trial FAR:", study.best_trial.user_attrs.get("FAR"))

    # --- refit best configuration ---
    best = study.best_params
    HP = dict(
        dropout=best["dropout"],
        margin=best["margin"],
        lr=best["lr"],
        weight_decay=best["weight_decay"],
        epochs=best["epochs"],
        batch_size=best["batch_size"],
        num_pairs_per_epoch=best["num_pairs_per_epoch"],
        pos_fraction=1/3,
        prefix="e", folder_col="folder_name", file_col="file_name",
        seed=args.seed,
        sim_threshold=best["sim_threshold"],
    )

    cfg = Cfg(**HP)
    m = Siamese(cfg, device=config.DEVICE)
    m.fit(TRAIN, val_csv=VAL, out_dir=config.FACEID_DIR)
    m.load_prototypes(config.FACEID_PROTOTYPES)

    print("Best sim_threshold:", m.cfg.sim_threshold)

    report(m, "VAL", VAL, VAL_STR)
    report(m, "TEST", TEST, TEST_STR)


if __name__ == "__main__":
    main()
