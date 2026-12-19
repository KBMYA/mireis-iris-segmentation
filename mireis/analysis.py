"""Combine the test results and analyse them at the participant level (no GPU needed)."""
import os
import glob
import warnings

import pandas as pd
from scipy import stats

from .data import balanced_groups

METRICS = {"miou": "mIoU", "dice": "Dice", "precision": "Precision", "recall": "Recall", "hd": "HD"}


def combine_results(cfg):
    """Join every results/per_image_<model>.csv into results/per_image_scores.csv and print a summary."""
    files = [p for p in sorted(glob.glob(os.path.join(cfg.results, "per_image_*.csv")))
             if not p.endswith("per_image_scores.csv")]
    if not files:
        raise SystemExit("No per-image results found: test at least one model first.")
    scores = pd.concat([pd.read_csv(p, dtype={"subject": str}) for p in files], ignore_index=True)
    scores.to_csv(os.path.join(cfg.results, "per_image_scores.csv"), index=False)
    print("Test-set performance, mean (SD):")
    print(scores.groupby("model")[list(METRICS)].agg(["mean", "std"]).round(2))
    eff = os.path.join(cfg.results, "efficiency.csv")
    if os.path.exists(eff):
        print("\nEfficiency:")
        print(pd.read_csv(eff).round(3).to_string(index=False))
    return scores


def training_lengths(cfg):
    """Epochs trained and best epoch of every model (from checkpoints/<model>/history.csv)."""
    rows = []
    for m in sorted(os.listdir(cfg.ckpt)):
        h = os.path.join(cfg.ckpt, m, "history.csv")
        if os.path.isfile(h):
            d = pd.read_csv(h)
            b = d.val_miou.idxmax()
            rows.append({"model": m, "epochs_trained": len(d), "best_epoch": int(d.epoch[b]),
                         "best_val_miou": round(float(d.val_miou[b]), 2),
                         "epochs_after_best": len(d) - int(d.epoch[b])})
    return pd.DataFrame(rows)


def plot_training_curves(cfg, models):
    """Training loss, validation loss and validation mIoU per epoch. models: {folder: label}."""
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.6))
    for key, label in models.items():
        path = os.path.join(cfg.ckpt, key, "history.csv")
        if not os.path.exists(path):
            print(f"{path} not found; {label} skipped")
            continue
        h = pd.read_csv(path)
        for ax, col in zip(axes, ["train_loss", "val_loss", "val_miou"]):
            ax.plot(h.epoch, h[col], lw=1.5, label=label)
    for ax, title in zip(axes, ["Training loss", "Validation loss", "Validation mIoU (%)"]):
        ax.set_title(title)
        ax.set_xlabel("Epoch")
        ax.grid(alpha=0.3)
    axes[0].legend(frameon=False)
    fig.tight_layout()
    os.makedirs(os.path.join(cfg.results, "figures"), exist_ok=True)
    fig.savefig(os.path.join(cfg.results, "figures", "training_curves.png"), dpi=200)
    return fig


def participant_groups(scores, n_groups=3, seed=42, reference_model=None):
    """Rebuild the groups of test participants (whole participants, near-equal numbers of images)."""
    ref = scores[scores.model == (reference_model or scores.model.iloc[0])]
    counts = ref.subject_key.value_counts().to_dict()
    return {f"S{k + 1}": g for k, g in enumerate(balanced_groups(counts, n_groups, seed=seed))}


def participant_level(cfg, models, expected_groups=None, n_groups=3):
    """Does test performance depend on which participants are tested?

    For each model and metric:
      - one-way ANOVA over the images of the participant groups, with eta^2 (image level);
      - one-way ANOVA on the participant means (each participant is one observation), with eta^2;
      - linear mixed model: score ~ group (fixed) + participant (random intercept); the group is tested
        with a likelihood-ratio test (both models fitted by maximum likelihood);
      - ICC: share of the variance that lies between participants (model without the group, REML),
        with the design effect 1 + (m - 1) x ICC and the effective number of images.

    models: {model name in the results: label}. expected_groups (optional): {"S1": ["005", ...], ...}
    to check that the groups are the same as in the paper. Writes results/participant_level.csv.
    """
    import statsmodels.formula.api as smf
    scores = pd.read_csv(os.path.join(cfg.results, "per_image_scores.csv"), dtype={"subject": str})
    scores["subject"] = scores["subject"].str.zfill(3)
    scores["subject_key"] = scores["image"].str.extract(r"^([A-Za-z0-9]+_\d{3})_")[0]
    first = next(iter(models))
    groups = participant_groups(scores, n_groups, cfg.seed, reference_model=first)
    for s, g in groups.items():
        ids = sorted(k.split("_")[1] for k in g)
        print(f"{s}: participants {', '.join(ids)}")
        if expected_groups and ids != sorted(expected_groups[s]):
            raise SystemExit(f"Group {s} is {ids}, not {sorted(expected_groups[s])}: check the test set.")
    group_of = {k: s for s, g in groups.items() for k in g}
    scores["group"] = scores.subject_key.map(group_of)
    m_bar = scores[scores.model == first].groupby("subject").size().mean()   # mean images per participant

    rows = []
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")                    # convergence notes of the mixed models
        for mk, mname in models.items():
            dm = scores[scores.model == mk]
            if dm.empty:
                print(f"No scores for '{mk}': skipped")
                continue
            for ck, cname in METRICS.items():
                y = dm[["subject", "group", ck]].rename(columns={ck: "y"}).dropna()
                if y.group.nunique() < 2:
                    print(f"{mname}, {cname}: fewer than two groups have scores; skipped")
                    continue
                gi = [y.y[y.group == s].values for s in groups]
                F_img, p_img = stats.f_oneway(*gi)
                eta_img = sum(len(v) * (v.mean() - y.y.mean()) ** 2 for v in gi) / ((y.y - y.y.mean()) ** 2).sum()
                pm = y.groupby(["subject", "group"]).y.mean().reset_index()
                gp = [pm.y[pm.group == s].values for s in groups]
                F, p = stats.f_oneway(*gp)
                eta_part = sum(len(v) * (v.mean() - pm.y.mean()) ** 2 for v in gp) / ((pm.y - pm.y.mean()) ** 2).sum()
                full = smf.mixedlm("y ~ C(group)", y, groups=y["subject"]).fit(reml=False)
                null = smf.mixedlm("y ~ 1", y, groups=y["subject"]).fit(reml=False)
                lr = 2 * (full.llf - null.llf)
                p_lr = stats.chi2.sf(lr, len(groups) - 1)
                reml = smf.mixedlm("y ~ 1", y, groups=y["subject"]).fit()
                v_subj, v_res = float(reml.cov_re.iloc[0, 0]), float(reml.scale)
                icc = v_subj / (v_subj + v_res) if v_subj + v_res > 0 else float("nan")   # NaN if all scores are equal
                deff = 1 + (m_bar - 1) * icc
                rows.append({"model": mname, "metric": cname, "participants": len(pm), "images": len(y),
                             "F_images": F_img, "p_images": p_img, "eta2_images": eta_img,
                             "F_participants": F, "p_participants": p, "eta2_participants": eta_part,
                             "LR_chi2": lr, "p_LR": p_lr, "ICC": icc,
                             "design_effect": deff, "effective_n": len(y) / deff})
    out = pd.DataFrame(rows)
    out.to_csv(os.path.join(cfg.results, "participant_level.csv"), index=False)
    print(f"\nMean images per participant: {m_bar:.1f}")
    print(f"Saved {os.path.join(cfg.results, 'participant_level.csv')}")
    return out
