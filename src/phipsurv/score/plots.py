"""Compact, exportable diagnostic figures for a frozen survival score."""

from __future__ import annotations

import re
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from lifelines import KaplanMeierFitter


def render_plots(out: Path, fold_metrics: pd.DataFrame, stability: pd.DataFrame,
                 development_scores: pd.DataFrame, development: pd.DataFrame,
                 external: dict[str, pd.DataFrame], settings, time_col: str,
                 event_col: str):
    means = fold_metrics.groupby("model").c_index.agg(["mean", "std"])
    fig, ax = plt.subplots(figsize=(6, 4))
    means["mean"].plot.bar(yerr=means["std"], ax=ax, color="#377e9e", capsize=4)
    ax.set_ylim(0, 1)
    ax.set_ylabel("Held-out fold C-index (mean ± fold SD)")
    ax.set_xlabel("")
    ax.set_title("Repeated outer validation")
    ax.tick_params(axis="x", rotation=20)
    ax.text(0.01, 0.02, "Fold SD is not a confidence interval", transform=ax.transAxes,
            fontsize=8)
    fig.tight_layout()
    fig.savefig(out / "heldout_cindex.png", dpi=200)
    plt.close(fig)

    ranked = stability.loc[stability["mean_beta_including_zeros"].abs().gt(1e-10)]
    ranked = ranked.reindex(ranked["mean_beta_including_zeros"].abs().nlargest(15).index)
    if not ranked.empty:
        fig, ax = plt.subplots(figsize=(8, max(4, .37 * len(ranked))))
        labels = [str(x) for x in ranked.index]
        vals = ranked["mean_beta_including_zeros"].iloc[::-1]
        ax.barh(labels[::-1], vals, color=np.where(vals > 0, "#af6144", "#39856d"))
        ax.axvline(0, color="black", linewidth=.8)
        ax.set_xlabel("Mean peptide coefficient across outer fits (zeros included)")
        ax.set_title("Positive: higher death hazard; negative: lower")
        fig.tight_layout()
        fig.savefig(out / "peptide_coefficients.png", dpi=200)
        plt.close(fig)

    chosen = ranked.index[:10] if development_scores.risk_group.nunique() == 2 else []
    if len(chosen):
        descriptive = pd.read_csv(out / "selected_features_by_development_risk_group.csv",
                                  index_col=0)
        # The table is already conditional on the score groups; descriptive only.
        subset = descriptive.reindex(chosen).dropna(how="all")
        if not subset.empty and {"low", "high"}.issubset(subset.columns):
            fig, ax = plt.subplots(figsize=(8, max(4, .4 * len(subset))))
            yy = np.arange(len(subset))
            ax.barh(yy - .17, subset["low"], height=.34, label="Lower score", color="#39856d")
            ax.barh(yy + .17, subset["high"], height=.34, label="Higher score", color="#af6144")
            ax.set_yticks(yy, subset.index)
            ax.set_xlabel("Proportion enriched" if settings.representation == "binary"
                          else "Mean transformed peptide value")
            ax.set_title("Descriptive distribution by development score group")
            ax.legend(frameon=False)
            fig.tight_layout()
            fig.savefig(out / "peptides_by_score_group.png", dpi=200)
            plt.close(fig)

    oof = pd.read_csv(out / "development_heldout_scores.csv")
    averaged = oof.loc[oof.model.eq("peptide")].groupby("sample_id").score.mean()
    if averaged.nunique() > 1:
        split = float(averaged.median())
        labels = pd.Series(np.where(averaged > split, "high", "low"), index=averaged.index)
        if labels.nunique() == 2:
            fig, ax = plt.subplots(figsize=(6, 4))
            for label, colour in (("low", "#39856d"), ("high", "#af6144")):
                ids = labels.index[labels.eq(label)]
                km = KaplanMeierFitter()
                km.fit(development.loc[ids, time_col], development.loc[ids, event_col],
                       label=f"{label.capitalize()} held-out score (n={len(ids)})")
                km.plot_survival_function(ax=ax, ci_show=True, color=colour)
            ax.set(xlabel="Months since baseline", ylabel="Overall survival probability",
                   title="Averaged held-out scores (descriptive median split)")
            ax.set_ylim(0, 1.02)
            fig.tight_layout()
            fig.savefig(out / "development_oof_km.png", dpi=200)
            plt.close(fig)

    for name, cohort in external.items():
        for kind in ("peptide", "stability"):
            filename = out / f"external_{name}_{kind}_scores.csv"
            if not filename.exists():
                continue
            pred = pd.read_csv(filename).set_index("sample_id")
            if not pred.index.isin(cohort.index).all() or pred.risk_group.nunique() < 2:
                continue
            fig, ax = plt.subplots(figsize=(6, 4))
            for label, colour in (("low", "#39856d"), ("high", "#af6144")):
                ids = pred.index[pred.risk_group.eq(label)]
                if not len(ids):
                    continue
                km = KaplanMeierFitter()
                km.fit(cohort.loc[ids, time_col], cohort.loc[ids, event_col],
                       label=f"{label.capitalize()} score (n={len(ids)})")
                km.plot_survival_function(ax=ax, ci_show=True, color=colour)
            ax.set(xlabel="Months since baseline", ylabel="Overall survival probability",
                   title=f"Frozen {kind} cutoff: {name}")
            ax.set_ylim(0, 1.02)
            fig.tight_layout()
            safe = re.sub(r"[^a-zA-Z0-9_-]", "_", name)
            fig.savefig(out / f"external_{safe}_{kind}_km.png", dpi=200)
            plt.close(fig)
