"""QC plotting helpers (Nyquist fit overlay, Bode, feature-vs-SOH).

Only invoked when ``save_plots=True``; not part of the numeric pipeline.
Nyquist plots use ``-Z_im`` for display but the stored ``Z_im`` is unchanged.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from . import ecm_models


def make_plots(df_clean: pd.DataFrame, df_features: pd.DataFrame, fig_dir) -> None:
    fig_dir = str(fig_dir)
    import os
    os.makedirs(fig_dir, exist_ok=True)

    # 1) Nyquist overlay of a few random spectra
    if "spectrum_id" in df_clean.columns:
        ids = df_clean["spectrum_id"].unique()
        ids = np.random.choice(ids, size=min(6, len(ids)), replace=False)
        fig, ax = plt.subplots(figsize=(6, 6))
        for sid in ids:
            sub = df_clean[df_clean["spectrum_id"] == sid]
            ax.plot(sub["Z_re"], -sub["Z_im"], "-o", ms=3, label=sid)
        ax.set_xlabel("Z' (Ω)")
        ax.set_ylabel("-Z'' (Ω)")
        ax.set_title("Nyquist (QC)")
        ax.legend(fontsize=7, loc="best")
        fig.tight_layout()
        fig.savefig(f"{fig_dir}/nyquist_sample.png", dpi=150)
        plt.close(fig)

    # 2) ECM feature vs SOH scatter (Rs and R1)
    if {"ecm_Rs", "SOH_calculated"}.issubset(df_features.columns):
        fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
        axes[0].scatter(df_features["SOH_calculated"], df_features["ecm_Rs"], s=12)
        axes[0].set_xlabel("SOH_calculated")
        axes[0].set_ylabel("ecm_Rs (Ω)")
        axes[0].set_title("Rs vs SOH")
        axes[1].scatter(df_features["SOH_calculated"], df_features["ecm_R1"], s=12)
        axes[1].set_xlabel("SOH_calculated")
        axes[1].set_ylabel("ecm_R1 (Ω)")
        axes[1].set_title("R_arc1 vs SOH")
        fig.tight_layout()
        fig.savefig(f"{fig_dir}/ecm_vs_soh.png", dpi=150)
        plt.close(fig)

    # 3) low-frequency impedance vs SOH
    if {"f_0.1Hz_Zmag", "SOH_calculated"}.issubset(df_features.columns):
        fig, ax = plt.subplots(figsize=(5.5, 4.5))
        ax.scatter(df_features["SOH_calculated"], df_features["f_0.1Hz_Zmag"], s=12)
        ax.set_xlabel("SOH_calculated")
        ax.set_ylabel("|Z| @ 0.1 Hz (Ω)")
        ax.set_title("Low-freq |Z| vs SOH")
        fig.tight_layout()
        fig.savefig(f"{fig_dir}/lowfreq_Zmag_vs_soh.png", dpi=150)
        plt.close(fig)


def plot_fit_overlay(sid: str, df_clean: pd.DataFrame, df_ecm: pd.DataFrame):
    """Plot observed vs ECM-fitted Nyquist for one spectrum."""
    sub = df_clean[df_clean["spectrum_id"] == sid]
    if sub.empty:
        return
    freq = sub["freq"].to_numpy()
    z_re = sub["Z_re"].to_numpy()
    z_im = sub["Z_im"].to_numpy()

    fit = df_ecm[df_ecm["spectrum_id"] == sid]
    fig, ax = plt.subplots(figsize=(6, 6))
    ax.plot(z_re, -z_im, "o", ms=4, label="observed")
    if not fit.empty:
        model = fit.iloc[0]["best_model"]
        params = {k: fit.iloc[0][f"{model}_{k}"] for k in
                  [p for p, _ in ecm_models.MODELS[model]["params"]]}
        z = ecm_models.MODELS[model]["z_func"](freq, params)
        ax.plot(z.real, -z.imag, "-", lw=1.5, label=f"fit ({model})")
    ax.set_xlabel("Z' (Ω)")
    ax.set_ylabel("-Z'' (Ω)")
    ax.set_title(sid)
    ax.legend()
    return fig
