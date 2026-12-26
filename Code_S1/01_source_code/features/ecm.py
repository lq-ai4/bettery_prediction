"""ECM fitting: Randles+L and two-time-constant+L (prefix ``ecm_``).

Models (a series inductance L is included because the Stanford spectra show a
large high-frequency inductive tail):

* Randles+L : Rs + jwL + (Rct || CPE) + semi-infinite Warburg
* two-arc+L : Rs + jwL + (R1||CPE1) + (R2||CPE2) + semi-infinite Warburg

Both are fitted with scipy.optimize.least_squares on the *concatenated* real and
imaginary residuals, with bounds, multi-start, and AIC/BIC.  Arc resistances are
reported neutrally as ``R_arc1`` / ``R_arc2`` (NOT assigned to SEI / charge
transfer a priori).
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.optimize import least_squares

from config import (
    ECM_MAX_NFEV,
    ECM_MULTISTART,
    RANDLES_BOUNDS,
    TWO_RC_BOUNDS,
)
from .utils import aic, bic, omega, rcpe_char_frequency, rcpe_tau_effective, z_cpe, z_warburg

# --------------------------------------------------------------------------- #
# Model definitions
# --------------------------------------------------------------------------- #
RANDLES_PARAMS = [("Rs", "linear"), ("L", "log10"), ("Rct", "linear"),
                  ("Q", "log10"), ("alpha", "linear"), ("sigma_w", "linear")]

TWO_RC_PARAMS = [("Rs", "linear"), ("L", "log10"), ("R1", "linear"), ("Q1", "log10"),
                 ("alpha1", "linear"), ("R2", "linear"), ("Q2", "log10"),
                 ("alpha2", "linear"), ("sigma_w", "linear")]


def _randles_z(freq, p: dict) -> np.ndarray:
    w = omega(freq)
    z_rc = 1.0 / (1.0 / p["Rct"] + p["Q"] * (1j * w) ** p["alpha"])
    return p["Rs"] + 1j * w * p["L"] + z_rc + z_warburg(freq, p["sigma_w"])


def _two_rc_z(freq, p: dict) -> np.ndarray:
    w = omega(freq)
    z1 = 1.0 / (1.0 / p["R1"] + p["Q1"] * (1j * w) ** p["alpha1"])
    z2 = 1.0 / (1.0 / p["R2"] + p["Q2"] * (1j * w) ** p["alpha2"])
    return p["Rs"] + 1j * w * p["L"] + z1 + z2 + z_warburg(freq, p["sigma_w"])


_MODEL_SPEC = {
    "randles": {"params": RANDLES_PARAMS, "bounds": RANDLES_BOUNDS, "z": _randles_z},
    "two_rc": {"params": TWO_RC_PARAMS, "bounds": TWO_RC_BOUNDS, "z": _two_rc_z},
}


def _pack(params: dict, spec: list) -> np.ndarray:
    return np.asarray(
        [np.log10(params[n]) if kind == "log10" else params[n] for n, kind in spec],
        dtype=float,
    )


def _unpack(x: np.ndarray, spec: list) -> dict:
    return {n: float(10.0 ** v) if kind == "log10" else float(v)
            for (n, kind), v in zip(spec, x)}


def _bounds(spec: list, bound_map: dict) -> tuple[np.ndarray, np.ndarray]:
    lo, hi = [], []
    for name, kind in spec:
        key = ("log10_" + name) if kind == "log10" else name
        lb, ub = bound_map[key]
        lo.append(lb)
        hi.append(ub)
    return np.asarray(lo, dtype=float), np.asarray(hi, dtype=float)


def _initial_guess(freq, z_re, z_im, model: str) -> dict:
    i_min_im = int(np.argmin(np.abs(z_im)))
    rs0 = max(1e-4, float(z_re[i_min_im]))
    rct0 = max(1e-3, float(np.max(z_re) - np.min(z_re)))
    i_high = int(np.argmax(freq))
    l0 = max(1e-9, float(z_im[i_high]) / (2.0 * np.pi * freq[i_high]))

    neg_im = -z_im
    i_peak = int(np.argmax(neg_im))
    f_peak = max(freq[i_peak], 1e-3)
    q0 = np.clip(1.0 / (rct0 * 2.0 * np.pi * f_peak), 1e-9, 1.0)

    i_low = int(np.argmin(freq))
    z_low = float(np.hypot(z_re[i_low], z_im[i_low]))
    sigma0 = np.clip(z_low * np.sqrt(2.0 * 2.0 * np.pi * freq[i_low]), 1e-6, 100.0)

    if model == "randles":
        return {"Rs": rs0, "L": l0, "Rct": rct0, "Q": q0, "alpha": 0.8, "sigma_w": sigma0}
    return {"Rs": rs0, "L": l0, "R1": rct0 * 0.6, "Q1": q0 * 2.0, "alpha1": 0.8,
            "R2": rct0 * 0.4, "Q2": q0 * 0.1, "alpha2": 0.9, "sigma_w": sigma0}


def _fit_quality(freq, z_re, z_im, x, model: str) -> dict:
    spec = _MODEL_SPEC[model]
    z = spec["z"](freq, _unpack(x, spec["params"]))
    re, im = z.real, z.imag
    n = len(freq) * 2
    k = len(spec["params"])

    r_re = re - z_re
    r_im = im - z_im
    rss = float(np.sum(r_re ** 2) + np.sum(r_im ** 2))

    def _r2(y, yh):
        ss_res = float(np.sum((y - yh) ** 2))
        ss_tot = float(np.sum((y - np.mean(y)) ** 2))
        return 1.0 - ss_res / ss_tot if ss_tot > 0 else np.nan

    return {
        "rmse_complex": float(np.sqrt(rss / n)),
        "rmse_real": float(np.sqrt(np.mean(r_re ** 2))),
        "rmse_imag": float(np.sqrt(np.mean(r_im ** 2))),
        "r2_real": _r2(z_re, re),
        "r2_imag": _r2(z_im, im),
        "aic": aic(n, rss, k),
        "bic": bic(n, rss, k),
    }


def _fit_model(freq, z_re, z_im, model: str) -> dict:
    """Fit one model with multi-start least_squares."""
    spec = _MODEL_SPEC[model]
    result = {"model": model, "fit_success": False, "fit_message": "",
              "n_points": len(freq)}
    result.update({n: np.nan for n, _ in spec["params"]})
    result.update({"rmse_complex": np.nan, "rmse_real": np.nan, "rmse_imag": np.nan,
                   "r2_real": np.nan, "r2_imag": np.nan, "aic": np.nan, "bic": np.nan})

    if len(freq) < len(spec["params"]) + 1:
        result["fit_message"] = "insufficient points"
        return result

    mask = np.isfinite(freq) & np.isfinite(z_re) & np.isfinite(z_im) & (freq > 0)
    if mask.sum() < len(spec["params"]) + 1:
        result["fit_message"] = "insufficient valid points"
        return result
    freq, z_re, z_im = freq[mask], z_re[mask], z_im[mask]

    lo, hi = _bounds(spec["params"], spec["bounds"])
    x0 = np.clip(_pack(_initial_guess(freq, z_re, z_im, model), spec["params"]), lo, hi)

    best = None
    rng = np.random.default_rng(0)
    for t in range(1 + ECM_MULTISTART):
        x = x0.copy()
        if t > 0:
            x = np.clip(x + rng.normal(0, 0.3, size=x.shape), lo, hi)
        try:
            sol = least_squares(
                lambda xv: _residual(xv, freq, z_re, z_im, model),
                x, bounds=(lo, hi), max_nfev=ECM_MAX_NFEV,
            )
            cost = float(np.sum(sol.fun ** 2))
            if best is None or cost < best["cost"]:
                best = {"x": sol.x, "cost": cost, "msg": sol.message, "ok": bool(sol.success)}
        except Exception as exc:  # noqa: BLE001
            result["fit_message"] = f"{exc}"
            continue

    if best is None:
        result["fit_message"] = result.get("fit_message") or "fitting failed"
        return result

    result.update(_unpack(best["x"], spec["params"]))
    result.update(_fit_quality(freq, z_re, z_im, best["x"], model))
    result["fit_success"] = best["ok"]
    result["fit_message"] = best["msg"]
    return result


def _residual(x, freq, z_re, z_im, model):
    spec = _MODEL_SPEC[model]
    z = spec["z"](freq, _unpack(x, spec["params"]))
    return np.concatenate([z.real - z_re, z.imag - z_im])


# --------------------------------------------------------------------------- #
# Public fit functions
# --------------------------------------------------------------------------- #
def fit_randles_l(freq, z_re, z_im) -> dict:
    """Fit Randles+L (Rs + jwL + (Rct||CPE) + Warburg)."""
    return _fit_model(np.asarray(freq, float), np.asarray(z_re, float),
                      np.asarray(z_im, float), "randles")


def fit_two_arc_l(freq, z_re, z_im) -> dict:
    """Fit two-time-constant+L (Rs + jwL + (R1||CPE1)+(R2||CPE2) + Warburg)."""
    return _fit_model(np.asarray(freq, float), np.asarray(z_re, float),
                      np.asarray(z_im, float), "two_rc")


def _unified(res_randles: dict, res_two: dict, best_model: str) -> dict:
    """Map the selected model to a neutral unified feature schema."""
    best = res_randles if best_model == "randles" else res_two
    f = {
        "ecm_model": best_model if best["fit_success"] else "none",
        "ecm_fit_success": bool(best["fit_success"]),
        "ecm_Rs": np.nan, "ecm_L": np.nan, "ecm_sigma_w": np.nan,
        "ecm_R_arc1": np.nan, "ecm_Q1": np.nan, "ecm_alpha1": np.nan,
        "ecm_R_arc2": np.nan, "ecm_Q2": np.nan, "ecm_alpha2": np.nan,
        "ecm_tau1": np.nan, "ecm_tau2": np.nan, "ecm_fchar1": np.nan, "ecm_fchar2": np.nan,
        "ecm_rmse": np.nan, "ecm_rmse_real": np.nan, "ecm_rmse_imag": np.nan,
        "ecm_r2_real": np.nan, "ecm_r2_imag": np.nan, "ecm_aic": np.nan, "ecm_bic": np.nan,
    }
    if not best["fit_success"]:
        return f

    f["ecm_Rs"] = best["Rs"]
    f["ecm_L"] = best["L"]
    f["ecm_sigma_w"] = best["sigma_w"]
    f["ecm_rmse"] = best["rmse_complex"]
    f["ecm_rmse_real"] = best["rmse_real"]
    f["ecm_rmse_imag"] = best["rmse_imag"]
    f["ecm_r2_real"] = best["r2_real"]
    f["ecm_r2_imag"] = best["r2_imag"]
    f["ecm_aic"] = best["aic"]
    f["ecm_bic"] = best["bic"]

    if best_model == "randles":
        f["ecm_R_arc1"] = best["Rct"]
        f["ecm_Q1"] = best["Q"]
        f["ecm_alpha1"] = best["alpha"]
        f["ecm_tau1"] = rcpe_tau_effective(best["Rct"], best["Q"], best["alpha"])
        f["ecm_fchar1"] = rcpe_char_frequency(best["Rct"], best["Q"], best["alpha"])
    else:
        f["ecm_R_arc1"] = best["R1"]
        f["ecm_Q1"] = best["Q1"]
        f["ecm_alpha1"] = best["alpha1"]
        f["ecm_R_arc2"] = best["R2"]
        f["ecm_Q2"] = best["Q2"]
        f["ecm_alpha2"] = best["alpha2"]
        f["ecm_tau1"] = rcpe_tau_effective(best["R1"], best["Q1"], best["alpha1"])
        f["ecm_fchar1"] = rcpe_char_frequency(best["R1"], best["Q1"], best["alpha1"])
        f["ecm_tau2"] = rcpe_tau_effective(best["R2"], best["Q2"], best["alpha2"])
        f["ecm_fchar2"] = rcpe_char_frequency(best["R2"], best["Q2"], best["alpha2"])
    return f


def extract_ecm_features(df_spectrum: pd.DataFrame):
    """Fit both ECMs and return (unified_dict, randles_result, twoarc_result, best_model)."""
    freq = np.asarray(df_spectrum["freq"], dtype=float)
    z_re = np.asarray(df_spectrum["Z_re"], dtype=float)
    z_im = np.asarray(df_spectrum["Z_im"], dtype=float)

    res_r = fit_randles_l(freq, z_re, z_im)
    res_t = fit_two_arc_l(freq, z_re, z_im)

    candidates = []
    if res_r["fit_success"]:
        candidates.append(("randles", res_r))
    if res_t["fit_success"]:
        candidates.append(("two_rc", res_t))

    if not candidates:
        best_model = "none"
    else:
        best_model, _ = min(candidates, key=lambda c: c[1]["aic"])  # lower AIC

    unified = _unified(res_r, res_t, best_model)
    return unified, res_r, res_t, best_model
