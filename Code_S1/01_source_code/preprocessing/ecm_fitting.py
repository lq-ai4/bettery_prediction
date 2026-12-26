"""ECM parameter fitting using scipy.optimize.least_squares.

The residual vector concatenates the real and imaginary errors so that both
parts of the impedance are fitted simultaneously (not only Z_re):

    residual = [ Re(model) - Re(obs) ; Im(model) - Im(obs) ]

Multi-start (a data-driven guess plus ``ECM_MULTISTART`` jittered restarts) is
used to reduce the chance of converging to a poor local minimum.
"""

from __future__ import annotations

import logging

import numpy as np
from scipy.optimize import least_squares

from . import config, ecm_models

logger = logging.getLogger(__name__)


def _residual(x, freq, z_re, z_im, model):
    z = ecm_models.MODELS[model]["z_from_vector"](freq, x)
    return np.concatenate([z.real - z_re, z.imag - z_im])


def _bounds(model: str):
    """Return (lo, hi) arrays in *fitting* space.

    For ``log10`` parameters the config bounds are already expressed in log10
    units (keys ``log10_Q`` / ``log10_Q1`` / ``log10_Q2``), so they are used
    directly.  For linear parameters the bound key equals the parameter name.
    """
    b = config.RANDLES_BOUNDS if model == "randles" else config.TWO_RC_BOUNDS
    spec = ecm_models.MODELS[model]["params"]
    lo, hi = [], []
    for name, kind in spec:
        key = ("log10_" + name) if kind == "log10" else name
        if key not in b:
            raise KeyError(f"Missing bound for {model} parameter {name!r} (key {key!r})")
        lb, ub = b[key]
        lo.append(lb)
        hi.append(ub)
    return np.asarray(lo, dtype=float), np.asarray(hi, dtype=float)


def _fit_quality(freq, z_re, z_im, x, model):
    """RMSE (complex/real/imag), R2 (real/imag), AIC, BIC."""
    z = ecm_models.MODELS[model]["z_from_vector"](freq, x)
    re = z.real
    im = z.imag
    n = len(freq) * 2  # real + imaginary observations
    k = ecm_models.MODELS[model]["n_params"]

    resid_re = re - z_re
    resid_im = im - z_im
    rss = float(np.sum(resid_re**2) + np.sum(resid_im**2))

    rmse_complex = float(np.sqrt(rss / n))
    rmse_real = float(np.sqrt(np.mean(resid_re**2)))
    rmse_imag = float(np.sqrt(np.mean(resid_im**2)))

    def r2(y, yhat):
        ss_res = float(np.sum((y - yhat) ** 2))
        ss_tot = float(np.sum((y - np.mean(y)) ** 2))
        return 1.0 - ss_res / ss_tot if ss_tot > 0 else np.nan

    r2_real = r2(z_re, re)
    r2_imag = r2(z_im, im)

    if rss > 0:
        aic = n * np.log(rss / n) + 2 * k
        bic = n * np.log(rss / n) + k * np.log(n)
    else:
        aic = bic = -np.inf

    return {
        "rmse_complex": rmse_complex,
        "rmse_real": rmse_real,
        "rmse_imag": rmse_imag,
        "r2_real": r2_real,
        "r2_imag": r2_imag,
        "aic": aic,
        "bic": bic,
    }


def fit_ecm(freq, z_re, z_im, model: str) -> dict:
    """Fit one ECM to a spectrum.

    Returns a dict with parameter values (linear units), fit-quality metrics,
    and ``fit_success``/``fit_message``.
    """
    freq = np.asarray(freq, dtype=float)
    z_re = np.asarray(z_re, dtype=float)
    z_im = np.asarray(z_im, dtype=float)

    result = {
        "model": model,
        "fit_success": False,
        "fit_message": "",
        "n_points": len(freq),
    }
    spec = ecm_models.MODELS[model]["params"]
    result.update({name: np.nan for name, _ in spec})
    result.update({
        "rmse_complex": np.nan, "rmse_real": np.nan, "rmse_imag": np.nan,
        "r2_real": np.nan, "r2_imag": np.nan, "aic": np.nan, "bic": np.nan,
    })

    if len(freq) < ecm_models.MODELS[model]["n_params"] + 1:
        result["fit_message"] = "insufficient points"
        return result

    mask = np.isfinite(freq) & np.isfinite(z_re) & np.isfinite(z_im) & (freq > 0)
    if mask.sum() < ecm_models.MODELS[model]["n_params"] + 1:
        result["fit_message"] = "insufficient valid points"
        return result
    freq, z_re, z_im = freq[mask], z_re[mask], z_im[mask]

    lo, hi = _bounds(model)
    x0 = ecm_models.pack_params(ecm_models.initial_guess(freq, z_re, z_im, model), model)
    x0 = np.clip(x0, lo, hi)

    best = None
    rng = np.random.default_rng(0)
    n_tries = 1 + config.ECM_MULTISTART
    for t in range(n_tries):
        x = x0.copy()
        if t > 0:
            # jitter in log space where appropriate; keep within bounds
            x = x + rng.normal(0, 0.3, size=x.shape)
            x = np.clip(x, lo, hi)
        try:
            sol = least_squares(
                _residual, x, args=(freq, z_re, z_im, model),
                bounds=(lo, hi), max_nfev=config.ECM_MAX_NFEV, verbose=0,
            )
            cost = float(np.sum(sol.fun ** 2))
            if best is None or cost < best["cost"]:
                best = {"x": sol.x, "cost": cost, "message": sol.message,
                        "success": bool(sol.success)}
        except Exception as exc:  # noqa: BLE001
            logger.debug("ECM fit exception (%s): %s", model, exc)
            continue

    if best is None:
        result["fit_message"] = "fitting failed"
        return result

    params = ecm_models.unpack_params(best["x"], model)
    result.update(params)
    result.update(_fit_quality(freq, z_re, z_im, best["x"], model))
    result["fit_success"] = best["success"]
    result["fit_message"] = best["message"]
    return result
