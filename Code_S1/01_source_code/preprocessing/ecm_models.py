"""Equivalent-circuit model (ECM) definitions.

Two candidate models:

* ``randles``  : Rs + (Rct || CPE) + semi-infinite Warburg  (5 parameters)
* ``two_rc``   : Rs + (R1||CPE1) + (R2||CPE2) + Warburg     (8 parameters)

Parameter naming is deliberately neutral (``Rct``/``R1``/``R2`` are arc
resistances, NOT assigned to SEI vs. charge-transfer).  Physical attribution
(SEI / charge-transfer / diffusion) must be argued from frequency ranges and
the literature, not assumed here.

Q and sigma_w are fitted in log10 space for numerical stability; the helper
functions convert back to linear units when reporting.
"""

from __future__ import annotations

import numpy as np

from . import eis_utils

# Parameter descriptors: (name, kind) where kind in {"linear", "log10"}.
RANDLES_PARAMS = [
    ("Rs", "linear"),
    ("L", "log10"),
    ("Rct", "linear"),
    ("Q", "log10"),
    ("alpha", "linear"),
    ("sigma_w", "linear"),
]

TWO_RC_PARAMS = [
    ("Rs", "linear"),
    ("L", "log10"),
    ("R1", "linear"),
    ("Q1", "log10"),
    ("alpha1", "linear"),
    ("R2", "linear"),
    ("Q2", "log10"),
    ("alpha2", "linear"),
    ("sigma_w", "linear"),
]


def _pack(params: dict, spec: list[tuple[str, str]]) -> np.ndarray:
    x = []
    for name, kind in spec:
        v = params[name]
        x.append(np.log10(v) if kind == "log10" else v)
    return np.asarray(x, dtype=float)


def _unpack(x: np.ndarray, spec: list[tuple[str, str]]) -> dict:
    out = {}
    for (name, kind), val in zip(spec, x):
        out[name] = float(10.0 ** val) if kind == "log10" else float(val)
    return out


def randles_z(freq: np.ndarray, params: dict) -> np.ndarray:
    """Rs + jwL + (Rct || CPE) + semi-infinite Warburg."""
    w = eis_utils.omega(freq)
    z_rc = 1.0 / (1.0 / params["Rct"] + params["Q"] * (1j * w) ** params["alpha"])
    z_w = eis_utils.z_warburg_semi_infinite(freq, params["sigma_w"])
    return params["Rs"] + 1j * w * params["L"] + z_rc + z_w


def two_rc_z(freq: np.ndarray, params: dict) -> np.ndarray:
    """Rs + jwL + (R1||CPE1) + (R2||CPE2) + semi-infinite Warburg."""
    w = eis_utils.omega(freq)
    z1 = 1.0 / (1.0 / params["R1"] + params["Q1"] * (1j * w) ** params["alpha1"])
    z2 = 1.0 / (1.0 / params["R2"] + params["Q2"] * (1j * w) ** params["alpha2"])
    z_w = eis_utils.z_warburg_semi_infinite(freq, params["sigma_w"])
    return params["Rs"] + 1j * w * params["L"] + z1 + z2 + z_w


def randles_z_from_vector(freq: np.ndarray, x: np.ndarray) -> np.ndarray:
    return randles_z(freq, _unpack(x, RANDLES_PARAMS))


def two_rc_z_from_vector(freq: np.ndarray, x: np.ndarray) -> np.ndarray:
    return two_rc_z(freq, _unpack(x, TWO_RC_PARAMS))


MODELS = {
    "randles": {
        "params": RANDLES_PARAMS,
        "z_func": randles_z,
        "z_from_vector": randles_z_from_vector,
        "n_params": len(RANDLES_PARAMS),
    },
    "two_rc": {
        "params": TWO_RC_PARAMS,
        "z_func": two_rc_z,
        "z_from_vector": two_rc_z_from_vector,
        "n_params": len(TWO_RC_PARAMS),
    },
}


def initial_guess(freq: np.ndarray, z_re: np.ndarray, z_im: np.ndarray, model: str) -> dict:
    """Data-driven initial guess for a model."""
    z_re = np.asarray(z_re, dtype=float)
    z_im = np.asarray(z_im, dtype=float)
    freq = np.asarray(freq, dtype=float)

    i_min_im = int(np.argmin(np.abs(z_im)))
    rs0 = max(1e-4, float(z_re[i_min_im]))

    delta = float(np.max(z_re) - np.min(z_re))
    rct0 = max(1e-3, delta)

    # series inductance from the highest-frequency imaginary part
    i_high = int(np.argmax(freq))
    l0 = max(1e-9, float(z_im[i_high]) / (2.0 * np.pi * freq[i_high]))

    # peak of -Z_im (semicircle summit)
    neg_im = -z_im
    i_peak = int(np.argmax(neg_im))
    f_peak = max(freq[i_peak], 1e-3)
    # Q ~ 1/(Rct * omega_peak) for alpha ~ 1
    q0 = np.clip(1.0 / (rct0 * 2.0 * np.pi * f_peak), 1e-9, 1.0)

    # Warburg sigma from the lowest-frequency magnitude
    i_low = int(np.argmin(freq))
    z_low = np.sqrt(z_re[i_low] ** 2 + z_im[i_low] ** 2)
    sigma0 = np.clip(z_low * np.sqrt(2.0 * 2.0 * np.pi * freq[i_low]), 1e-6, 100.0)

    if model == "randles":
        return {"Rs": rs0, "L": l0, "Rct": rct0, "Q": q0, "alpha": 0.8, "sigma_w": sigma0}
    # two_rc: split the arc
    return {
        "Rs": rs0,
        "L": l0,
        "R1": rct0 * 0.6, "Q1": q0 * 2.0, "alpha1": 0.8,
        "R2": rct0 * 0.4, "Q2": q0 * 0.1, "alpha2": 0.9,
        "sigma_w": sigma0,
    }


def pack_params(params: dict, model: str) -> np.ndarray:
    return _pack(params, MODELS[model]["params"])


def unpack_params(x: np.ndarray, model: str) -> dict:
    return _unpack(x, MODELS[model]["params"])
