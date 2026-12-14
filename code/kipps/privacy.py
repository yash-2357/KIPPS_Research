"""Renyi-DP accountant for the Poisson-subsampled Gaussian mechanism (DP-SGD) and the
Gaussian mechanism (noisy marginals), with RDP -> (eps, delta) conversion.

References: Mironov 2017 (RDP); Mironov, Talwar & Zhang 2019 (integer-order bound for the
sampled Gaussian mechanism); Canonne, Kamath & Steinke 2020 / Balle et al. 2020 (conversion).
"""
from __future__ import annotations

import math

import numpy as np
from scipy.special import gammaln, logsumexp

ORDERS = np.array(list(range(2, 64)) + [80, 96, 128, 192, 256], dtype=float)


def rdp_sampled_gaussian(q: float, sigma: float, alpha: int) -> float:
    if q == 0:
        return 0.0
    if q == 1.0:
        return alpha / (2 * sigma ** 2)
    a = int(alpha)
    k = np.arange(a + 1)
    log_binom = gammaln(a + 1) - gammaln(k + 1) - gammaln(a - k + 1)
    terms = log_binom + (a - k) * math.log1p(-q) + k * math.log(q) + (k * k - k) / (2 * sigma ** 2)
    return float(logsumexp(terms) / (a - 1))


def rdp_dpsgd(q, sigma, steps, orders=ORDERS):
    return np.array([steps * rdp_sampled_gaussian(q, sigma, a) for a in orders])


def rdp_gaussian(z, orders=ORDERS):
    """Gaussian mechanism with noise multiplier z (std = z * L2-sensitivity)."""
    return orders / (2 * z ** 2)


def eps_from_rdp(rdp, delta, orders=ORDERS):
    eps = rdp + np.log1p(-1 / orders) - (np.log(delta) + np.log(orders)) / (orders - 1)
    i = int(np.nanargmin(eps))
    return float(eps[i]), float(orders[i])


def calibrate_sigma(target_eps, q, steps, delta, extra_rdp=None, lo=0.3, hi=80.0):
    extra = 0 if extra_rdp is None else extra_rdp

    def eps(sig):
        return eps_from_rdp(rdp_dpsgd(q, sig, steps) + extra, delta)[0]

    if eps(hi) > target_eps:
        raise ValueError("target epsilon not reachable")
    for _ in range(60):
        mid = (lo + hi) / 2
        if eps(mid) > target_eps:
            lo = mid
        else:
            hi = mid
    return hi, eps(hi)
