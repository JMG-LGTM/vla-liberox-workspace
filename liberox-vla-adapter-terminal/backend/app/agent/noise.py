"""Temporally correlated action noise for agent takeovers.

Stationary clipped first-order autoregression (discrete Ornstein-Uhlenbeck) from
Agentic-Teacher, arXiv 2611.17394, eq. (1):

    eta_0 = clip(xi_0),  eta_t = clip(rho * eta_{t-1} + sqrt(1 - rho^2) * xi_t)

with xi_t ~ N(0, sigma^2), so sigma is the stationary standard deviation. The
platform executes clip(a_t + eta_t, -1, 1) and keeps the nominal a_t as the label.
The gripper is never perturbed. Units are normalized OSC_POSE actions.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
import hashlib
import json
import math
from typing import Any

import numpy as np

NOISE_MODEL = "stationary_clipped_ar1_v1"


def derive_noise_seed(*parts: Any) -> int:
    """Stable seed for one attempt; 48 bits stay exact in JSON and JavaScript."""
    payload = json.dumps(parts, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    return int.from_bytes(hashlib.sha256(payload).digest()[:6], "big")


@dataclass(frozen=True)
class ActionNoiseConfig:
    seed: int
    enabled: bool = True
    rho: float = 0.85
    sigma: float = 0.02
    clip_translation: float = 0.09
    clip_rotation: float = 0.06

    def __post_init__(self) -> None:
        if type(self.seed) is not int or self.seed < 0:
            raise ValueError("noise seed must be a non-negative integer")
        if not 0.0 <= self.rho < 1.0:
            raise ValueError("noise rho must be in [0, 1)")
        if any(not math.isfinite(value) or value < 0
               for value in (self.sigma, self.clip_translation, self.clip_rotation)):
            raise ValueError("noise sigma and clips must be finite and non-negative")

    def public(self) -> dict[str, Any]:
        return {"model": NOISE_MODEL, **asdict(self)}


class ActionNoise:
    """One noise sequence; call :meth:`execute` exactly once per executed action."""

    def __init__(self, config: ActionNoiseConfig):
        self.config = config
        # A private generator: the simulator's global random state must not move.
        self._rng = np.random.default_rng(config.seed)
        self._limit = np.array([config.clip_translation] * 3 + [config.clip_rotation] * 3)
        self._eta: np.ndarray | None = None

    def _next(self) -> np.ndarray:
        xi = self._rng.normal(0.0, self.config.sigma, 6)
        if self._eta is None:
            eta = xi
        else:
            eta = self.config.rho * self._eta + math.sqrt(1.0 - self.config.rho ** 2) * xi
        self._eta = np.clip(eta, -self._limit, self._limit)
        return self._eta

    def execute(self, nominal: np.ndarray) -> np.ndarray:
        """Return the action to execute for one nominal action."""
        action = np.asarray(nominal, dtype=np.float64).copy()
        if self.config.enabled:
            action[:6] += self._next()
        action[:6] = np.clip(action[:6], -1.0, 1.0)
        return action.astype(np.float32)
