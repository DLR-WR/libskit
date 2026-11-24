"""Application of externally supplied Aryelle calibrations (never their fitting)."""
from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType

import numpy as np
import pandas as pd
from scipy.ndimage import binary_dilation, median_filter
from scipy.sparse import diags
from scipy.sparse.linalg import spsolve


@dataclass(frozen=True)
class BilinearCalibration:
    """Raw coordinate -> vacuum nm: raw - (a * pixel + b * raw + c).

    Coefficients must be derived against vacuum references, not legacy air maps.
    """
    a: float
    b: float
    c: float

    def __post_init__(self):
        if not np.isfinite([self.a, self.b, self.c]).all():
            raise ValueError("Bilinear coefficients must be finite")

    def apply(self, raw, pixels, order):
        return raw - (self.a * pixels + self.b * raw + self.c)


@dataclass(frozen=True)
class PerOrderCalibration:
    """Raw -> vacuum nm, keyed by order: centre - shift + d * (raw - centre)."""
    coefficients: Mapping[int, tuple[float, float, float]]

    def __post_init__(self):
        coefficients = dict(self.coefficients)
        if not coefficients:
            raise ValueError("Per-order calibration cannot be empty")
        for order, values in coefficients.items():
            if not isinstance(order, (int, np.integer)) or len(values) != 3:
                raise ValueError("Expected integer orders and (centre, shift, dispersion)")
            if not np.isfinite(values).all() or values[2] <= 0:
                raise ValueError(f"Invalid per-order coefficients for order {order}")
        object.__setattr__(self, "coefficients", MappingProxyType(coefficients))

    @classmethod
    def from_csv(cls, path: str | Path):
        table = pd.read_csv(path)
        required = ["order", "centre_raw_nm", "shift_nm", "dispersion", "output_medium"]
        if not set(required).issubset(table.columns):
            raise ValueError(f"Calibration CSV requires {required}")
        if table.order.duplicated().any() or not table.output_medium.eq("vacuum").all():
            raise ValueError("Calibration requires unique orders and vacuum output")
        if not np.isfinite(table.order).all() or (table.order % 1 != 0).any():
            raise ValueError("Calibration order numbers must be integers")
        return cls({
            int(row.order): (row.centre_raw_nm, row.shift_nm, row.dispersion)
            for row in table.itertuples()
        })

    def apply(self, raw, pixels, order):
        if order not in self.coefficients:
            raise KeyError(f"No wavelength calibration for order {order}")
        centre, shift, dispersion = self.coefficients[order]
        return centre - shift + dispersion * (raw - centre)


@dataclass(frozen=True)
class ResponseCurve:
    """Instrument response (counts / intensity), indexed by raw air nm."""
    wavelengths: np.ndarray
    response: np.ndarray

    def __post_init__(self):
        x, y = np.array(self.wavelengths, dtype=float), np.array(self.response, dtype=float)
        if (x.ndim != 1 or y.shape != x.shape or x.size < 2
                or not np.isfinite(x).all() or not np.isfinite(y).all()
                or not np.all(np.diff(x) > 0) or np.any(y <= 0)):
            raise ValueError("Response curve requires increasing raw air nm and positive finite response")
        x.setflags(write=False)
        y.setflags(write=False)
        object.__setattr__(self, "wavelengths", x)
        object.__setattr__(self, "response", y)


@dataclass(frozen=True)
class IntensityCalibration:
    """Global or per-order response evaluated on the original raw air axis."""
    curves: ResponseCurve | Mapping[int, ResponseCurve]

    def __post_init__(self):
        if not isinstance(self.curves, ResponseCurve):
            curves = dict(self.curves)
            if not curves or any(not isinstance(order, (int, np.integer))
                                 or not isinstance(curve, ResponseCurve)
                                 for order, curve in curves.items()):
                raise ValueError("Intensity calibration requires response curves keyed by integer orders")
            object.__setattr__(self, "curves", MappingProxyType(curves))

    @classmethod
    def from_npz(cls, path: str | Path, *, coordinates: str):
        """Read existing response exports; legacy files must declare coordinates."""
        if coordinates != "raw_air_nm":
            raise ValueError("Only raw_air_nm intensity coordinates are supported")
        with np.load(path, allow_pickle=False) as data:
            if "order_numbers" in data:
                orders = data["order_numbers"]
                if (orders.ndim != 1 or orders.size == 0 or not np.isfinite(orders).all()
                        or np.any(orders % 1) or len(np.unique(orders)) != len(orders)):
                    raise ValueError("Response order numbers must be unique integers")
                return cls({
                    int(order): ResponseCurve(
                        data[f"wavelength_nm_order_{int(order)}"],
                        data[f"response_order_{int(order)}"],
                    ) for order in orders
                })
            return cls(ResponseCurve(data["wavelength_nm"], data["response"]))

    def curve(self, order):
        if isinstance(self.curves, ResponseCurve):
            return self.curves
        if order not in self.curves:
            raise KeyError(f"No intensity calibration for order {order}")
        return self.curves[order]


@dataclass(frozen=True)
class AryCalibration:
    wavelength: BilinearCalibration | PerOrderCalibration
    intensity: IntensityCalibration

    def __post_init__(self):
        if (not isinstance(self.wavelength, (BilinearCalibration, PerOrderCalibration))
                or not isinstance(self.intensity, IntensityCalibration)):
            raise TypeError("AryCalibration requires a vacuum wavelength map and intensity response")


@dataclass(frozen=True)
class ALSBackground:
    """Whole-spectrum ALS, optionally refined to centre the background noise."""
    smoothing: float = 1e7
    asymmetry: float = 0.001
    iterations: int = 10
    center_noise: bool = False

    def __post_init__(self):
        if (not np.isfinite([self.smoothing, self.asymmetry]).all()
                or self.smoothing <= 0 or not 0 < self.asymmetry < 1
                or not isinstance(self.iterations, int) or self.iterations < 1):
            raise ValueError("Invalid ALS smoothing, asymmetry, or iteration count")
        if not isinstance(self.center_noise, bool):
            raise TypeError("center_noise must be a boolean")

    def estimate(self, values):
        y = np.asarray(values, dtype=float)
        if y.ndim != 1 or y.size < 3 or not np.isfinite(y).all():
            raise ValueError("ALS requires at least three finite samples")
        difference = diags([1., -2., 1.], [0, 1, 2], shape=(y.size - 2, y.size))
        penalty = self.smoothing * (difference.T @ difference)
        weights = np.ones(y.size)
        for _ in range(self.iterations):
            baseline = spsolve((diags(weights) + penalty).tocsc(), weights * y)
            weights = np.where(y > baseline, self.asymmetry, 1 - self.asymmetry)
        if not np.isfinite(baseline).all():
            raise ValueError("ALS produced a non-finite background")
        if self.center_noise:
            if np.ptp(y) == 0:
                return y.copy()
            window = min(301, y.size if y.size % 2 else y.size - 1)
            differences = np.diff(y, prepend=y[0])
            noise = (1.4826 * median_filter(
                np.abs(differences - median_filter(differences, size=window)), size=window,
            ) / np.sqrt(2))
            noise = np.maximum(noise, np.sqrt(np.finfo(float).eps) * np.max(np.abs(y)))
            previous = None
            for _ in range(self.iterations):
                residual = y - baseline
                # Local statistics only classify samples; the fit remains global.
                centre = median_filter(residual, size=window)
                keep = ~binary_dilation(
                    residual - centre > 3 * noise, iterations=5,
                )
                if keep.sum() < 3:
                    raise ValueError("Too few noise samples for centred ALS")
                if previous is not None and np.array_equal(keep, previous):
                    break
                weights = keep.astype(float)
                baseline = spsolve((diags(weights) + penalty).tocsc(), weights * y)
                if not np.isfinite(baseline).all():
                    raise ValueError("Noise-centred ALS produced a non-finite background")
                previous = keep
        return baseline
