"""Shared threshold handling for Arase wavelet diagnostics."""

import numpy as np


SVD_LIMITS = ('svd_min_anisotropy', 'svd_max_Q_B', 'svd_max_noise_gain_squared')


def validate_magnetic_noise_floor(value):
    """Normalize a user-facing floor in nT²/Hz, with None disabling the gate."""
    if value is None:
        return None
    try:
        value = float(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError('Magnetic noise floor must be positive and finite (nT²/Hz), or None.') from exc
    if not np.isfinite(value) or value <= 0:
        raise ValueError('Magnetic noise floor must be positive and finite (nT²/Hz), or None.')
    return value


def saved_limit(attrs, name):
    """Read a numeric cutoff from metadata that uses NaN for disabled."""
    value = attrs.get(name)
    return float(value) if value is not None and np.isfinite(value) else None


def check_svd_cache_settings(segments, *, min_anisotropy, max_qb, max_noise_gain_squared):
    """Ensure saved SVD products reflect the thresholds set in the notebook."""
    expected = (min_anisotropy, max_qb, max_noise_gain_squared)
    for data in segments:
        for name, target in zip(SVD_LIMITS, expected):
            value = saved_limit(data.attrs, name)
            if value != target:
                raise ValueError(
                    f'Saved CWT/SVD {name} is {value!r}, but the notebook requests {target!r}. '
                    'Rerun the Wavelet analysis calculation and loading cells.'
                )


def svd_cache_signature(segments):
    """Summarize the source fingerprints and thresholds for AW-fit reuse."""
    return repr([
        (str(data.attrs.get('input_fingerprint', '')), *(saved_limit(data.attrs, key) for key in SVD_LIMITS))
        for data in segments
    ])
