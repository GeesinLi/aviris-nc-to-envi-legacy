"""Conservative whole-band checks shared by both converters."""
import numpy as np


def signal_issue(values, reflectance=True):
    """Pass only finite, valid, decoded samples. Never clip individual pixels."""
    if not values.size:
        return 'all NoData'
    lo, hi = float(values.min()), float(values.max())
    if lo == hi == 0:
        return 'all zero'
    # NC BitGroom can store the same -0.01 sentinel as several adjacent floats.
    if reflectance and max(abs(lo + .01), abs(hi + .01)) <= 1e-6:
        return 'uniform -0.01 placeholder'
    if lo == hi and values.size > 1:
        return 'constant'
    return None

