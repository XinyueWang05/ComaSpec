"""ComaSpec — a physics-first framework for non-LTE molecular line radiative transfer.

ComaSpec models molecular spectroscopy and non-LTE radiative transfer in cometary
comae, planetary atmospheres, and other astrophysical media. Its architecture mirrors
the governing physics: physical entities are first-class objects, state is stored as
contiguous arrays, and algorithms are vectorized for NumPy/CuPy/JAX.
"""

from . import constants, index

__version__ = "0.0.1"

__all__ = ["constants", "index", "__version__"]
