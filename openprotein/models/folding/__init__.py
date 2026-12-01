"""Deprecated alias of :py:mod:`openprotein.models.fold`.

.. deprecated:: 0.19.0
    Use :py:mod:`openprotein.models.fold`. This alias is removed in 0.20.0.
"""

from openprotein import _deprecation
from openprotein.models import fold

__all__ = list(fold.__all__)

__getattr__ = _deprecation.alias_package(
    __name__, fold, since="0.19.0", removed_in="0.20.0"
)
