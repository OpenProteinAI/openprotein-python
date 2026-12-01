"""Deprecated alias of :py:mod:`openprotein.models.foundation`.

.. deprecated:: 0.19.0
    Use :py:mod:`openprotein.models.foundation`. This alias is removed in 0.20.0.
"""

from openprotein import _deprecation
from openprotein.models import foundation

__all__ = list(foundation.__all__)

__getattr__ = _deprecation.alias_package(
    __name__, foundation, since="0.19.0", removed_in="0.20.0"
)
