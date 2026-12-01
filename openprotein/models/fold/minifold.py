"""MiniFold."""

from typing import Any

from openprotein.jobs import futures

from .base import StructurePredictionModel

__all__ = ["MiniFold"]


class MiniFold(StructurePredictionModel):
    """MiniFold, which predicts single protein chains from ESM2 embeddings.

    Its checkpoint is ``minifold``.
    """

    _default_id = "minifold"

    def fold(
        self, complexes: Any, *, num_recycles: int | None = None, **params: Any
    ) -> futures.StructurePredictionFuture:
        """Predict structures of complexes (``batch/structures``).

        Parameters
        ----------
        complexes : str, bytes, Protein, Complex, list of these, or MSAFuture
            Complexes to fold, one structure set per list entry.
        num_recycles : int or None
            Recycles, from 0 to 48. ``None`` lets the model decide.
        **params
            Other params of the model's ``batch/structures`` method, sent as
            given.

        Returns
        -------
        StructurePredictionFuture
            One structure set per complex, in input order.
        """
        return super().fold(complexes, num_recycles=num_recycles, **params)
