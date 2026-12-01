"""AlphaFold2."""

from typing import Any

from openprotein.jobs import futures

from .base import StructurePredictionModel

__all__ = ["AlphaFold2"]


class AlphaFold2(StructurePredictionModel):
    """AlphaFold2, which predicts proteins and protein complexes from an MSA.

    Its checkpoint is ``alphafold2``.
    """

    _default_id = "alphafold2"

    def fold(
        self,
        complexes: Any,
        *,
        num_models: int = 1,
        num_recycles: int | None = None,
        num_relax: int = 0,
        **params: Any,
    ) -> futures.StructurePredictionFuture:
        """Predict structures of complexes (``batch/structures``).

        Parameters
        ----------
        complexes : str, bytes, Protein, Complex, list of these, or MSAFuture
            Complexes to fold, one structure set per list entry.
        num_models : int
            AlphaFold2 models to run, from 1 to 5.
        num_recycles : int or None
            Recycles, from 0 to 48. ``None`` lets the model decide.
        num_relax : int
            Relaxation steps, from 0 to 5.
        **params
            Other params of the model's ``batch/structures`` method, sent as
            given.

        Returns
        -------
        StructurePredictionFuture
            One structure set per complex, in input order.
        """
        return super().fold(
            complexes,
            num_models=num_models,
            num_recycles=num_recycles,
            num_relax=num_relax,
            **params,
        )
