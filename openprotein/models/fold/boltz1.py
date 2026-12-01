"""Boltz-1."""

from collections.abc import Mapping, Sequence
from typing import Any

from openprotein.jobs import futures

from .base import StructurePredictionModel

__all__ = ["Boltz1"]


class Boltz1(StructurePredictionModel):
    """Boltz-1, an all-atom structure prediction model.

    It predicts protein, DNA, RNA and ligand complexes. Its checkpoint is ``boltz-1``.
    """

    _default_id = "boltz-1"

    def fold(
        self,
        complexes: Any,
        *,
        num_samples: int = 1,
        num_steps: int = 200,
        num_recycles: int = 3,
        step_scale: float = 1.638,
        random_seed: int | None = None,
        constraints: Sequence[Mapping[str, Any]] | None = None,
        use_potentials: bool = False,
        allow_msa_seed_mismatch: bool = False,
        **params: Any,
    ) -> futures.StructurePredictionFuture:
        """Predict structures of complexes (``batch/structures``).

        Parameters
        ----------
        complexes : str, bytes, Protein, Complex, list of these, or MSAFuture
            Complexes to fold, one structure set per list entry.
        num_samples : int
            Structures to sample per complex, from 1 to 20.
        num_steps : int
            Diffusion sampling steps, at least 1.
        num_recycles : int
            Recycling steps, at least 1.
        step_scale : float
            Scaling factor for diffusion steps.
        random_seed : int or None
            Random seed, from 0 to 2**31 - 1. ``None`` draws a fresh one.
        constraints : sequence of dict or None
            Bond, pocket or contact constraints, such as
            ``{"bond": {"atom1": ["A", 1, "N"], "atom2": ["L", 1, "C1"]}}``.
        use_potentials : bool
            Steer sampling with inference-time potentials.
        allow_msa_seed_mismatch : bool
            Fold a protein against an MSA built for a different sequence of
            the same length, such as a point mutant against its wild-type MSA.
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
            num_samples=num_samples,
            num_steps=num_steps,
            num_recycles=num_recycles,
            step_scale=step_scale,
            random_seed=random_seed,
            constraints=constraints,
            use_potentials=use_potentials,
            allow_msa_seed_mismatch=allow_msa_seed_mismatch,
            **params,
        )
