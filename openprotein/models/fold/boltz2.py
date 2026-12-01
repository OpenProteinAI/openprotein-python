"""Boltz-2."""

from collections.abc import Mapping, Sequence
from typing import Any, Literal

from openprotein.jobs import futures
from openprotein.molecules import Complex, Protein

from .base import StructurePredictionModel

__all__ = ["Boltz2"]


_Method = Literal[
    "MD",
    "X-RAY DIFFRACTION",
    "ELECTRON MICROSCOPY",
    "SOLUTION NMR",
    "SOLID-STATE NMR",
    "NEUTRON DIFFRACTION",
    "ELECTRON CRYSTALLOGRAPHY",
    "FIBER DIFFRACTION",
    "POWDER DIFFRACTION",
    "INFRARED SPECTROSCOPY",
    "FLUORESCENCE TRANSFER",
    "EPR",
    "THEORETICAL MODEL",
    "SOLUTION SCATTERING",
    "OTHER",
    "AFDB",
    "BOLTZ-1",
]


class Boltz2(StructurePredictionModel):
    """Boltz-2, an all-atom structure and binding affinity prediction model.

    It predicts protein, DNA, RNA and ligand complexes, and ligand binding affinity. Its
    checkpoint is ``boltz-2``.
    """

    _default_id = "boltz-2"

    def fold(
        self,
        complexes: Any,
        *,
        num_samples: int = 1,
        num_steps: int = 200,
        num_recycles: int = 3,
        step_scale: float = 1.638,
        random_seed: int | None = None,
        templates: Sequence[Protein | Complex | Any] | None = None,
        constraints: Sequence[Mapping[str, Any]] | None = None,
        properties: Sequence[Mapping[str, Any]] | None = None,
        method: _Method | None = None,
        allow_msa_seed_mismatch: bool = False,
        **params: Any,
    ) -> futures.StructurePredictionFuture:
        """Predict structures of complexes, and ligand binding affinity
        (``batch/structures``).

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
        templates : sequence of Protein, Complex or Template, or None
            Structures to template the prediction on.
        constraints : sequence of dict or None
            Bond, pocket or contact constraints, such as
            ``{"pocket": {"binder": "L", "contacts": [["A", 12]]}}``.
        properties : sequence of dict or None
            Properties to predict, such as ``{"affinity": {"binder": "L"}}``
            for the binding affinity of ligand chain ``L``.
        method : str or None
            Experimental method to condition on, such as
            ``"X-RAY DIFFRACTION"``.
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
            templates=templates,
            constraints=constraints,
            properties=properties,
            method=method,
            allow_msa_seed_mismatch=allow_msa_seed_mismatch,
            **params,
        )
