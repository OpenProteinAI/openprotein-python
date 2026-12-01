"""BoltzGen."""

from typing import Any

from openprotein.jobs import futures

from .base import StructureGenerativeModel

__all__ = ["BoltzGen"]


class BoltzGen(StructureGenerativeModel):
    """BoltzGen, an all-atom model that designs binders.

    It designs protein binders against proteins, nucleic acids or small
    molecules. The query has a fixed length. Its checkpoint is ``boltzgen``.
    """

    _default_id = "boltzgen"

    def generate(
        self,
        query: Any = None,
        *,
        num_samples: int = 1,
        diffusion_batch_size: int | None = None,
        noise_scale: float | None = None,
        step_scale: float | None = None,
        random_seed: int | None = None,
        **params: Any,
    ) -> futures.StructureDesignFuture:
        """Generate structures from a design query (``generate/structures``).

        Parameters
        ----------
        query : Protein, Complex, Query or str, optional
            The design query or its id.
        num_samples : int
            Designs to generate, at least 1.
        diffusion_batch_size : int or None
            Samples diffused in parallel, at least 1. ``None`` keeps the
            model's setting.
        noise_scale : float or None
            Scaling factor for the noise schedule, in (0, 1]. ``None`` keeps
            the model's setting.
        step_scale : float or None
            Scaling factor for diffusion steps, above 0. ``None`` keeps the
            model's setting.
        random_seed : int or None
            Random seed, from 0 to 2**32. Runs are not reproducible, even
            with a seed.
        **params
            Other params of the model's ``generate/structures`` method, sent
            as given.

        Returns
        -------
        StructureDesignFuture
            The submitted structure-design job.
        """
        return super().generate(
            query,
            num_samples=num_samples,
            diffusion_batch_size=diffusion_batch_size,
            noise_scale=noise_scale,
            step_scale=step_scale,
            random_seed=random_seed,
            **params,
        )
