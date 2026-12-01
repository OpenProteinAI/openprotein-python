"""RFdiffusion."""

from typing import Any

from openprotein.jobs import futures

from .base import StructureGenerativeModel

__all__ = ["RFdiffusion"]


class RFdiffusion(StructureGenerativeModel):
    """RFdiffusion, for de novo backbones, scaffolding and binder design.

    ``Protein.from_expr(n)`` as the query designs ``n`` residues de novo. The
    query has a fixed length. Its checkpoint is ``rfdiffusion``.
    """

    _default_id = "rfdiffusion"

    def generate(
        self,
        query: Any = None,
        *,
        num_samples: int = 1,
        random_seed: int | None = None,
        **params: Any,
    ) -> futures.StructureDesignFuture:
        """Generate structures from a design query (``generate/structures``).

        Parameters
        ----------
        query : Protein, Complex, Query or str, optional
            The design query or its id. Masked positions are designed.
        num_samples : int
            Designs to generate, at least 1.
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
            query, num_samples=num_samples, random_seed=random_seed, **params
        )
