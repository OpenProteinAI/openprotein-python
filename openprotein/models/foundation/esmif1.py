"""ESM-IF1."""

from typing import Any

from openprotein.jobs import futures

from ._inverse_folding import _InverseFoldingModel, _renamed

__all__ = ["ESMIF1"]


class ESMIF1(_InverseFoldingModel):
    """ESM-IF1, an inverse-folding model.

    It scores and designs sequences for a fixed backbone. Its checkpoint is
    ``esm-if1``.
    """

    _default_id = "esm-if1"

    def generate(
        self,
        query: Any = None,
        design: Any = None,
        *,
        num_samples: int = 100,
        temperature: float = 1.0,
        random_seed: int | None = None,
        **params: Any,
    ) -> futures.SequenceGenerationFuture:
        """Design sequences for the query's backbone (``generate/sequences``).

        .. deprecated:: 0.18.0
            ``seed=`` is removed in 0.19.0; pass ``random_seed``.

        Parameters
        ----------
        query : Protein, Complex, Query or str, optional
            The structure to design for, or its id.
        design : Future or str, optional
            An RFdiffusion or BoltzGen job or its id, in any state, in place of
            ``query``: its designed structures are the queries, and the job runs
            once the design has finished.
        num_samples : int
            Sequences per query, at least 1.
        temperature : float
            Sampling temperature, from 1e-6 to 1e6. Low favours recovery,
            high favours diversity.
        random_seed : int or None
            Random seed, from 0 to 2**32. Sample ``i`` draws with
            ``seed + i``. ``None`` draws a fresh one.
        **params
            Other params of the model's ``generate/sequences`` method, sent as
            given.

        Returns
        -------
        SequenceGenerationFuture
            The designed sequences.
        """
        params["random_seed"] = random_seed
        _renamed(params, "generate", "seed", "random_seed")
        return super().generate(
            query, design, num_samples=num_samples, temperature=temperature, **params
        )
