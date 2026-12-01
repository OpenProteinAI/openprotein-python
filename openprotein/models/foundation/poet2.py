"""PoET-2."""

from collections.abc import Sequence
from typing import TYPE_CHECKING, Any, Literal

from openprotein.common import Reduction
from openprotein.data.assaydataset import AssayDataset
from openprotein.jobs import futures

from .. import _inputs
from ..model import _prepared, _text
from .poet import PoET

if TYPE_CHECKING:
    from openprotein.jobs.futures import GPFitFuture, SVDFitFuture, UMAPFitFuture

__all__ = ["PoET2"]

_Decoder = Literal["mlm", "clm"]


class PoET2(PoET):
    """PoET-2, a multi-modal protein language model conditioned on a protein family.

    Like PoET, every verb takes ``prompt``. Verbs other than ``indel`` also
    take ``query``, a sequence, ``Protein``, ``Complex``, ``Query`` or query id,
    sent as ``query_id``, which conditions on a protein's sequence or
    structure. Its checkpoint is ``poet-2``.
    """

    _default_id = "poet-2"

    def embed(
        self,
        sequences: list[str] | list[bytes] | AssayDataset,
        reduction: Reduction | None = None,
        prompt: Any = None,
        query: Any = None,
        *,
        decoder_type: _Decoder | None = None,
        use_query_structure_in_decoder: bool = True,
        **params: Any,
    ) -> futures.EmbeddingFuture:
        """Embed sequences or an assay's (``batch/embeddings``).

        Parameters
        ----------
        sequences : list of str or bytes or AssayDataset
            Sequences to embed, or an assay whose sequences are embedded.
        reduction : {"MEAN", "SUM"} or None
            Pool each sequence's embedding over its residues. ``None`` keeps
            one row per residue. A GP or UMAP fit on the embeddings needs a pooled
            reduction.
        prompt : Prompt or str, optional
            The prompt to condition on, or its id.
        query : str, Protein, Complex or Query, optional
            A protein whose sequence or structure to condition on, or its id.
        decoder_type : {"mlm", "clm"} or None
            Decoder to read out. ``None`` reads the MLM decoder.
        use_query_structure_in_decoder : bool
            Give the decoder the query's structure alongside each sequence.
            Ignored without a query.
        **params
            Other params of the model's ``batch/embeddings`` method, sent as
            given.

        Returns
        -------
        EmbeddingFuture
            Future for the submitted embeddings.
        """
        sequences = _prepared(sequences)
        return super().embed(
            sequences,
            reduction=reduction,
            **self._conditioned(
                {
                    "decoder_type": decoder_type,
                    "use_query_structure_in_decoder": use_query_structure_in_decoder,
                    **params,
                },
                prompt,
                query,
                method=("embed", "batch/embeddings"),
            ),
        )

    def logits(
        self,
        sequences: list[str] | list[bytes],
        prompt: Any = None,
        query: Any = None,
        *,
        decoder_type: _Decoder | None = None,
        use_query_structure_in_decoder: bool = True,
        **params: Any,
    ) -> futures.LogitsFuture:
        """Per-position logits for sequences (``batch/logits``).

        Parameters
        ----------
        sequences : list of str or bytes
            Sequences to score.
        prompt : Prompt or str, optional
            The prompt to condition on, or its id.
        query : str, Protein, Complex or Query, optional
            A protein whose sequence or structure to condition on, or its id.
        decoder_type : {"mlm", "clm"} or None
            Decoder to read out. ``None`` reads the MLM decoder.
        use_query_structure_in_decoder : bool
            Give the decoder the query's structure alongside each sequence.
            Ignored without a query.
        **params
            Other params of the model's ``batch/logits`` method, sent as
            given.

        Returns
        -------
        LogitsFuture
            Per-position logits.
        """
        sequences = _prepared(sequences)
        return super().logits(
            sequences,
            **self._conditioned(
                {
                    "decoder_type": decoder_type,
                    "use_query_structure_in_decoder": use_query_structure_in_decoder,
                    **params,
                },
                prompt,
                query,
                method=("logits", "batch/logits"),
            ),
        )

    def attn(
        self,
        sequences: list[str] | list[bytes],
        prompt: Any = None,
        query: Any = None,
        *,
        decoder_type: _Decoder | None = None,
        use_query_structure_in_decoder: bool = True,
        **params: Any,
    ) -> futures.AttentionFuture:
        """Attention maps for sequences (``batch/attn``).

        Parameters
        ----------
        sequences : list of str or bytes
            Sequences to read attention from.
        prompt : Prompt or str, optional
            The prompt to condition on, or its id.
        query : str, Protein, Complex or Query, optional
            A protein whose sequence or structure to condition on, or its id.
        decoder_type : {"mlm", "clm"} or None
            Decoder to read out. ``None`` reads the MLM decoder.
        use_query_structure_in_decoder : bool
            Give the decoder the query's structure alongside each sequence.
            Ignored without a query.
        **params
            Other params of the model's ``batch/attn`` method, sent as
            given.

        Returns
        -------
        AttentionFuture
            Attention maps.
        """
        sequences = _prepared(sequences)
        return super().attn(
            sequences,
            **self._conditioned(
                {
                    "decoder_type": decoder_type,
                    "use_query_structure_in_decoder": use_query_structure_in_decoder,
                    **params,
                },
                prompt,
                query,
                method=("attn", "batch/attn"),
            ),
        )

    def score(
        self,
        sequences: list[str] | list[bytes],
        prompt: Any = None,
        query: Any = None,
        *,
        use_query_structure_in_decoder: bool = True,
        **params: Any,
    ) -> futures.LogLikelihoodFuture:
        """Log-likelihoods of sequences (``batch/loglikelihood``).

        Parameters
        ----------
        sequences : list of str or bytes
            Sequences to score.
        prompt : Prompt or str, optional
            The prompt to condition on, or its id.
        query : str, Protein, Complex or Query, optional
            A protein whose sequence or structure to condition on, or its id.
        use_query_structure_in_decoder : bool
            Give the decoder the query's structure alongside each sequence.
            Ignored without a query.
        **params
            Other params of the model's ``batch/loglikelihood`` method, sent as
            given.

        Returns
        -------
        LogLikelihoodFuture
            Log-likelihood of each sequence.
        """
        sequences = _prepared(sequences)
        return super().score(
            sequences,
            **self._conditioned(
                {
                    "use_query_structure_in_decoder": use_query_structure_in_decoder,
                    **params,
                },
                prompt,
                query,
                method=("score", "batch/loglikelihood"),
            ),
        )

    def single_site(
        self,
        base_sequence: str | bytes,
        prompt: Any = None,
        query: Any = None,
        *,
        use_query_structure_in_decoder: bool = True,
        include_gaps: bool = False,
        **params: Any,
    ) -> futures.SingleSiteScoreFuture:
        """Score every single-site mutant of ``base_sequence`` (``single-site/scores``).

        Parameters
        ----------
        base_sequence : str or bytes
            The sequence to mutate.
        prompt : Prompt or str, optional
            The prompt to condition on, or its id.
        query : str, Protein, Complex or Query, optional
            A protein whose sequence or structure to condition on, or its id.
        use_query_structure_in_decoder : bool
            Give the decoder the query's structure alongside each sequence.
            Ignored without a query.
        include_gaps : bool
            Include gap substitutions, and scan gap positions.
        **params
            Other params of the model's ``single-site/scores`` method, sent as
            given.

        Returns
        -------
        SingleSiteScoreFuture
            Scores of every single-site mutant.
        """
        base_sequence = _text(base_sequence, "base_sequence")
        return super().single_site(
            base_sequence,
            **self._conditioned(
                {
                    "use_query_structure_in_decoder": use_query_structure_in_decoder,
                    "include_gaps": include_gaps,
                    **params,
                },
                prompt,
                query,
                method=("single_site", "single-site/*"),
            ),
        )

    def generate(
        self,
        prompt: Any = None,
        query: Any = None,
        design: Any = None,
        *,
        num_samples: int = 100,
        temperature: float = 1.0,
        top_k: int = 20,
        top_p: float = 1.0,
        max_length: int = 1000,
        random_seed: int | None = None,
        use_query_structure_in_decoder: bool = True,
        ensemble_weights: Sequence[float] | None = None,
        ensemble_method: Literal["arithmetic", "geometric"] | None = None,
        **params: Any,
    ) -> futures.SequenceGenerationFuture:
        """Sample sequences (``generate/sequences``).

        Parameters
        ----------
        prompt : Prompt or str, optional
            The prompt to condition on, or its id.
        query : str, Protein, Complex, Query, or list of these, optional
            Proteins whose sequence or structure to condition on, or their ids.
        design : Future or str, optional
            An RFdiffusion or BoltzGen job or its id, in any state, in place of
            ``query``: its designed structures are the queries, and the job runs
            once the design has finished.
        num_samples : int
            Sequences to sample, at least 1.
        temperature : float
            Sampling temperature, from 1e-6 to 1e6.
        top_k : int
            Sample from the ``top_k`` likeliest tokens. 0 samples from all.
        top_p : float
            Sample from the smallest set of tokens with total probability
            ``top_p``, from 0 to 1. 1 samples from all.
        max_length : int
            Most residues in a sample, from 1 to 16000. A query's length
            takes its place.
        random_seed : int or None
            Random seed, from 0 to 2**32 - 1. Sample ``i`` draws with
            ``(seed + i) mod 2**32``. ``None`` draws a fresh one.
        use_query_structure_in_decoder : bool
            Give the decoder the query's structure alongside each sequence.
            Ignored without a query.
        ensemble_weights : sequence of float or None
            Weight of each prompt replicate's likelihood when sampling.
        ensemble_method : {"arithmetic", "geometric"} or None
            How replicate likelihoods combine. ``None`` is arithmetic.
        **params
            Other params of the model's ``generate/sequences`` method, sent as
            given.

        Returns
        -------
        SequenceGenerationFuture
            The sampled sequences.
        """
        params = {
            "num_samples": num_samples,
            "temperature": temperature,
            "top_k": top_k,
            "top_p": top_p,
            "max_length": max_length,
            "random_seed": random_seed,
            "use_query_structure_in_decoder": use_query_structure_in_decoder,
            "ensemble_weights": ensemble_weights,
            "ensemble_method": ensemble_method,
            **params,
        }
        _inputs.check_inputs(params, prompt=prompt, query=query, design=design)
        _inputs.check_one_structure_source(params, query, design)
        self._method("generate", "generate/*")
        many = _inputs.takes_list(self._params_schema("generate/sequences"), "query_id")
        params = dict(params)
        _inputs.with_param(params, "prompt_id", _inputs.prompt_id(prompt), "prompt")
        _inputs.with_param(
            params,
            "query_id",
            _inputs.query_ids(self.session, query, many=many),
            "query",
        )
        _inputs.with_param(params, "design_id", _inputs.design_id(design), "design")
        return super().generate(**params)

    def fit_svd(
        self,
        sequences: list[str] | list[bytes] | None = None,
        assay: Any = None,
        n_components: int | None = None,
        reduction: Reduction | None = None,
        prompt: Any = None,
        query: Any = None,
        **params: Any,
    ) -> "SVDFitFuture":
        """Fit an SVD on this model's embeddings of ``sequences`` or an assay's."""
        _inputs.check_fit_source(sequences, assay)
        sequences = _prepared(sequences)
        return super().fit_svd(
            sequences,
            assay,
            n_components=n_components,
            reduction=reduction,
            **self._conditioned(params, prompt, query, assay),
        )

    def fit_umap(
        self,
        sequences: list[str] | list[bytes] | None = None,
        assay: Any = None,
        n_components: int | None = None,
        reduction: Reduction = "MEAN",
        n_neighbors: int | None = None,
        min_dist: float | None = None,
        prompt: Any = None,
        query: Any = None,
        **params: Any,
    ) -> "UMAPFitFuture":
        """Fit a UMAP on this model's embeddings of ``sequences`` or an assay's."""
        _inputs.check_fit_source(sequences, assay)
        sequences = _prepared(sequences)
        return super().fit_umap(
            sequences,
            assay,
            n_components=n_components,
            reduction=reduction,
            n_neighbors=n_neighbors,
            min_dist=min_dist,
            **self._conditioned(params, prompt, query, assay),
        )

    def fit_gp(
        self,
        assay: Any,
        properties: list[str],
        reduction: Reduction,
        name: str | None = None,
        description: str | None = None,
        kernel: str = "rbf",
        period: float | None = None,
        alpha: float | None = None,
        prompt: Any = None,
        query: Any = None,
        **params: Any,
    ) -> "GPFitFuture":
        """Train a Gaussian process on an assay's properties, featurized by this model."""
        return super().fit_gp(
            assay,
            properties,
            reduction,
            name=name,
            description=description,
            kernel=kernel,
            period=period,
            alpha=alpha,
            **self._conditioned(params, prompt, query, assay),
        )
