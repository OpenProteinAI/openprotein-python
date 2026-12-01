"""ProteinMPNN."""

from collections.abc import Mapping, Sequence
from typing import Any, Literal

from openprotein.common import Reduction
from openprotein.data.assaydataset import AssayDataset
from openprotein.jobs import futures

from ..model import _prepared
from ._inverse_folding import _InverseFoldingModel, _renamed

__all__ = ["ProteinMPNN"]

_Weights = Literal["v_48_002", "v_48_010", "v_48_020", "v_48_030"]


class ProteinMPNN(_InverseFoldingModel):
    """ProteinMPNN, a message-passing inverse-folding model.

    It scores, embeds and designs sequences for a fixed backbone. Its
    checkpoints are ``proteinmpnn``, the default, and ``solublempnn``, trained
    on soluble proteins.
    """

    _default_id = "proteinmpnn"

    def embed(
        self,
        sequences: list[str] | list[bytes] | AssayDataset,
        query: Any = None,
        reduction: Reduction | None = None,
        *,
        model_name: _Weights = "v_48_020",
        ca_only: bool = False,
        soluble_model: bool = False,
        **params: Any,
    ) -> futures.EmbeddingFuture:
        """Embed sequences or an assay's on the query's backbone
        (``batch/embeddings``).

        Parameters
        ----------
        sequences : list of str or bytes or AssayDataset
            Sequences to embed, or an assay whose sequences are embedded.
        query : Protein, Complex, Query or str
            The structure to condition on, or its id.
        reduction : {"MEAN", "SUM"} or None
            Pool each sequence's embedding over its residues. ``None`` keeps
            one row per residue. A GP or UMAP fit on the embeddings needs a pooled
            reduction.
        model_name : {"v_48_002", "v_48_010", "v_48_020", "v_48_030"}
            Weights version, named by its training noise level.
        ca_only : bool
            Use the CA-only model.
        soluble_model : bool
            Use the soluble model. Always on for ``solublempnn``.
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
            **self._on_structure(
                {
                    "model_name": model_name,
                    "ca_only": ca_only,
                    "soluble_model": soluble_model,
                    **params,
                },
                query,
                method=("embed", "batch/embeddings"),
            ),
        )

    def score(
        self,
        sequences: list[str] | list[bytes],
        query: Any = None,
        *,
        decoding_orders: int = 1,
        random_seed: int = 1,
        model_name: _Weights = "v_48_020",
        ca_only: bool = False,
        soluble_model: bool = False,
        **params: Any,
    ) -> futures.LogLikelihoodFuture:
        """Log-likelihoods of sequences on the query's backbone
        (``batch/loglikelihood``).

        Parameters
        ----------
        sequences : list of str or bytes
            Sequences to score.
        query : Protein, Complex, Query or str
            The structure to condition on, or its id.
        decoding_orders : int
            Random decoding orders to average each score over, from 1 to 10.
        random_seed : int
            Random seed picking the decoding orders, from 1 to 2**32.
        model_name : {"v_48_002", "v_48_010", "v_48_020", "v_48_030"}
            Weights version, named by its training noise level.
        ca_only : bool
            Use the CA-only model.
        soluble_model : bool
            Use the soluble model. Always on for ``solublempnn``.
        **params
            Other params of the model's ``batch/loglikelihood`` method, sent as
            given.

        Returns
        -------
        LogLikelihoodFuture
            One log-likelihood per sequence.
        """
        return super().score(
            sequences,
            query,
            decoding_orders=decoding_orders,
            random_seed=random_seed,
            model_name=model_name,
            ca_only=ca_only,
            soluble_model=soluble_model,
            **params,
        )

    def single_site(
        self,
        base_sequence: str | bytes | None = None,
        query: Any = None,
        *,
        decoding_orders: int = 1,
        random_seed: int = 1,
        model_name: _Weights = "v_48_020",
        ca_only: bool = False,
        soluble_model: bool = False,
        **params: Any,
    ) -> futures.SingleSiteScoreFuture:
        """Score every single-site mutant of ``base_sequence`` on the query's
        backbone (``single-site/scores``).

        .. deprecated:: 0.18.0
            ``sequence=`` is removed in 0.19.0; pass ``base_sequence``.

        Parameters
        ----------
        base_sequence : str or bytes
            The sequence to mutate.
        query : Protein, Complex, Query or str
            The structure to condition on, or its id.
        decoding_orders : int
            Random decoding orders to average each score over, from 1 to 10.
        random_seed : int
            Random seed picking the decoding orders, from 1 to 2**32.
        model_name : {"v_48_002", "v_48_010", "v_48_020", "v_48_030"}
            Weights version, named by its training noise level.
        ca_only : bool
            Use the CA-only model.
        soluble_model : bool
            Use the soluble model. Always on for ``solublempnn``.
        **params
            Other params of the model's ``single-site/scores`` method, sent as
            given.

        Returns
        -------
        SingleSiteScoreFuture
            Scores of every single-site mutant.
        """
        if base_sequence is not None:
            params["base_sequence"] = base_sequence
        _renamed(params, "single_site", "sequence", "base_sequence")
        base_sequence = params.pop("base_sequence", None)
        return super().single_site(
            base_sequence,
            query,
            decoding_orders=decoding_orders,
            random_seed=random_seed,
            model_name=model_name,
            ca_only=ca_only,
            soluble_model=soluble_model,
            **params,
        )

    def generate(
        self,
        query: Any = None,
        design: Any = None,
        *,
        num_samples: int = 100,
        temperature: float = 0.1,
        random_seed: int | None = None,
        model_name: _Weights = "v_48_020",
        ca_only: bool = False,
        soluble_model: bool = False,
        chains_to_design: Sequence[str] | None = None,
        fixed_positions: Sequence[Sequence[int]] | None = None,
        tie_positions: Sequence[Sequence[int]] | None = None,
        omit_aas_global: Sequence[str] | None = None,
        omit_aas_per_chain_position: Mapping[str, Sequence[tuple[Sequence[int], str]]]
        | None = None,
        aa_bias_global: Mapping[str, float] | None = None,
        aa_bias_per_position: Mapping[str, Sequence[Sequence[float]]] | None = None,
        backbone_noise: float | None = None,
        pssm: Mapping[str, Mapping[str, Sequence[float]]] | None = None,
        pssm_multi: float = 0.0,
        pssm_threshold: float = 0.0,
        pssm_bias: bool = False,
        pssm_log_odds: bool = False,
        **params: Any,
    ) -> futures.SequenceGenerationFuture:
        """Design sequences for the query's backbone (``generate/sequences``).

        .. deprecated:: 0.18.0
            ``seed=`` is removed in 0.19.0; pass ``random_seed``.

        Parameters
        ----------
        query : Protein, Complex, Query, str, or list of these, optional
            Structures to design for, or their ids.
        design : Future or str, optional
            An RFdiffusion or BoltzGen job or its id, in any state, in place of
            ``query``: its designed structures are the queries, and the job runs
            once the design has finished.
        num_samples : int
            Sequences per query, from 1 to 1000.
        temperature : float
            Sampling temperature, from 1e-6 to 1e6. Low favours recovery,
            high favours diversity.
        random_seed : int or None
            Random seed, from 0 to 2**32. The sample at overall position ``p``
            draws with ``seed + p``. ``None`` draws a fresh one.
        model_name : {"v_48_002", "v_48_010", "v_48_020", "v_48_030"}
            Weights version, named by its training noise level.
        ca_only : bool
            Use the CA-only model.
        soluble_model : bool
            Use the soluble model. Always on for ``solublempnn``.
        chains_to_design : sequence of str or None
            Chains to redesign. Other chains are kept fixed.
        fixed_positions : sequence of sequence of int, or None
            Positions to hold fixed, one list per designed chain.
        tie_positions : sequence of sequence of int, or None
            Positions tied to one residue, one list per designed chain.
        omit_aas_global : sequence of str or None
            Amino acids to exclude from every position.
        omit_aas_per_chain_position : dict or None
            Per chain, ``[positions, amino acids]`` pairs excluding those
            amino acids at those positions.
        aa_bias_global : dict of str to float, or None
            Logit bias per amino acid, at every position.
        aa_bias_per_position : dict or None
            Per chain, one 21-element logit bias row per residue.
        backbone_noise : float or None
            Gaussian noise in Angstrom added to backbone atoms, from 0 to 10.
        pssm : dict or None
            Per chain, ``pssm_coef``, ``pssm_bias`` and ``pssm_log_odds``
            arrays over its residues.
        pssm_multi : float
            Weight of the PSSM against the model's own distribution, from 0
            to 1.
        pssm_threshold : float
            Log-odds cutoff restricting the allowed residues.
        pssm_bias : bool
            Apply the PSSM bias.
        pssm_log_odds : bool
            Apply the PSSM log-odds mask.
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
            query,
            design,
            num_samples=num_samples,
            temperature=temperature,
            model_name=model_name,
            ca_only=ca_only,
            soluble_model=soluble_model,
            chains_to_design=chains_to_design,
            fixed_positions=fixed_positions,
            tie_positions=tie_positions,
            omit_aas_global=omit_aas_global,
            omit_aas_per_chain_position=omit_aas_per_chain_position,
            aa_bias_global=aa_bias_global,
            aa_bias_per_position=aa_bias_per_position,
            backbone_noise=backbone_noise,
            pssm=pssm,
            pssm_multi=pssm_multi,
            pssm_threshold=pssm_threshold,
            pssm_bias=pssm_bias,
            pssm_log_odds=pssm_log_odds,
            **params,
        )


class _SolubleMPNN(ProteinMPNN):
    _default_id = "solublempnn"
