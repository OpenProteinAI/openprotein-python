"""Protein language models that read multichain sequences."""

from typing import Any, Literal

from openprotein.common import Reduction
from openprotein.data.assaydataset import AssayDataset
from openprotein.jobs import futures

from .base import ProteinLanguageModel

_ChainMode = Literal["linker", "independent"]
_LINKER = "GGGGSGGGGSGGGGS"


class _ChainedLanguageModel(ProteinLanguageModel):
    """A protein language model joining a sequence's ``:``-delimited chains."""

    def embed(
        self,
        sequences: list[str] | list[bytes] | AssayDataset,
        reduction: Reduction | None = None,
        *,
        chain_mode: _ChainMode = "linker",
        chain_linker: str = _LINKER,
        **params: Any,
    ) -> futures.EmbeddingFuture:
        """Embed sequences or an assay's (``batch/embeddings``).

        Parameters
        ----------
        sequences : list of str or bytes or AssayDataset
            Sequences to embed, or an assay whose sequences are embedded.
            ``:`` separates chains.
        reduction : {"MEAN", "SUM"} or None
            Pool each sequence's embedding over its residues. ``None`` keeps
            one row per residue. A GP or UMAP fit on the embeddings needs a pooled
            reduction.
        chain_mode : {"linker", "independent"}
            Join a sequence's chains with ``chain_linker``, or embed each chain
            on its own.
        chain_linker : str
            Linker joining chains when ``chain_mode`` is ``"linker"``.
        **params
            Other params of the model's ``batch/embeddings`` method, sent as
            given.

        Returns
        -------
        EmbeddingFuture
            Future for the submitted embeddings.
        """
        return super().embed(
            sequences,
            reduction=reduction,
            chain_mode=chain_mode,
            chain_linker=chain_linker,
            **params,
        )

    def logits(
        self,
        sequences: list[str] | list[bytes],
        *,
        chain_mode: _ChainMode = "linker",
        chain_linker: str = _LINKER,
        **params: Any,
    ) -> futures.LogitsFuture:
        """Per-residue logits for sequences (``batch/logits``).

        Parameters
        ----------
        sequences : list of str or bytes
            Sequences to read. ``:`` separates chains.
        chain_mode : {"linker", "independent"}
            Join a sequence's chains with ``chain_linker``, or read each chain
            on its own.
        chain_linker : str
            Linker joining chains when ``chain_mode`` is ``"linker"``.
        **params
            Other params of the model's ``batch/logits`` method, sent as given.

        Returns
        -------
        LogitsFuture
            Per-residue logits per sequence.
        """
        return super().logits(
            sequences, chain_mode=chain_mode, chain_linker=chain_linker, **params
        )

    def attn(
        self,
        sequences: list[str] | list[bytes],
        *,
        chain_mode: _ChainMode = "linker",
        chain_linker: str = _LINKER,
        **params: Any,
    ) -> futures.AttentionFuture:
        """Attention maps for sequences of up to 3072 residues (``batch/attn``).

        Parameters
        ----------
        sequences : list of str or bytes
            Sequences to read. ``:`` separates chains.
        chain_mode : {"linker", "independent"}
            Join a sequence's chains with ``chain_linker``, or read each chain
            on its own.
        chain_linker : str
            Linker joining chains when ``chain_mode`` is ``"linker"``.
        **params
            Other params of the model's ``batch/attn`` method, sent as given.

        Returns
        -------
        AttentionFuture
            Attention maps per sequence.
        """
        return super().attn(
            sequences, chain_mode=chain_mode, chain_linker=chain_linker, **params
        )
