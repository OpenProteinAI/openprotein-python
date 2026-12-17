"""Requests for the platform's search tools."""

from typing import Any
from uuid import uuid4

from openprotein.base import _IDEMPOTENCY_KEY_HEADER, APISession
from openprotein.jobs import _submission

from .schemas import MsaMode, PairMode

__all__ = []


def _mmseqs2_msa_post(
    session: APISession,
    query: str,
    msa_mode: MsaMode | None = None,
    pair_mode: PairMode | None = None,
) -> dict[str, Any]:
    """
    Submit an MMseqs2 homology search that builds one MSA for one query.

    Parameters
    ----------
    session : APISession
        Session object for API communication.
    query : str
        Query sequence to search. `:`-separated for a complex.
    msa_mode : MsaMode, optional
        Databases used to build the MSA; omitted when unset so the search's own
        default applies.
    pair_mode : PairMode, optional
        Cross-chain pairing strategy for a complex query; omitted when unset so
        the search's own default applies.

    Returns
    -------
    dict
        The submitted search job. Its id is the ``msa_id``.
    """
    body: dict[str, Any] = {"query": query}
    if msa_mode is not None:
        body["msa_mode"] = MsaMode(msa_mode).value
    if pair_mode is not None:
        body["pair_mode"] = PairMode(pair_mode).value
    response = _submission.post_with_retry(
        session,
        "v1/search/mmseqs2/msa",
        json=body,
        headers={_IDEMPOTENCY_KEY_HEADER: str(uuid4())},
    )
    return response.json()
