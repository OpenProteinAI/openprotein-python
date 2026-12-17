"""SearchAPI interface for the platform's domain-specific search tools."""

from openprotein.base import APISession
from openprotein.jobs import Job

from . import api
from .future import MSASearchFuture
from .schemas import MsaMode, PairMode

__all__ = ["MMseqs2API", "SearchAPI"]


class MMseqs2API:
    """MMseqs2 homology search: ``expand_msa`` builds an MSA from the query's hits."""

    def __init__(self, session: APISession):
        self.session = session

    def expand_msa(
        self,
        query: str,
        msa_mode: MsaMode | None = None,
        pair_mode: PairMode | None = None,
    ) -> MSASearchFuture:
        """
        Construct an MSA via MMseqs2 homology search with the query sequence.

        Parameters
        ----------
        query : str
            Query sequence to search. `:`-separated for a complex.
        msa_mode : MsaMode, optional
            Databases used to build the MSA. Leave unset to use the search's
            own default.
        pair_mode : PairMode, optional
            Cross-chain pairing strategy for a complex query; has no effect
            on a single-chain query. Leave unset to use the search's own
            default.

        Returns
        -------
        MSASearchFuture
            A handle on the search job. ``wait()`` returns the search's
            ``session.data.MSA`` handle once the search finishes.

        Raises
        ------
        APIError
            If there is an issue with the API request.
        """
        job = api._mmseqs2_msa_post(
            self.session, query=query, msa_mode=msa_mode, pair_mode=pair_mode
        )
        return MSASearchFuture(self.session, Job.create(job))


class SearchAPI:
    """Search API interface for the platform's domain-specific search tools."""

    _mmseqs2 = None

    def __init__(self, session: APISession):
        self.session = session

    @property
    def mmseqs2(self) -> MMseqs2API:
        """MMseqs2 homology search: ``expand_msa`` builds an MSA from the query's hits."""
        if self._mmseqs2 is None:
            self._mmseqs2 = MMseqs2API(self.session)
        return self._mmseqs2
