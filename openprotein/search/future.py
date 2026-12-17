"""Future for a homology search."""

from openprotein.data.msa import MSA
from openprotein.jobs.futures import Future

from .schemas import SearchJob

__all__ = ["MSASearchFuture"]


class MSASearchFuture(Future):
    """Handle on a homology search job.

    A search submits one unit, so the MSA it builds is the job's result.
    """

    job: SearchJob
    _raises_when_canceled = True

    def _get(self, verbose: bool = False, **kwargs) -> MSA:
        """The MSA stored by the search."""
        return MSA._for(self.session)(id=self.id)
