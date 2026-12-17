"""E2E tests for the search API."""

import pytest

from openprotein import OpenProtein
from tests.e2e.config import scaled_timeout
from tests.utils.sequences import random_sequence_real

E2E_TIMEOUT = scaled_timeout(1.0)


@pytest.mark.e2e
def test_e2e_mmseqs2_search_reads_back_through_the_unit_path(
    session: OpenProtein, msa_seed_sequence_length: int
):
    """
    A real MMseqs2 search, read back through the generic job/unit path and
    through its ``data.msa`` handle.
    """
    query = random_sequence_real(msa_seed_sequence_length)

    future = session.search.mmseqs2.expand_msa(query=query)
    msa = future.wait(timeout=E2E_TIMEOUT)
    assert msa.id == future.id

    resolved = session.jobs.get(msa.id)
    alignment = resolved.unit(0).get("msa")

    assert alignment.records[0].sequence.replace("-", "").upper() == query.upper()
    assert alignment.num_sequences == msa.num_sequences

    a3m = msa.download(format="a3m")
    assert query.encode() in a3m

    # The query is a window of a real protein, so the search has homologs to
    # find; a result carrying only the query means the search found nothing.
    assert alignment.num_sequences > 10, (
        f"expected homologs, got {alignment.num_sequences} records"
    )
