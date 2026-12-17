"""Strict public v1 MSA → prompt → PoET chain."""

from typing import Any, cast

import numpy as np
import pytest

from openprotein import OpenProtein
from openprotein.jobs import JobStatus
from tests.e2e.config import scaled_timeout

TIMEOUT = scaled_timeout(3.0)


@pytest.mark.e2e
def test_msa_prompt_poet_embed(
    session: OpenProtein,
    base_sequence: str,
    mutated_sequences,
):
    """All three public stages run as jobs."""
    sequences = mutated_sequences(
        sequence=base_sequence,
        num_sequences=8,
        mutation_rate=0.05,
    )

    search = session.search.mmseqs2.expand_msa(query=base_sequence)
    msa = session.data.MSA(id=search.id)
    prompt = msa.sample_prompt(
        replicates=1,
        seed=7,
        max_msa_sequences=20,
    )
    poet_embeddings = session.models.poet.embed(sequences, prompt_id=prompt.id)

    jobs = [prompt, poet_embeddings]
    assert len({msa.id, *(future.id for future in jobs)}) == 3

    msa_value = search.wait(timeout=TIMEOUT).num_sequences
    prompt_values = list(prompt.wait(timeout=TIMEOUT))
    poet_values = cast(list[Any], poet_embeddings.wait(timeout=TIMEOUT))

    assert msa_value
    assert len(prompt_values) == 1 and prompt_values[0]
    assert len(poet_values) == len(sequences)
    assert all(np.isfinite(value).all() for value in poet_values)
    assert all(future.status is JobStatus.SUCCESS for future in jobs)
