import inspect
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from openprotein.align import MSAFuture
from openprotein.jobs.futures import StructurePredictionFuture
from openprotein.models import AlphaFlow, BioEmu, BioEmu2, ESMFlow, Gibbs, ModelsAPI
from openprotein.prompt import Prompt

MSA_ID = "3f1c2a7e-9b4d-4e2a-8c1f-0d5e6a7b8c9d"
PROMPT_ID = "5b2d8e4a-1c7f-4a3e-9d6b-2e8f0a1c3b5d"


def _example(method) -> str:
    """The method's doctest lines as one script, prompts stripped."""
    lines = (inspect.getdoc(method) or "").splitlines()
    return "\n".join(
        line.strip()[4:]
        for line in lines
        if line.strip().startswith((">>> ", "... ")) or line.strip() in (">>>", "...")
    )


@pytest.mark.parametrize(
    ("handle", "paths"),
    [
        (BioEmu, ["bioemu-v1-1"] * 2),
        (BioEmu2, ["bioemu2"] * 2),
        (AlphaFlow, ["alphaflow-md-base-v1", "alphaflow-md-distilled-v1"]),
        (ESMFlow, ["esmflow-md-base-v1", "esmflow-md-distilled-v1"]),
        (Gibbs, ["esmfold", "gibbs", "gibbs"]),
    ],
)
def test_sample_examples_submit_valid_requests(
    models_session, ensemble_reference, monkeypatch, handle, paths
):
    monkeypatch.setattr(StructurePredictionFuture, "get", lambda self, **kwargs: [])
    msa = MagicMock(spec=MSAFuture)
    msa.id = MSA_ID
    prompt = MagicMock(spec=Prompt)
    prompt.id = PROMPT_ID
    msa.sample_prompt.return_value = prompt
    sequence = ensemble_reference.sequence.decode()
    namespace = {
        "session": SimpleNamespace(models=ModelsAPI(models_session.session)),
        "msa": msa,
        "sequence": sequence,
        "sequences": [sequence, sequence[:40]],
        "reference": ensemble_reference,
        "pocket": ensemble_reference[:10],
    }
    exec(compile(_example(handle.sample), handle.__name__, "exec"), namespace)  # noqa: S102
    assert [path for path, _ in models_session.submissions] == [
        f"v1/models/{model_id}/batch/structures" for model_id in paths
    ]
