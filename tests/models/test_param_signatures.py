"""Handle verbs name, default, document and send the params their methods take."""

import inspect
import re
from typing import Any, Literal, get_args, get_origin
from unittest.mock import MagicMock

import pytest

from openprotein.models import ModelsAPI, PoET, StructureGenerativeModel
from openprotein.models.ensemble.base import StructureEnsemblePredictionModel
from openprotein.models.foundation._inverse_folding import _InverseFoldingModel
from tests.models import support
from tests.models.support import FITTED_FAMILIES, PARAMS

QUERY = "c0ffee00-0000-4000-8000-000000000001"

#: wire params a verb takes as SDK objects, such as ``query`` for ``query_id``
INPUTS = {
    "sequences",
    "assay_id",
    "base_sequence",
    "complexes",
    "reference_structures",
    "prompt_id",
    "query_id",
    "design_id",
}
#: wire params left to ``**params``: single-valued or selecting nothing
UNEXPOSED = {
    ("PoET2", "batch/loglikelihood", "decoder_type"),
    ("PoET2", "single-site/scores", "decoder_type"),
    ("PoET2", "indel/scores", "decoder_type"),
    ("ProteinMPNN", "generate/sequences", "probabilities_output_mode"),
    ("BioEmu2", "batch/structures", "sampler"),
}
#: verb arguments that are SDK inputs rather than wire params
SDK_ARGS = {
    "self",
    "sequences",
    "base_sequence",
    "complexes",
    "inputs",
    "prompt",
    "query",
    "design",
    "sequence",
}
#: params a verb converts before sending
CONVERTED = {"templates"}
#: deprecated params a verb still reads under the card's name
DEPRECATED = {"n_samples"}
VERBS = {
    "batch/embeddings": "embed",
    "batch/logits": "logits",
    "batch/attn": "attn",
    "batch/loglikelihood": "score",
    "single-site/scores": "single_site",
    "indel/scores": "indel",
    "generate/sequences": "generate",
    "generate/structures": "generate",
    "batch/structures": "fold",
}


def _verb(handle: Any, path: str) -> str:
    if isinstance(handle, StructureEnsemblePredictionModel):
        return "sample"
    return VERBS[path]


def _cases():
    for key, method in sorted(PARAMS["methods"].items()):
        model_id, path = key.split("/", 1)
        if model_id in FITTED_FAMILIES:
            continue
        handle = ModelsAPI(MagicMock())._accessor(model_id)
        assert handle is not None, f"no handle for {model_id}"
        yield pytest.param(model_id, path, method["params"], id=f"{model_id}:{path}")


CASES = list(_cases())


def _exposed(handle: Any, path: str, schema: dict[str, Any]) -> set[str]:
    name = type(handle).__name__
    return {
        param
        for param in schema["properties"]
        if param not in INPUTS and (name, path, param) not in UNEXPOSED
    }


def _literals(annotation: Any) -> set[Any]:
    if get_origin(annotation) is Literal:
        return set(get_args(annotation))
    return set().union(*(_literals(arg) for arg in get_args(annotation)))


def _enum(prop: dict[str, Any]) -> set[Any]:
    for arm in [prop, *prop.get("anyOf", [])]:
        if "enum" in arm:
            return set(arm["enum"])
    return set()


@pytest.mark.parametrize(("model_id", "path", "schema"), CASES)
def test_a_verb_names_defaults_and_documents_its_params(model_id, path, schema):
    handle = ModelsAPI(MagicMock())._accessor(model_id)
    verb = getattr(type(handle), _verb(handle, path))
    signature = inspect.signature(verb, eval_str=True)
    named = {
        name: param
        for name, param in signature.parameters.items()
        if param.kind not in (param.VAR_KEYWORD, param.VAR_POSITIONAL)
    }
    props = schema["properties"]
    exposed = _exposed(handle, path, schema)

    assert exposed <= set(named), f"missing {sorted(exposed - set(named))}"
    extra = set(named) - SDK_ARGS - DEPRECATED - set(props)
    assert not extra, f"{model_id} {path} takes no {sorted(extra)}"
    assert {n: named[n].default for n in exposed} == {
        n: props[n].get("default") for n in exposed
    }
    assert {n: _literals(named[n].annotation) for n in exposed if _enum(props[n])} == {
        n: _enum(props[n]) for n in exposed if _enum(props[n])
    }
    doc = inspect.cleandoc(verb.__doc__ or "")
    section = doc.partition("Parameters\n----------")[2].partition("\n\n\n")[0]
    section = re.split(
        r"^(?:Returns|Raises|Examples)\n-+", section, flags=re.MULTILINE
    )[0]
    documented = set(
        re.findall(r"^([a-z_][a-z0-9_]*)\s*:", section, flags=re.MULTILINE)
    )
    assert exposed <= documented, f"undocumented {sorted(exposed - documented)}"


def _call_inputs(handle: Any, verb: str) -> tuple[tuple[Any, ...], dict[str, Any]]:
    if verb == "fold":
        return ("MKT",), {}
    if verb == "generate":
        if isinstance(handle, PoET):
            return (), {"prompt": "prompt-1"}
        if isinstance(handle, StructureGenerativeModel):
            return (), {"query_id": QUERY}
        return (), {"query": QUERY}
    args = ("MKT",) if verb in ("single_site", "indel") else (["MKT"],)
    kwargs: dict[str, Any] = {}
    if isinstance(handle, PoET):
        kwargs["prompt"] = "prompt-1"
    if isinstance(handle, _InverseFoldingModel):
        kwargs["query"] = QUERY
    return args, kwargs


@pytest.mark.parametrize(("model_id", "path", "schema"), CASES)
def test_every_named_param_reaches_the_body(
    model_id, path, schema, models_session, monkeypatch
):
    monkeypatch.setattr(support, "check_body", lambda path, body: None)
    models = ModelsAPI(models_session.session)
    handle = models._accessor(model_id)
    if isinstance(handle, StructureEnsemblePredictionModel):
        pytest.skip("ensemble inputs are covered by the ensemble tests")
    verb = _verb(handle, path)
    args, kwargs = _call_inputs(handle, verb)
    given = {
        param: f"<{param}>" for param in _exposed(handle, path, schema) - CONVERTED
    }

    getattr(handle, verb)(*args, **kwargs, **given)

    body = models_session.submitted[1]
    assert {param: body.get(param) for param in given} == given
