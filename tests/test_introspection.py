"""``help()`` and IPython's ``?`` show each entry point's own signature and docstring."""

import inspect
from functools import cached_property
from unittest.mock import MagicMock, patch

import pytest

from openprotein import OpenProtein
from openprotein.data import DataAPI
from openprotein.embeddings import EmbeddingsAPI
from openprotein.models import ModelsAPI

SESSION_APIS = [
    "data",
    "jobs",
    "align",
    "prompt",
    "embedding",
    "embeddings",
    "svd",
    "umap",
    "clustering",
    "predictor",
    "design",
    "fold",
    "models",
    "search",
]


def _params(target) -> list[tuple[str, inspect._ParameterKind]]:
    return [(p.name, p.kind) for p in inspect.signature(target).parameters.values()]


KW = inspect.Parameter.KEYWORD_ONLY
POS = inspect.Parameter.POSITIONAL_OR_KEYWORD


@pytest.mark.parametrize(
    ("name", "expected"),
    [
        ("SVD", [("n_components", POS), ("seed", POS), ("id", KW)]),
        (
            "UMAP",
            [
                ("n_components", POS),
                ("n_neighbors", POS),
                ("min_dist", POS),
                ("id", KW),
            ],
        ),
        (
            "GP",
            [
                ("kernel", POS),
                ("period", POS),
                ("alpha", POS),
                ("name", POS),
                ("description", POS),
                ("id", KW),
            ],
        ),
    ],
)
def test_estimators_report_their_hyperparameters_and_id(name, expected):
    estimator = getattr(ModelsAPI(MagicMock()), name)
    assert _params(estimator) == expected
    assert inspect.signature(estimator).parameters["id"].annotation == str | None


@pytest.mark.parametrize("name", ["Assay", "MSA", "Prompt"])
def test_stored_data_classes_report_a_keyword_id(name):
    cls = getattr(DataAPI(MagicMock()), name)
    assert _params(cls) == [("id", KW)]
    assert inspect.signature(cls).parameters["id"].annotation is str


@pytest.mark.parametrize("name", SESSION_APIS)
def test_session_apis_are_cached_properties(name):
    assert isinstance(vars(OpenProtein)[name], cached_property)


@pytest.mark.parametrize("name", ["Assay", "MSA", "Prompt"])
def test_data_classes_are_cached_properties(name):
    assert isinstance(vars(DataAPI)[name], cached_property)


def test_model_handles_are_cached_properties():
    assert isinstance(vars(ModelsAPI)["esm2"], cached_property)
    assert isinstance(vars(ModelsAPI)["esm2_t33_650M_UR50D"], cached_property)


def test_embeddings_is_the_embedding_api():
    session = OpenProtein.__new__(OpenProtein)
    assert session.embeddings is session.embedding


def test_session_data_has_no_length():
    with pytest.raises(TypeError):
        len(DataAPI(MagicMock()))  # ty: ignore[invalid-argument-type]


def test_embedding_getdoc_reads_no_models():
    api = EmbeddingsAPI(MagicMock())
    with patch.object(EmbeddingsAPI, "list_models") as list_models:
        assert getattr(api, "getdoc", None) is None
    list_models.assert_not_called()
