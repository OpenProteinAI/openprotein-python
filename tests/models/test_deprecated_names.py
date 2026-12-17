import importlib
import pkgutil
import subprocess
import sys

import pytest

import openprotein.models.models as models_module
from openprotein import models
from openprotein.models import ModelsAPI, fold, foundation

MOVED = [
    *(
        ("openprotein.fold", name)
        for name in (
            "AlphaFold2Model",
            "Boltz1Model",
            "Boltz1xModel",
            "Boltz2Model",
            "ESMFold2FastModel",
            "ESMFold2Model",
            "ESMFoldModel",
            "MiniFoldModel",
            "ProtenixModel",
            "ProtenixV2Model",
            "RosettaFold3Model",
        )
    ),
    *(
        ("openprotein.embeddings", name)
        for name in ("ESMModel", "OpenProteinModel", "PoET2Model", "PoETModel")
    ),
]

RENAMED = [
    ("BoltzGenModel", "BoltzGen"),
    ("ESMIF1Model", "ESMIF1"),
    ("ProteinMPNNModel", "ProteinMPNN"),
    ("RFdiffusionModel", "RFdiffusion"),
]


def _message(
    name: str,
    use: str,
    since: str = "0.18.0",
    removed_in: str = "0.19.0",
) -> str:
    return (
        f"`{name}` is deprecated since {since} and may be removed as early as {removed_in}. "
        f"Use {use}."
    )


@pytest.mark.parametrize(("module", "name"), MOVED)
def test_moved_model_names_resolve_to_their_new_module_and_warn(module, name):
    with pytest.warns(FutureWarning) as record:
        resolved = getattr(models, name)
    assert resolved is getattr(importlib.import_module(module), name)
    assert [str(w.message) for w in record] == [
        _message(f"openprotein.models.{name}", f"`{module}.{name}`")
    ]
    assert record[0].filename == __file__


@pytest.mark.parametrize(("old", "new"), RENAMED)
def test_renamed_model_names_resolve_to_the_new_name_and_warn(old, new):
    with pytest.warns(FutureWarning) as record:
        resolved = getattr(models, old)
    assert resolved is getattr(models, new)
    assert [str(w.message) for w in record] == [
        _message(f"openprotein.models.{old}", f"`openprotein.models.{new}`")
    ]


@pytest.mark.parametrize(("old", "new"), RENAMED)
def test_renamed_names_on_the_models_module_resolve_and_warn(old, new):
    with pytest.warns(FutureWarning) as record:
        resolved = getattr(models_module, old)
    assert resolved is getattr(models, new)
    assert [str(w.message) for w in record] == [
        _message(f"openprotein.models.models.{old}", f"`openprotein.models.{new}`")
    ]


def test_from_import_of_a_deprecated_name_warns():
    with pytest.warns(FutureWarning, match="openprotein.models.ESMModel"):
        from openprotein.models import ESMModel  # noqa: F401


@pytest.mark.parametrize("module", [models, models_module])
def test_unknown_names_raise_attribute_error(module):
    with pytest.raises(AttributeError):
        module.__getattr__("NotAModel")


@pytest.mark.parametrize(
    ("module", "path"),
    [(models, "openprotein.models"), (models_module, "openprotein.models.models")],
)
def test_soluble_mpnn_model_builds_a_solublempnn_proteinmpnn(
    module, path, mock_session
):
    with pytest.warns(FutureWarning) as record:
        resolved = getattr(module, "SolubleMPNNModel")
    assert [str(w.message) for w in record] == [
        _message(f"{path}.SolubleMPNNModel", "`session.models.solublempnn`")
    ]
    handle = resolved(mock_session)
    assert isinstance(handle, models.ProteinMPNN)
    assert handle.id == "solublempnn"


def test_deprecated_names_are_not_in_all():
    deprecated = (
        {name for _, name in MOVED} | {old for old, _ in RENAMED} | {"SolubleMPNNModel"}
    )
    assert deprecated.isdisjoint(models.__all__)


QUERY_UUID = "c0ffee00-0000-4000-8000-000000000001"


@pytest.mark.parametrize("model", ["esmif1", "proteinmpnn", "solublempnn"])
def test_inverse_folding_generate_takes_seed_as_random_seed(models_session, model):
    handle = getattr(ModelsAPI(models_session.session), model)
    with pytest.warns(
        FutureWarning, match=r"generate\(seed=\.\.\.\).*0\.18\.0.*0\.19\.0"
    ) as record:
        handle.generate(query=QUERY_UUID, seed=7)
    assert record[0].filename == __file__
    assert models_session.submitted[1]["random_seed"] == 7
    assert "seed" not in models_session.submitted[1]


@pytest.mark.parametrize("model", ["esmif1", "proteinmpnn"])
def test_inverse_folding_single_site_takes_sequence_as_base_sequence(
    models_session, model
):
    handle = getattr(ModelsAPI(models_session.session), model)
    with pytest.warns(FutureWarning, match=r"single_site\(sequence=\.\.\.\)") as record:
        handle.single_site(sequence="MKT", query=QUERY_UUID)
    assert record[0].filename == __file__
    assert models_session.submitted[1]["base_sequence"] == "MKT"


@pytest.mark.parametrize(
    "call",
    [
        lambda m: m.esmif1.generate(query=QUERY_UUID, seed=1, random_seed=2),
        lambda m: m.esmif1.single_site("MKT", sequence="MKT", query=QUERY_UUID),
    ],
    ids=["generate", "single_site"],
)
def test_inverse_folding_refuses_both_keyword_forms(models_session, call):
    with pytest.warns(FutureWarning), pytest.raises(TypeError, match="not both"):
        call(ModelsAPI(models_session.session))
    models_session.session.post.assert_not_called()


ALIASES = [
    ("openprotein.models.folding", fold, ("base", "boltz2")),
    ("openprotein.models.foundational", foundation, ("base", "poet")),
]


def _alias_names():
    return [(old, new, name) for old, new, _ in ALIASES for name in new.__all__]


@pytest.mark.parametrize(("old", "new", "name"), _alias_names())
def test_alias_names_resolve_to_the_new_package_objects_and_warn(old, new, name):
    alias = importlib.import_module(old)
    with pytest.warns(FutureWarning) as record:
        resolved = getattr(alias, name)
    assert resolved is getattr(new, name)
    assert [str(w.message) for w in record] == [
        _message(
            f"{old}.{name}",
            f"`{new.__name__}.{name}`",
            since="0.19.0",
            removed_in="0.20.0",
        )
    ]
    assert record[0].filename == __file__


@pytest.mark.parametrize(
    ("old", "new", "submodule"),
    [(old, new, sub) for old, new, subs in ALIASES for sub in subs],
)
def test_alias_submodules_are_the_new_package_submodules(old, new, submodule):
    assert importlib.import_module(f"{old}.{submodule}") is importlib.import_module(
        f"{new.__name__}.{submodule}"
    )


@pytest.mark.parametrize(("old", "new", "_"), ALIASES)
def test_alias_unknown_name_raises_attribute_error(old, new, _):
    alias = importlib.import_module(old)
    with pytest.raises(AttributeError, match="has no attribute 'Nope'"):
        getattr(alias, "Nope")  # noqa: B009


def _submodules(new):
    return sorted(m.name for m in pkgutil.iter_modules(new.__path__))


@pytest.mark.parametrize(
    ("old", "new", "submodule"),
    [(old, new, sub) for old, new, _ in ALIASES for sub in _submodules(new)],
)
def test_alias_submodule_attributes_are_the_new_package_submodules_and_warn(
    old, new, submodule
):
    alias = importlib.import_module(old)
    with pytest.warns(FutureWarning) as record:
        resolved = getattr(alias, submodule)
    assert resolved is getattr(new, submodule)
    assert [str(w.message) for w in record] == [
        _message(
            f"{old}.{submodule}",
            f"`{new.__name__}.{submodule}`",
            since="0.19.0",
            removed_in="0.20.0",
        )
    ]
    assert record[0].filename == __file__


@pytest.mark.parametrize(("old", "new", "_"), ALIASES)
def test_alias_star_import_binds_every_new_package_name(old, new, _):
    namespace: dict = {}
    with pytest.warns(FutureWarning):
        exec(f"from {old} import *", namespace)  # noqa: S102
    for name in new.__all__:
        assert namespace[name] is getattr(new, name)


def _run(*args: str) -> subprocess.CompletedProcess:
    return subprocess.run(
        [sys.executable, *args], capture_output=True, text=True, check=False
    )


def test_alias_is_reachable_from_the_sdk_and_warns_in_a_fresh_interpreter():
    script = (
        "import warnings\n"
        "warnings.simplefilter('always')\n"
        "import openprotein\n"
        "openprotein.models.folding.ESMFold\n"
    )
    result = _run("-c", script)
    assert result.returncode == 0, result.stderr
    assert (
        "`openprotein.models.folding.ESMFold` is deprecated since 0.19.0"
        in result.stderr
    )


@pytest.mark.parametrize(
    ("statement", "package"),
    [
        (
            "from openprotein.models.folding.boltz2 import Boltz2",
            "openprotein.models.folding",
        ),
        (
            "import openprotein.models.foundational.poet",
            "openprotein.models.foundational",
        ),
        (
            "from openprotein.models.foundational import poet",
            "openprotein.models.foundational",
        ),
    ],
)
def test_importing_an_alias_submodule_warns(statement, package):
    result = _run("-W", "error::FutureWarning", "-c", statement)
    assert result.returncode != 0
    assert f"`{package}` is deprecated since 0.19.0" in result.stderr


@pytest.mark.parametrize(
    "package", ["openprotein.models.folding", "openprotein.models.foundational"]
)
@pytest.mark.parametrize(
    "statement",
    [
        "import {package}",
        "from openprotein.models import {name}",
        "import openprotein; openprotein.models.{name}",
    ],
)
def test_alias_import_warning_points_at_the_importing_line(package, statement):
    name = package.rpartition(".")[2]
    script = (
        "import warnings\n"
        "with warnings.catch_warnings(record=True) as record:\n"
        "    warnings.simplefilter('always')\n"
        f"    {statement.format(package=package, name=name)}\n"
        f"print([w.filename for w in record if '`{package}`' in str(w.message)])"
    )
    result = _run("-c", script)
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == "['<string>']"


def test_importing_the_sdk_raises_no_future_warning_and_loads_no_alias():
    script = (
        "import sys, openprotein, openprotein.models\n"
        "aliases = ('openprotein.models.folding', 'openprotein.models.foundational')\n"
        "assert not any(name in sys.modules for name in aliases)"
    )
    subprocess.run(
        [sys.executable, "-W", "error::FutureWarning", "-c", script],
        check=True,
    )
