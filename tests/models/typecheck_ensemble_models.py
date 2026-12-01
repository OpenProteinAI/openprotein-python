from typing_extensions import assert_type

from openprotein.jobs.futures import (
    StructureDesignFuture,
    StructurePredictionFuture,
)
from openprotein.models import (
    ESM2,
    AlphaFlow,
    AlphaFlowInput,
    BioEmu,
    BioEmu2,
    BioEmu2Input,
    BioEmuInput,
    ESMFlow,
    ESMFlowInput,
    ESMFold,
    Gibbs,
    GibbsInput,
    ModelsAPI,
    StructureGenerativeModel,
)
from openprotein.molecules import Protein, Structure


def accessor_types(models: ModelsAPI) -> None:
    assert_type(models.esm2, ESM2)
    assert_type(models.esmfold, ESMFold)
    assert_type(models.bioemu_v1_1, BioEmu)
    assert_type(models.bioemu, BioEmu)
    assert_type(models.bioemu2, BioEmu2)
    assert_type(models.alphaflow, AlphaFlow)
    assert_type(models.esmflow, ESMFlow)
    assert_type(models.alphaflow_md_base_v1, AlphaFlow)
    assert_type(models.alphaflow_md_distilled_v1, AlphaFlow)
    assert_type(models.esmflow_md_base_v1, ESMFlow)
    assert_type(models.esmflow_md_distilled_v1, ESMFlow)
    assert_type(models.gibbs, Gibbs)


def input_types(
    bioemu: BioEmu,
    bioemu2: BioEmu2,
    alphaflow: AlphaFlow,
    esmflow: ESMFlow,
    gibbs: Gibbs,
) -> None:
    assert_type(bioemu.Input, type[BioEmuInput])
    assert_type(bioemu2.Input, type[BioEmu2Input])
    assert_type(alphaflow.Input, type[AlphaFlowInput])
    assert_type(esmflow.Input, type[ESMFlowInput])
    assert_type(gibbs.Input, type[GibbsInput])


def prediction_types(esmflow: ESMFlow, gibbs: Gibbs, reference: Protein) -> None:
    assert_type(
        esmflow.sample([ESMFlowInput("MKT", reference_structure=reference)]),
        StructurePredictionFuture,
    )
    assert_type(
        gibbs.sample(
            [GibbsInput(reference, prompt="5b2d8e4a-1c7f-4a3e-9d6b-2e8f0a1c3b5d")]
        ),
        StructurePredictionFuture,
    )
    assert_type(esmflow.sample([ESMFlowInput("MKT")]).get(), list[Structure])


def generative_types(model: StructureGenerativeModel) -> None:
    assert_type(model.generate(), StructureDesignFuture)
