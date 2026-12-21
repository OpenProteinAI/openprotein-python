"""Test the schemas for the design domain."""

import pytest

from openprotein.design.schemas import (
    Criteria,
    Criterion,
    CriterionType,
    DesignAlgorithm,
    DesignConstraint,
    ModelCriterion,
    NMutationCriterion,
    ScorerCriterion,
    n_mutations,
)


def test_model_criterion_operators():
    mc = ModelCriterion(model_id="m1", measurement_name="p1")

    # Test weighting
    mc = mc * 2.0
    assert mc.criterion.weight == 2.0
    mc = 3.0 * mc
    assert mc.criterion.weight == 3.0

    # Test comparisons
    mc_lt = mc < 5.0
    assert mc_lt.criterion.target == 5.0
    assert mc_lt.criterion.direction == ModelCriterion.Criterion.DirectionEnum.lt

    mc_gt = mc > 10.0
    assert mc_gt.criterion.target == 10.0
    assert mc_gt.criterion.direction == ModelCriterion.Criterion.DirectionEnum.gt

    mc_eq = mc == 15.0
    assert mc_eq.criterion.target == 15.0
    assert mc_eq.criterion.direction == ModelCriterion.Criterion.DirectionEnum.eq


def test_criterion_and_operator():
    mc1 = ModelCriterion(model_id="m1", measurement_name="p1") > 1
    mc2 = ModelCriterion(model_id="m2", measurement_name="p2") < 2

    combined = mc1 & mc2
    assert isinstance(combined, Criterion)
    assert len(combined.root) == 2


def test_criterion_and_mixes_types_in_one_group():
    mc = ModelCriterion(model_id="m1", measurement_name="p1") > 1
    sc = (
        ScorerCriterion(
            model_id="poet-2",
            method_path="batch/loglikelihood",
            output_name="loglikelihood",
        )
        > 0.0
    )

    combined = sc & mc & n_mutations()
    assert isinstance(combined, Criterion)
    assert [c.criterion_type for c in combined.root] == [
        CriterionType.scorer,
        CriterionType.model,
        CriterionType.n_mutations,
    ]


def test_criterion_and_criterion_mixes_types():
    mc = ModelCriterion(model_id="m1", measurement_name="p1") > 1
    sc = (
        ScorerCriterion(
            model_id="proteinmpnn",
            method_path="batch/loglikelihood",
            output_name="loglikelihood",
        )
        < 2.0
    )

    combined = (mc & n_mutations()) & Criterion([sc])
    assert len(combined.root) == 3


def test_scorer_criterion_operators():
    sc = ScorerCriterion(
        model_id="poet-2",
        method_path="batch/loglikelihood",
        output_name="loglikelihood",
    )
    assert sc.criterion_type == CriterionType.scorer

    sc = sc * 2.0
    assert sc.criterion is not None and sc.criterion.weight == 2.0
    sc = 3.0 * sc
    assert sc.criterion.weight == 3.0

    sc_lt = sc < 5.0
    assert sc_lt.criterion.target == 5.0
    assert sc_lt.criterion.direction == ModelCriterion.Criterion.DirectionEnum.lt

    sc_gt = sc > 10.0
    assert sc_gt.criterion.target == 10.0
    assert sc_gt.criterion.direction == ModelCriterion.Criterion.DirectionEnum.gt

    sc_eq = sc == 15.0
    assert sc_eq.criterion.target == 15.0
    assert sc_eq.criterion.direction == ModelCriterion.Criterion.DirectionEnum.eq


def test_scorer_criterion_serializes_like_model_criterion():
    sc = (
        ScorerCriterion(
            model_id="poet-2",
            method_path="batch/loglikelihood",
            output_name="loglikelihood",
            method_args={"prompt_id": "p1"},
        )
        > 0.5
    ) * 2.0

    assert sc.model_dump() == {
        "criterion_type": CriterionType.scorer,
        "model_id": "poet-2",
        "method_path": "batch/loglikelihood",
        "output_name": "loglikelihood",
        "criterion": {
            "weight": 2.0,
            "direction": ModelCriterion.Criterion.DirectionEnum.gt,
            "target": 0.5,
        },
        "method_args": {"prompt_id": "p1"},
    }


def test_scorer_criterion_requires_direction_and_target():
    sc = ScorerCriterion(
        model_id="poet-2",
        method_path="batch/loglikelihood",
        output_name="loglikelihood",
    )
    with pytest.raises(ValueError, match="direction and target"):
        sc.model_dump()


def test_criterion_parses_scorer_subcriterion():
    payload = [
        {
            "criterion_type": "scorer",
            "model_id": "poet-2",
            "method_path": "batch/loglikelihood",
            "output_name": "loglikelihood",
            "criterion": {"weight": 1.0, "direction": ">", "target": 0.0},
            "method_args": {},
        }
    ]
    criterion = Criterion.model_validate(payload)
    assert isinstance(criterion.root[0], ScorerCriterion)


def test_scorer_criterion_or_builds_criteria():
    sc = (
        ScorerCriterion(
            model_id="poet-2",
            method_path="batch/loglikelihood",
            output_name="loglikelihood",
        )
        > 0.0
    )
    mc = ModelCriterion(model_id="m1", measurement_name="p1") > 1

    combined = sc | mc
    assert isinstance(combined, Criteria)
    assert len(combined.root) == 2


def test_design_algorithm_has_mcmc():
    assert DesignAlgorithm.mcmc.value == "mcmc"


def test_criteria_or_operator():
    c1 = ModelCriterion(model_id="m1", measurement_name="p1") > 1
    c2 = ModelCriterion(model_id="m2", measurement_name="p2") < 2
    c3 = NMutationCriterion()

    combined = c1 | c2 | c3
    assert isinstance(combined, Criteria)
    assert len(combined.root) == 3
    assert all(isinstance(c, Criterion) for c in combined.root)


def test_design_constraint():
    sequence = "ACGT"
    dc = DesignConstraint(sequence)

    # Test initialization
    assert dc.as_dict() == {1: ["A"], 2: ["C"], 3: ["G"], 4: ["T"]}

    # Test allow
    dc.allow(amino_acids="V", positions=1)
    dc.allow(amino_acids=["I", "L"], positions=[2, 3])
    # Sort the lists for comparison to handle set ordering
    result_allow = {k: sorted(v) for k, v in dc.as_dict().items()}
    assert result_allow == {
        1: sorted(["A", "V"]),
        2: sorted(["C", "I", "L"]),
        3: sorted(["G", "I", "L"]),
        4: ["T"],
    }

    # Test remove
    dc.remove(amino_acids="A", positions=1)
    dc.remove(amino_acids=["L"], positions=[2, 3])
    result_remove = {k: sorted(v) for k, v in dc.as_dict().items()}
    assert result_remove == {
        1: ["V"],
        2: sorted(["C", "I"]),
        3: sorted(["G", "I"]),
        4: ["T"],
    }


def test_design_constraint_multichain_omits_chain_breaks():
    """Chain-break columns are absent and ':' is never an allowed token."""
    dc = DesignConstraint("AC:GT")
    assert dc.as_dict() == {1: ["A"], 2: ["C"], 4: ["G"], 5: ["T"]}

    dc.allow(positions=[1, 4])
    dc.allow(amino_acids="V")
    result = {k: sorted(v) for k, v in dc.as_dict().items()}
    assert result == {
        1: sorted("ACGTV"),
        2: ["C", "V"],
        4: sorted("ACGTV"),
        5: ["T", "V"],
    }


def test_design_constraint_multichain_rejects_chain_break():
    dc = DesignConstraint("AC:GT")
    with pytest.raises(ValueError):
        dc.allow(amino_acids="V", positions=3)
    with pytest.raises(ValueError):
        dc.allow(amino_acids=":", positions=1)


def test_design_parses_mcmc_payload_without_assay():
    from openprotein.design.schemas import Design

    design = Design.model_validate(
        {
            "id": "design-123",
            "status": "SUCCESS",
            "progress_counter": 100,
            "created_date": "2023-01-01T00:00:00",
            "algorithm": "mcmc",
            "num_rows": 10,
            "num_steps": 10,
            "criteria": [],
            "allowed_tokens": None,
            "pop_size": 64,
            "initial_sequences": ["AAAA"],
            "max_mutations": 3,
            "temperature": 1.0,
            "final_temperature": 0.1,
            "proposals_per_step": 16,
            "seed": 7,
        }
    )
    assert design.assay_id is None
    assert design.initial_sequences == ["AAAA"]
    assert design.n_offsprings is None
    assert design.crossover_prob is None
    assert design.crossover_prob_pointwise is None
    assert design.mutation_average_mutations_per_seq is None
    assert design.max_mutations == 3
    assert design.temperature == 1.0
    assert design.final_temperature == 0.1
    assert design.proposals_per_step == 16
    assert design.seed == 7
