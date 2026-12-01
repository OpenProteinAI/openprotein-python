import numpy as np

import gemmi

import pytest

from openprotein.molecules import Structure, Complex, Protein, DNA, RNA, Ligand


@pytest.mark.parametrize("name", (None, "test"))
def test_serde_full_masked_structure_and_name(name: str | None):
    sequence = b"X" * 10
    structure = Structure([Complex({"A": Protein(sequence)})], name=name)
    assert structure.name == name
    assert structure[0].get_protein(chain_id="A").sequence == sequence
    new_structure = Structure.from_string(structure.to_string(), format="cif")
    # TODO: when starting with name=None, after deser, name is "model" and not None
    #       this may not be an issue... but it would be ideal for the name to stay None
    if name is not None:
        assert new_structure.name == structure.name
    assert new_structure[0].get_protein(chain_id="A").sequence == sequence


def test_serde_multiple_fully_masked_structure():
    sequence_a = b"X" * 10
    sequence_c = b"A" * 17
    structure = Structure(
        [Complex({"A": Protein(sequence_a), "C": Protein(sequence_c)})]
    )
    assert structure[0].get_protein(chain_id="A").sequence == sequence_a
    assert structure[0].get_protein(chain_id="C").sequence == sequence_c
    new_structure = Structure.from_string(structure.to_string(), format="cif")
    assert new_structure[0].get_protein(chain_id="A").sequence == sequence_a
    assert new_structure[0].get_protein(chain_id="C").sequence == sequence_c


def test_serde_multiple_complexes_with_full_masked_structure():
    sequence = b"X" * 10
    structure = Structure(
        [Complex({"A": Protein(sequence)}), Complex({"A": Protein(sequence)})]
    )
    with pytest.raises(Exception):
        _ = structure.to_string()


def test_can_serde_hemoglobin_cif():
    # tests 2 protein chains with multiplicity 2, and 1 ligand with multiplicity 4
    structure = Structure.from_filepath("tests/data/1A3N.cif")
    assert len(structure) == 1
    complex = structure[0]
    assert list(complex.get_proteins().keys()) == ["A", "B", "C", "D"]
    assert list(complex.get_dnas().keys()) == []
    assert list(complex.get_rnas().keys()) == []
    assert list(complex.get_ligands().keys()) == ["E", "F", "G", "H"]

    block = gemmi.cif.read_string(structure.to_string()).sole_block()
    gemmi_structure = gemmi.make_structure_from_block(block)
    assert len(gemmi_structure.entities) == 3

    structure = Structure.from_string(structure.to_string(), format="cif")
    assert len(structure) == 1
    complex = structure[0]
    assert list(complex.get_proteins().keys()) == ["A", "B", "C", "D"]
    assert list(complex.get_dnas().keys()) == []
    assert list(complex.get_rnas().keys()) == []
    assert list(complex.get_ligands().keys()) == ["E", "F", "G", "H"]


def test_can_serde_protein_dna_rna_cif():
    structure = Structure.from_filepath("tests/data/1MSW.cif")
    assert len(structure) == 1
    complex = structure[0]
    assert list(complex.get_proteins().keys()) == ["D"]
    assert list(complex.get_dnas().keys()) == ["A", "B"]
    assert list(complex.get_rnas().keys()) == ["C"]
    assert list(complex.get_ligands().keys()) == []

    block = gemmi.cif.read_string(structure.to_string()).sole_block()
    gemmi_structure = gemmi.make_structure_from_block(block)
    assert len(gemmi_structure.entities) == 4

    structure = Structure.from_string(structure.to_string(), format="cif")
    assert len(structure) == 1
    complex = structure[0]
    assert list(complex.get_proteins().keys()) == ["D"]
    assert list(complex.get_dnas().keys()) == ["A", "B"]
    assert list(complex.get_rnas().keys()) == ["C"]
    assert list(complex.get_ligands().keys()) == []


def test_copy():
    complex = Complex(
        chains={
            "A": Protein.from_expr(10),
            "B": DNA("ACGT"),
            "C": RNA("ACGU"),
            "D": Ligand(ccd="HEM"),
        }
    )
    structure = Structure(complexes=[complex])
    copy = structure.copy()
    assert len(copy) == len(structure)
    copy = copy[0]
    assert copy.get_chains().keys() == complex.get_chains().keys()
    # replacing chain in original complex should have no effect on copy
    old_protein_copy = complex.get_protein("A").copy()
    complex = complex.set_chain("A", Protein.from_expr(20))
    assert len(complex.get_protein("A")) != len(old_protein_copy)
    assert len(copy.get_protein("A")) == len(old_protein_copy)
    # modifying chain in original complex should have no effect on copy
    old_protein = complex.get_protein("A")
    old_protein.sequence = "A" * len(old_protein)
    assert len(complex.get_protein("A").sequence) != old_protein_copy.sequence
    assert len(copy.get_protein("A").sequence) != old_protein_copy.sequence


def test_can_serde_only_protein_pdb():
    structure = Structure.from_filepath("tests/data/1A3N.cif")
    assert len(structure) == 1
    structure[0] = Complex(structure[0].get_proteins())
    complex = structure[0]
    pdb_structure = Structure.from_string(
        structure.to_string(format="pdb"), format="pdb"
    )
    assert len(pdb_structure) == 1
    pdb_complex = pdb_structure[0]
    assert pdb_complex.get_chains().keys() == complex.get_chains().keys()
    assert pdb_complex.get_proteins().keys() == complex.get_proteins().keys()

    pdb_structure = Structure.from_filepath("tests/data/1GCM.pdb")
    assert len(pdb_structure) == 1
    pdb_complex = pdb_structure[0]
    assert list(pdb_complex.get_chains().keys()) == ["A", "B", "C"]
    assert list(pdb_complex.get_proteins().keys()) == ["A", "B", "C"]


def test_can_serde_some_but_no_all_chains_having_no_structure():
    # test 1/4 chains with structure all masked
    structure = Structure.from_filepath("tests/data/1A3N.cif")
    assert len(structure) == 1
    structure[0] = Complex(structure[0].get_proteins())
    complex = structure[0]
    _ = complex.get_protein("A").mask_structure()
    assert complex.get_protein(chain_id="A").get_structure_mask().all()
    assert not complex.get_protein(chain_id="B").get_structure_mask().all()
    assert not complex.get_protein(chain_id="C").get_structure_mask().all()
    assert not complex.get_protein(chain_id="D").get_structure_mask().all()
    new_structure = Structure.from_string(structure.to_string(), format="cif")
    assert len(new_structure) == 1
    new_complex = new_structure[0]
    assert new_complex.get_chains().keys() == complex.get_chains().keys()
    assert new_complex.get_proteins().keys() == complex.get_proteins().keys()
    for chain_id in new_complex.get_proteins().keys():
        assert (
            new_complex.get_protein(chain_id=chain_id).sequence
            == complex.get_protein(chain_id=chain_id).sequence
        )
        assert (
            new_complex.get_protein(chain_id=chain_id).get_structure_mask()
            == complex.get_protein(chain_id=chain_id).get_structure_mask()
        ).all()
    # test 2/4 chains with structure all masked
    structure = Structure.from_filepath("tests/data/1A3N.cif")
    assert len(structure) == 1
    structure[0] = Complex(structure[0].get_proteins())
    complex = structure[0]
    _ = complex.get_protein("A").mask_structure()
    _ = complex.get_protein("D").mask_structure()
    assert complex.get_protein(chain_id="A").get_structure_mask().all()
    assert not complex.get_protein(chain_id="B").get_structure_mask().all()
    assert not complex.get_protein(chain_id="C").get_structure_mask().all()
    assert complex.get_protein(chain_id="D").get_structure_mask().all()
    new_structure = Structure.from_string(structure.to_string(), format="cif")
    assert len(new_structure) == 1
    new_complex = new_structure[0]
    assert new_complex.get_chains().keys() == complex.get_chains().keys()
    assert new_complex.get_proteins().keys() == complex.get_proteins().keys()
    for chain_id in new_complex.get_proteins().keys():
        assert (
            new_complex.get_protein(chain_id=chain_id).sequence
            == complex.get_protein(chain_id=chain_id).sequence
        )
        assert (
            new_complex.get_protein(chain_id=chain_id).get_structure_mask()
            == complex.get_protein(chain_id=chain_id).get_structure_mask()
        ).all()


def test_serde_multiple_models():
    complex = Complex(Complex.from_filepath("tests/data/1A3N.cif").get_proteins())
    structure = Structure([complex.copy(), complex.copy().transform(t=np.ones(3))])
    assert (
        structure[1].get_protein(chain_id="A").coordinates
        != structure[0].get_protein(chain_id="A").coordinates
    ).all(), "coordinates of first and second complex should be different"
    new_structure = Structure.from_string(structure.to_string(), format="cif")
    assert len(new_structure) == len(structure), (
        "new structure should have same number of complexes"
    )
    assert (
        new_structure[1].get_protein(chain_id="A").coordinates
        != new_structure[0].get_protein(chain_id="A").coordinates
    ).all(), "coordinates of first and second complex should be different"
    for i in range(len(structure)):
        assert np.allclose(
            new_structure[i].get_protein(chain_id="A").coordinates,
            structure[i].get_protein(chain_id="A").coordinates,
            equal_nan=True,
        ), "new and old complex coordinates should match"

    structure[0].get_protein(chain_id="A").set_cyclic(True)
    assert structure[0].get_protein(chain_id="A").cyclic
    new_structure = Structure.from_string(structure.to_string(), format="cif")
    assert new_structure[0].get_protein(chain_id="A").cyclic

    structure[1].get_protein(chain_id="A").set_cyclic(True)
    assert structure[1].get_protein(chain_id="A").cyclic
    with pytest.raises(NotImplementedError):
        new_structure = Structure.from_string(structure.to_string(), format="cif")

    structure[1].get_protein(chain_id="A").set_cyclic(False)
    assert not structure[1].get_protein(chain_id="A").cyclic
    structure[0].get_protein(chain_id="A").set_msa(Protein.single_sequence_mode)
    assert structure[0].get_protein(chain_id="A").msa == Protein.single_sequence_mode
    new_structure = Structure.from_string(structure.to_string(), format="cif")
    assert new_structure[0].get_protein(chain_id="A").cyclic
    assert (
        new_structure[0].get_protein(chain_id="A").msa == Protein.single_sequence_mode
    )

    structure[1].get_protein(chain_id="A").set_msa(Protein.single_sequence_mode)
    assert structure[1].get_protein(chain_id="A").msa == Protein.single_sequence_mode
    with pytest.raises(NotImplementedError):
        new_structure = Structure.from_string(structure.to_string(), format="cif")

    structure[0].get_protein(chain_id="A").set_msa(None)
    assert structure[0].get_protein(chain_id="A").msa is None
    with pytest.raises(NotImplementedError):
        new_structure = Structure.from_string(structure.to_string(), format="cif")

    structure[1].get_protein(chain_id="A").set_msa(None)
    assert structure[1].get_protein(chain_id="A").msa is None
    new_structure = Structure.from_string(structure.to_string(), format="cif")
    assert structure[0].get_protein(chain_id="A").msa is None
    assert structure[1].get_protein(chain_id="A").msa is None


def hemoglobin_proteins() -> Complex:
    return Complex(Complex.from_filepath("tests/data/1A3N.cif").get_proteins())


def noisy_hemoglobin_models(n_models: int, sigma: float) -> Structure:
    rng = np.random.default_rng(0)
    models = []
    for _ in range(n_models):
        model = hemoglobin_proteins()
        for protein in model.get_proteins().values():
            noise = rng.normal(0.0, sigma, protein.coordinates.shape)
            protein._set_coordinates(protein.coordinates + noise.astype(np.float32))
        models.append(model)
    return Structure(models)


def test_rmsf_of_rigidly_moved_copies_is_zero():
    rng = np.random.default_rng(0)
    models = []
    for _ in range(3):
        rotation, _ = np.linalg.qr(rng.normal(size=(3, 3)))
        if np.linalg.det(rotation) < 0:
            rotation[:, 0] *= -1
        models.append(
            hemoglobin_proteins().transform(R=rotation, t=rng.normal(size=3) * 10)
        )
    rmsf = Structure(models).rmsf()
    assert np.allclose(rmsf[~np.isnan(rmsf)], 0.0, atol=1e-3)


def test_rmsf_matches_the_noise_of_the_models():
    sigma, n_models = 0.5, 200
    rmsf = noisy_hemoglobin_models(n_models, sigma).rmsf()
    expected = sigma * np.sqrt(3 * (1 - 1 / n_models))
    assert np.nanmean(rmsf) == pytest.approx(expected, rel=0.05)


def test_rmsf_has_a_value_for_each_residue_of_all_protein_chains():
    complex = hemoglobin_proteins()
    assert list(complex.get_proteins().keys()) == ["A", "B", "C", "D"]
    n_residues = sum(len(protein) for protein in complex.get_proteins().values())
    assert Structure([complex, complex.copy()]).rmsf().shape == (n_residues,)


def test_rmsf_is_nan_for_a_residue_without_an_alpha_carbon():
    models = [hemoglobin_proteins() for _ in range(3)]
    expected_nan = np.isnan(Structure(models).rmsf())
    # residue 5 of chain B comes after the 141 residues of chain A
    models[1].get_protein("B").mask_structure_at([5])
    position = len(models[0].get_protein("A")) + 4
    expected_nan[position] = True
    assert (np.isnan(Structure(models).rmsf()) == expected_nan).all()


def test_rmsf_is_only_supported_for_protein_chains():
    complex = Complex.from_filepath("tests/data/1A3N.cif")
    assert len(complex.get_ligands()) > 0
    with pytest.raises(AssertionError, match="non-protein"):
        Structure([complex, complex.copy()]).rmsf()


def test_rmsf_needs_two_models():
    with pytest.raises(ValueError, match="two models"):
        Structure([hemoglobin_proteins()]).rmsf()


def test_rmsf_needs_models_with_the_same_chains():
    complex = hemoglobin_proteins()
    chains_a_and_b = Complex(
        {k: v for k, v in complex.get_proteins().items() if k in "AB"}
    )
    with pytest.raises(ValueError, match="same protein chains"):
        Structure([complex, chains_a_and_b]).rmsf()


def reference_rmsf(structure: Structure, passes: int) -> np.ndarray:
    """Computes the RMSF with plain numpy, to compare with Structure.rmsf."""
    alpha_carbons = np.array(
        [
            np.concatenate(
                [p.coordinates[:, 1] for p in complex.get_proteins().values()]
            )
            for complex in (structure[i] for i in range(len(structure)))
        ],
        dtype=np.float64,
    )
    present = ~np.isnan(alpha_carbons).any(axis=(0, 2))

    def superpose(frames, target):
        target = target - target.mean(0)
        out = []
        for frame in frames:
            frame = frame - frame.mean(0)
            u, _, vt = np.linalg.svd(frame.T @ target)
            sign = np.sign(np.linalg.det(u @ vt))
            out.append(frame @ u @ np.diag([1, 1, sign]) @ vt)
        return np.array(out)

    frames = alpha_carbons[:, present]
    frames = superpose(frames, frames[0])
    for _ in range(passes):
        frames = superpose(frames, frames.mean(0))
    rmsf = np.full(present.shape, np.nan)
    rmsf[present] = np.sqrt(((frames - frames.mean(0)) ** 2).sum(-1).mean(0))
    return rmsf


@pytest.mark.parametrize("passes", [1, 2, 3])
def test_rmsf_with_several_passes_matches_plain_numpy(passes):
    structure = noisy_hemoglobin_models(10, 1.0)
    assert np.allclose(
        structure.rmsf(passes=passes),
        reference_rmsf(structure, passes),
        atol=1e-4,
        equal_nan=True,
    )


def test_rmsf_needs_at_least_one_pass():
    with pytest.raises(ValueError, match="passes"):
        noisy_hemoglobin_models(3, 1.0).rmsf(passes=0)


def test_phi_psi_matches_gemmi_dihedrals():
    protein = hemoglobin_proteins().get_protein("A")
    angles = Structure([Complex({"A": protein})]).phi_psi()[0]
    n, ca, c = (protein.coordinates[:, i].astype(np.float64) for i in range(3))

    def dihedral(*atoms):
        positions = (gemmi.Position(*atom) for atom in atoms)
        return np.degrees(gemmi.calculate_dihedral(*positions))

    compared = 0
    for i in range(1, len(protein) - 1):
        atoms = [c[i - 1], n[i], ca[i], c[i], n[i + 1]]
        if not np.isnan(atoms).any():
            assert angles[i, 0] == pytest.approx(dihedral(*atoms[:4]), abs=0.01)
            assert angles[i, 1] == pytest.approx(dihedral(*atoms[1:]), abs=0.01)
            compared += 1
    assert compared > 100


def test_phi_psi_of_hemoglobin_is_helical():
    angles = Structure([hemoglobin_proteins()]).phi_psi()[0]
    assert -80 < np.nanmedian(angles[:, 0]) < -50
    assert -60 < np.nanmedian(angles[:, 1]) < -20


def test_phi_psi_has_one_row_for_each_residue_and_no_angle_across_chains():
    complex = hemoglobin_proteins()
    lengths = [len(protein) for protein in complex.get_proteins().values()]
    angles = Structure([complex, complex.copy()]).phi_psi()
    assert angles.shape == (2, sum(lengths), 2)
    first = np.cumsum([0] + lengths[:-1])
    last = np.cumsum(lengths) - 1
    assert np.isnan(angles[:, first, 0]).all(), (
        "no phi for the first residue of a chain"
    )
    assert np.isnan(angles[:, last, 1]).all(), "no psi for the last residue of a chain"


def test_phi_psi_is_nan_where_the_next_residue_is_too_far():
    unmoved = hemoglobin_proteins()
    expected = Structure([unmoved]).phi_psi()
    moved = hemoglobin_proteins()
    protein = moved.get_protein("A")
    coordinates = protein.coordinates.copy()
    coordinates[50:, :, 0] += 10.0
    protein._set_coordinates(coordinates)
    angles = Structure([moved]).phi_psi()
    # the bond between residues 50 and 51 is the only one that is broken
    expected[0, 49, 1] = np.nan
    expected[0, 50, 0] = np.nan
    assert np.allclose(angles, expected, atol=0.01, equal_nan=True)


def test_phi_psi_is_nan_for_a_masked_residue_and_its_neighbours():
    expected = Structure([hemoglobin_proteins()]).phi_psi()
    masked = hemoglobin_proteins()
    masked.get_protein("A").mask_structure_at([21])
    angles = Structure([masked]).phi_psi()
    # residue 21 has index 20; phi of residue 22 and psi of residue 20 need its atoms
    expected[0, 20, :] = np.nan
    expected[0, 21, 0] = np.nan
    expected[0, 19, 1] = np.nan
    assert np.allclose(angles, expected, equal_nan=True)


def test_phi_psi_works_for_a_single_model():
    complex = hemoglobin_proteins()
    n_residues = sum(len(protein) for protein in complex.get_proteins().values())
    assert Structure([complex]).phi_psi().shape == (1, n_residues, 2)


def test_phi_psi_is_only_supported_for_protein_chains():
    complex = Complex.from_filepath("tests/data/1A3N.cif")
    assert len(complex.get_ligands()) > 0
    with pytest.raises(AssertionError, match="non-protein"):
        Structure([complex]).phi_psi()
