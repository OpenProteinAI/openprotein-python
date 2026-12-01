import subprocess
import sys
import textwrap
from pathlib import Path

import gemmi
import numpy as np
import pytest

from openprotein.molecules import Complex, Structure

SHIFTS = [0.0, 0.5, 1.0]


@pytest.fixture
def xtc_file_class():
    """The XTCTrajectoryFile class of mdtraj. The test is skipped if mdtraj is missing."""
    return pytest.importorskip("mdtraj.formats").XTCTrajectoryFile


def _file_order_positions(topology: str) -> np.ndarray:
    """Returns the coordinates of the atoms of a structure file in the order of the file, which is the order of a trajectory."""
    structure = gemmi.read_structure(topology)
    atoms = [cra.atom for cra in structure[0].all()]
    return np.array([a.pos.tolist() for a in sorted(atoms, key=lambda a: a.serial)])


def _write_trajectory(xtc_file_class, path: Path, topology: str, shifts=SHIFTS) -> Path:
    """Writes an XTC file with the atoms of a structure file, moved along x by each shift in Å."""
    positions = _file_order_positions(topology)
    frames = [positions + np.array([shift, 0.0, 0.0]) for shift in shifts]
    with xtc_file_class(str(path), "w") as file:
        file.write((np.array(frames) / 10.0).astype(np.float32))
    return path


def _assert_proteins_moved(structure: Structure, topology: str, shifts=SHIFTS):
    """Checks that each model has the protein coordinates of the topology, moved by its shift."""
    reference = Structure.from_filepath(topology, verbose=False)[0]
    assert len(structure) == len(shifts)
    for index, shift in enumerate(shifts):
        model = structure[index]
        assert list(model.get_proteins()) == list(reference.get_proteins())
        for chain_id, protein in reference.get_proteins().items():
            np.testing.assert_allclose(
                model.get_protein(chain_id).coordinates,
                protein.coordinates + np.array([shift, 0.0, 0.0], np.float32),
                atol=0.01,
            )


def test_can_read_xtc_of_hemoglobin_cif(tmp_path, xtc_file_class):
    # 4 protein chains and 4 ligands
    topology = "tests/data/1A3N.cif"
    xtc = _write_trajectory(xtc_file_class, tmp_path / "md.xtc", topology)

    structure = Structure.from_xtc(xtc, topology, verbose=False)

    _assert_proteins_moved(structure, topology)
    for model in structure:
        assert list(model.get_proteins().keys()) == ["A", "B", "C", "D"]
        assert list(model.get_dnas().keys()) == []
        assert list(model.get_rnas().keys()) == []
        assert list(model.get_ligands().keys()) == ["E", "F", "G", "H"]


def test_can_read_xtc_of_protein_dna_rna_cif(tmp_path, xtc_file_class):
    topology = "tests/data/1MSW.cif"
    xtc = _write_trajectory(xtc_file_class, tmp_path / "md.xtc", topology)

    structure = Structure.from_xtc(xtc, topology, verbose=False)

    _assert_proteins_moved(structure, topology)
    for model in structure:
        assert list(model.get_proteins().keys()) == ["D"]
        assert list(model.get_dnas().keys()) == ["A", "B"]
        assert list(model.get_rnas().keys()) == ["C"]
        assert list(model.get_ligands().keys()) == []


def test_can_read_xtc_of_protein_pdb(tmp_path, xtc_file_class):
    topology = "tests/data/1GCM.pdb"
    xtc = _write_trajectory(xtc_file_class, tmp_path / "md.xtc", topology)

    structure = Structure.from_xtc(xtc, topology, verbose=False)

    _assert_proteins_moved(structure, topology)
    for model in structure:
        assert list(model.get_chains().keys()) == ["A", "B", "C"]


def test_can_read_xtc_of_pdb_with_blank_chain_id(tmp_path, xtc_file_class):
    # GROMACS leaves the chain id blank
    protein = Structure.from_filepath("tests/data/1GCM.pdb", verbose=False)[0]
    named = Structure([Complex({"A": protein.get_protein("A")})]).to_string("pdb")
    topology = tmp_path / "blank.pdb"
    topology.write_text(
        "\n".join(
            line[:21] + " " + line[22:] if line.startswith(("ATOM", "TER")) else line
            for line in named.splitlines()
        )
        + "\n"
    )
    xtc = _write_trajectory(xtc_file_class, tmp_path / "md.xtc", str(topology))

    structure = Structure.from_xtc(xtc, topology, verbose=False)

    assert len(structure) == len(SHIFTS)
    for model in structure:
        assert list(model.get_chains().keys()) == ["A"]


def test_from_xtc_names_the_structure_after_the_trajectory(tmp_path, xtc_file_class):
    topology = "tests/data/1GCM.pdb"
    xtc = _write_trajectory(xtc_file_class, tmp_path / "run_3.xtc", topology)

    assert Structure.from_xtc(xtc, topology, verbose=False).name == "run_3"


def test_from_xtc_rejects_a_trajectory_with_other_atoms_than_the_topology(
    tmp_path, xtc_file_class
):
    xtc = _write_trajectory(xtc_file_class, tmp_path / "md.xtc", "tests/data/1GCM.pdb")

    with pytest.raises(ValueError, match="atoms"):
        Structure.from_xtc(xtc, "tests/data/1A3N.cif", verbose=False)


def test_from_xtc_agrees_with_mdtraj_on_alpha_carbon_rmsd(tmp_path, xtc_file_class):
    mdtraj = pytest.importorskip("mdtraj")
    protein = Structure.from_filepath("tests/data/1GCM.pdb", verbose=False)[0]
    topology = tmp_path / "chain_a.pdb"
    topology.write_text(
        Structure([Complex({"A": protein.get_protein("A")})]).to_string("pdb")
    )
    positions = _file_order_positions(str(topology))
    frames = positions + np.random.default_rng(0).normal(
        0.0, 0.8, size=(8, *positions.shape)
    )
    xtc = tmp_path / "md.xtc"
    with xtc_file_class(str(xtc), "w") as file:
        file.write((frames / 10.0).astype(np.float32))

    structure = Structure.from_xtc(xtc, topology, verbose=False)

    trajectory = mdtraj.load(str(xtc), top=str(topology))
    alpha_carbons = trajectory.atom_slice(trajectory.topology.select("name CA"))
    for i, j in [(0, 1), (2, 7), (4, 5)]:
        expected = float(mdtraj.rmsd(alpha_carbons[j], alpha_carbons[i])[0]) * 10.0
        rmsd = (
            structure[i]
            .get_protein("A")
            .rmsd(structure[j].get_protein("A"), backbone_only="CA")
        )
        assert rmsd == pytest.approx(expected, abs=1e-3)


def test_from_xtc_without_mdtraj_names_the_extra():
    script = textwrap.dedent(
        """
        import sys
        sys.modules["mdtraj"] = None
        sys.modules["mdtraj.formats"] = None
        from openprotein.molecules import Structure
        try:
            Structure.from_xtc("missing.xtc", "missing.pdb")
        except ImportError as exc:
            assert "openprotein-python[xtc]" in str(exc), exc
        else:
            raise AssertionError("expected ImportError")
        """
    )
    subprocess.run([sys.executable, "-c", script], check=True)
