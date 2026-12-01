import gzip
import string
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Literal

import gemmi
import numpy as np
import numpy.typing as npt
import requests

import openprotein.utils.cif as cif_utils

from .complex import Complex
from .protein import _ATOM_TYPE_TO_IDX, Protein, _calc_rmsd_and_transform

__all__ = ["Structure"]


class Structure:
    """Represents a collection of :class:`Complex` instances."""

    def __init__(self, complexes: Sequence[Complex], name: bytes | str | None = None):
        self._complexes = list(complexes)
        self.name = name

    @property
    def name(self) -> str | None:
        return self._name

    @name.setter
    def name(self, x: bytes | str | None) -> None:
        self._name = x.decode() if isinstance(x, bytes) else x

    def get_name(self) -> str | None:
        return self._name

    def set_name(self, x: bytes | str | None) -> "Structure":
        self.name = x
        return self

    def __len__(self) -> int:
        return len(self._complexes)

    def __getitem__(self, key: int) -> Complex:
        assert isinstance(key, int)
        return self._complexes[key]

    def __setitem__(self, key: int, value: Complex) -> None:
        assert isinstance(key, int) and isinstance(value, Complex)
        self._complexes[key] = value

    def add_complex(self, complex: Complex) -> "Structure":
        self._complexes.append(complex)
        return self

    def to_string(self, format: Literal["cif", "pdb"] = "cif") -> str:
        """
        Serialize this Structure to a string. Note that format="pdb" may not serialize
        all aspects of this object, so format="cif", the default, is preferred.
        """
        if format == "cif":
            return self._make_cif_string()
        elif format == "pdb":
            return self._make_pdb_string()
        else:
            raise ValueError(format)

    @staticmethod
    def from_filepath(
        path: Path | str, use_bfactor_as_plddt: bool | None = None, verbose: bool = True
    ) -> "Structure":
        path = Path(path)
        data, format, ext = _read_structure_file(path)
        return Structure.from_string(
            filestring=data,
            format=format,
            use_bfactor_as_plddt=use_bfactor_as_plddt,
            verbose=verbose,
        ).set_name(path.name.removesuffix(ext))

    @staticmethod
    def from_string(
        filestring: bytes | str,
        format: Literal["pdb", "cif"],
        use_bfactor_as_plddt: bool | None = None,
        verbose: bool = True,
    ) -> "Structure":
        structure_block = cif_utils.StructureCIFBlock(
            filestring=filestring, format=format
        )
        return Structure(
            [
                Complex._from_structure_block(
                    structure_block=structure_block,
                    use_bfactor_as_plddt=use_bfactor_as_plddt,
                    model_idx=model_idx,
                    verbose=verbose,
                )
                # NB: if no models in structure, try to "read" first model which will
                #     try to construct a model based solely on entities
                for model_idx in range(max(len(structure_block.structure), 1))
            ],
            name=structure_block.structure.name,
        )

    @staticmethod
    def from_pdb_id(pdb_id: str, verbose: bool = True) -> "Structure":
        """
        Creates a Structure instance by downloading data from the RCSB PDB.

        This method performs an HTTP GET request to the RCSB web server to fetch
        the structure file (in CIF format) associated with the given PDB ID.

        Args:
            pdb_id (str): The 4-character PDB identifier (e.g. "1XYZ").
            verbose (bool, optional): Whether to print warnings to stdout. Defaults to
                True.

        Returns:
            Structure: A new instance containing the parsed structure data.

        Raises:
            requests.HTTPError: If the PDB ID is invalid, the server is unreachable,
                or the request returns a 404/500 status code.
        """
        url = f"https://files.rcsb.org/download/{pdb_id}.cif"
        response = requests.get(url)
        response.raise_for_status()
        return Structure.from_string(
            filestring=response.content,
            format="cif",
            use_bfactor_as_plddt=False,
            verbose=verbose,
        ).set_name(pdb_id)

    @staticmethod
    def from_xtc(
        xtc_path: Path | str,
        topology: Path | str,
        verbose: bool = True,
    ) -> "Structure":
        """
        Creates a Structure with one model per frame of an XTC trajectory.

        Reads the chains, residues and atom names from the topology file, and the
        coordinates from the trajectory. Each frame is then built with
        ``Complex._from_structure_block``.

        Requires mdtraj (``pip install openprotein-python[xtc]``).

        Parameters
        ----------
        xtc_path : Path or str
            The XTC trajectory.
        topology : Path or str
            PDB or mmCIF file, optionally gzipped. Its atoms must be in the same order
            as in the trajectory. Only the first model is used.
        verbose : bool, optional
            Whether to print warnings about the topology to stdout. Defaults to True.

        Returns
        -------
        Structure
            One :class:`Complex` per frame, with coordinates converted to Å from nm.

        Raises
        ------
        ImportError
            If mdtraj is not installed.
        ValueError
            If the topology and the trajectory have different numbers of atoms.

        Examples
        --------
        >>> structure = Structure.from_xtc("md.xtc", "md_topology.pdb")
        """
        try:
            from mdtraj.formats import XTCTrajectoryFile
        except ImportError as exc:
            raise ImportError(
                "mdtraj is not installed. Install it with openprotein-python[xtc] to read XTC files"
            ) from exc
        with XTCTrajectoryFile(str(xtc_path)) as file:
            xyz, _, _, _ = file.read()
        data, format, _ = _read_structure_file(Path(topology))
        block = cif_utils.StructureCIFBlock(filestring=data, format=format)
        if len(block.structure) == 0:
            raise ValueError(f"the topology {topology} has no atoms")
        structure = block.structure
        # PDB files from MD tools like GROMACS often have a blank chain id, which
        # Complex._from_structure_block cannot read. Give each blank chain a chain id.
        used = {chain.name for chain in structure[0]}
        if "" in used:
            free = (
                c
                for c in string.ascii_uppercase + string.ascii_lowercase
                if c not in used
            )
            for chain in structure[0]:
                if chain.name == "":
                    chain.name = next(free)
            structure.assign_subchains(force=True)
            structure.setup_entities()
            structure.assign_label_seq_id()
        atoms = [cra.atom for cra in structure[0].all()]
        if xyz.shape[1] != len(atoms):
            raise ValueError(
                f"the topology has {len(atoms)} atoms and the trajectory has {xyz.shape[1]}"
            )
        complexes: list[Complex] = []
        for frame in xyz.astype(np.float64) * 10.0:  # nm to Å
            for atom, position in zip(atoms, frame):
                atom.pos = gemmi.Position(*position)
            complexes.append(
                Complex._from_structure_block(
                    structure_block=block,
                    use_bfactor_as_plddt=False,
                    model_idx=0,
                    verbose=verbose and not complexes,
                )
            )
        return Structure(complexes, name=Path(xtc_path).name.removesuffix(".xtc"))

    def copy(self) -> "Structure":
        return Structure(
            [complex.copy() for complex in self._complexes], name=self._name
        )

    def rmsf(self, passes: int = 1) -> npt.NDArray[np.float64]:
        """
        Computes the RMSF of the alpha carbon of each residue over the models.

        Models are superposed on the first model and then on their mean, using the
        alpha carbons present in all models. For multi-chain structures, all protein
        chains are fitted together and their residues are joined in chain order.

        Parameters
        ----------
        passes : int, optional
            Number of times the models are superposed on their mean. Defaults to 1.
            The app uses 2.

        Returns
        -------
        np.ndarray
            RMSF in Å, one value per residue. A residue with no alpha
            carbon in some model has the value NaN.

        Raises
        ------
        ValueError
            If ``passes`` is less than 1, if there are fewer than two models, if the
            models differ in their protein chains or residue counts, or if fewer than
            three alpha carbons are present in every model.
        AssertionError
            If a model has a chain that is not a protein.
        """
        if passes < 1:
            raise ValueError(f"passes must be at least 1, got {passes}")
        if len(self._complexes) < 2:
            raise ValueError("rmsf needs at least two models")
        models = self._get_protein_chains("rmsf")
        alpha_carbons = np.array(
            [
                np.concatenate(
                    [
                        p.coordinates[:, _ATOM_TYPE_TO_IDX["CA"]]
                        for p in proteins.values()
                    ]
                )
                for proteins in models
            ],
            dtype=np.float64,
        )
        present = ~np.isnan(alpha_carbons).any(axis=(0, 2))
        if present.sum() < 3:
            raise ValueError("rmsf needs at least three alpha carbons in every model")
        fitted = alpha_carbons[:, present]
        reference = fitted[0]
        for _ in range(passes + 1):
            for i, model in enumerate(fitted):
                _, rotation, translation = _calc_rmsd_and_transform(reference, model)
                fitted[i] = model @ rotation.T + translation
            reference = fitted.mean(axis=0)
        rmsf = np.full(present.shape, np.nan)
        rmsf[present] = np.sqrt(((fitted - reference) ** 2).sum(axis=-1).mean(axis=0))
        return rmsf

    def phi_psi(self, max_bond: float = 2.0) -> npt.NDArray[np.float64]:
        """
        Computes the backbone phi and psi angles of each residue in every model.

        To compute the phi/psi angle, the N, CA and C atoms of the residue and the
        neighboring residue must be in the same chain, and at most max_bond Å between
        the C and the N atom. Residues of protein chains are joined in chain order.

        Parameters
        ----------
        max_bond : float
            Longest distance in Å between the C and N atoms of neighbouring residues
            that is read as a peptide bond. Defaults to 2. The app uses 2.

        Returns
        -------
        np.ndarray
            Angles in degrees, with shape (models, residues, 2). The last axis holds
            phi and psi. An angle that is not defined has the value NaN.

        Raises
        ------
        ValueError
            If the models differ in their protein chains or residue counts.
        AssertionError
            If a model has a chain that is not a protein.
        """
        models = self._get_protein_chains("phi_psi")
        n_residues = sum(len(protein) for protein in models[0].values())
        angles = np.full((len(models), n_residues, 2), np.nan)
        for i, proteins in enumerate(models):
            start = 0
            for protein in proteins.values():
                n, ca, c = (
                    protein.coordinates[:, _ATOM_TYPE_TO_IDX[atom]].astype(np.float64)
                    for atom in ("N", "CA", "C")
                )
                # the same bond gives phi of a residue and psi of the one before it
                bonded = np.linalg.norm(c[:-1] - n[1:], axis=1) <= max_bond
                phi = np.where(bonded, _dihedral(c[:-1], n[1:], ca[1:], c[1:]), np.nan)
                psi = np.where(
                    bonded, _dihedral(n[:-1], ca[:-1], c[:-1], n[1:]), np.nan
                )
                angles[i, start + 1 : start + len(protein), 0] = phi
                angles[i, start : start + len(protein) - 1, 1] = psi
                start += len(protein)
        return angles

    def _get_protein_chains(self, method: str) -> list[Mapping[str, Protein]]:
        """
        Returns a chain id to Protein mapping for each model.

        Every chain of every model must be a Protein, and all models must have the
        same chain ids and residue counts. ``method`` names the caller in the error
        message.
        """
        models = []
        for complex in self._complexes:
            assert all(
                isinstance(chain, Protein) for chain in complex.get_chains().values()
            ), (
                f"{method} supported only for Protein chains, not supported for non-protein chains"
            )
            models.append(complex.get_proteins())
        lengths = [len(protein) for protein in models[0].values()]
        for proteins in models[1:]:
            if proteins.keys() != models[0].keys() or lengths != [
                len(protein) for protein in proteins.values()
            ]:
                raise ValueError(
                    "all models must have the same protein chains and residue counts"
                )
        return models

    def _make_cif_string(self) -> str:
        structure = self._make_structure()
        block = structure.make_mmcif_block(
            groups=gemmi.MmcifOutputGroups(True, chem_comp=False)
        )
        if len(self._complexes) == 0:
            return block.as_string()
        # add additional loops for first complex
        sequence_loop, atom_loop = cif_utils.init_loops(block=block)
        for chain_id, chain in self._complexes[0].get_chains().items():
            chain._append_loop_data(
                chain_id=chain_id, sequence_loop=sequence_loop, atom_loop=atom_loop
            )
        sequence_loop_length = sequence_loop.length()
        atom_loop_length = atom_loop.length()
        # we don't support complexes other than the first complex having additional loop
        # data, so we assert that here
        for complex in self._complexes[1:]:
            for chain_id, chain in complex.get_chains().items():
                chain._append_loop_data(
                    chain_id=chain_id, sequence_loop=sequence_loop, atom_loop=atom_loop
                )
        if (
            sequence_loop.length() != sequence_loop_length
            or atom_loop.length() != atom_loop_length
        ):
            raise NotImplementedError(
                "cannot serialize multiple models with additional loop data yet"
            )
        return block.as_string()

    def _make_pdb_string(self) -> str:
        structure = self._make_structure()
        return structure.make_pdb_string(gemmi.PdbWriteOptions(minimal=True))

    def _make_structure(self) -> gemmi.Structure:
        if len(self._complexes) == 0:
            return gemmi.Structure()
        structures: list[gemmi.Structure] = []
        for complex in self._complexes:
            structures.append(complex._make_structure())
        first_entities = structures[0].entities
        for structure in structures[1:]:
            for first_entity, this_entity in zip(
                first_entities, structure.entities, strict=True
            ):
                assert this_entity.name == first_entity.name
                assert this_entity.subchains == first_entity.subchains
                assert this_entity.entity_type == first_entity.entity_type
                assert this_entity.polymer_type == first_entity.polymer_type
                assert this_entity.sifts_unp_acc == first_entity.sifts_unp_acc
                assert this_entity.full_sequence == first_entity.full_sequence
        if sum(_structure_has_no_atoms(structure) for structure in structures) > 0:
            assert len(structures) == 1, (
                "can only serialize Structures containing Complexes with no structure data if there is only one complex in the structure"
            )
        structure = structures[0]
        for this_structure in structures[1:]:
            structure.add_model(this_structure[0])
        structure.renumber_models()
        if self._name is not None:
            structure.name = self._name
        return structure


def _read_structure_file(path: Path) -> tuple[bytes, Literal["cif", "pdb"], str]:
    """Reads a (optionally, gzipped) cif or pdb file and returns its bytes, format and extension."""
    if path.suffix == ".gz":
        if path.name.endswith(".cif.gz"):
            ext, format = ".cif.gz", "cif"
        elif path.name.endswith(".pdb.gz"):
            ext, format = ".pdb.gz", "pdb"
        else:
            raise ValueError(f"unsupported format: {path}")
        with gzip.open(path, "rb") as f:
            data = f.read()
    else:
        ext = path.suffix
        format = ext.removeprefix(".")
        assert format == "cif" or format == "pdb"
        data = path.read_bytes()
    return data, format, ext


def _dihedral(
    p0: npt.NDArray[np.float64],
    p1: npt.NDArray[np.float64],
    p2: npt.NDArray[np.float64],
    p3: npt.NDArray[np.float64],
) -> npt.NDArray[np.float64]:
    """Returns the dihedral angles in degrees, with the IUPAC sign, of four arrays of points with shape (n, 3)."""
    b1, b2, b3 = p1 - p0, p2 - p1, p3 - p2
    n1, n2 = np.cross(b1, b2), np.cross(b2, b3)
    y = np.linalg.norm(b2, axis=1) * (b1 * n2).sum(axis=1)
    x = (n1 * n2).sum(axis=1)
    return np.degrees(np.arctan2(y, x))


def _structure_has_no_atoms(structure: gemmi.Structure) -> bool:
    if len(structure) == 0:
        return True
    assert len(structure) == 1
    model = structure[0]
    try:
        next(iter(model.all()))
        return False
    except StopIteration:
        return True
