"""Tests for counter-ion handling via co-alchemical water-to-ion swaps."""

import os
import shutil
from pathlib import Path

import numpy as np
import pytest

from QligFEP.counter_ions import (
    cart_to_sph,
    fibonacci_sphere_angles,
    minimize_coulomb_on_sphere,
    sph_to_cart,
)


class TestSphericalConversions:
    """Tests for spherical <-> Cartesian coordinate conversions."""

    def test_sph_to_cart_north_pole(self):
        """theta=0 maps to (0, 0, 1)."""
        theta = np.array([0.0])
        phi = np.array([0.0])
        xyz = sph_to_cart(theta, phi)
        np.testing.assert_allclose(xyz, [[0, 0, 1]], atol=1e-12)

    def test_sph_to_cart_south_pole(self):
        """theta=pi maps to (0, 0, -1)."""
        theta = np.array([np.pi])
        phi = np.array([0.0])
        xyz = sph_to_cart(theta, phi)
        np.testing.assert_allclose(xyz, [[0, 0, -1]], atol=1e-12)

    def test_sph_to_cart_equator(self):
        """theta=pi/2, phi=0 maps to (1, 0, 0)."""
        theta = np.array([np.pi / 2])
        phi = np.array([0.0])
        xyz = sph_to_cart(theta, phi)
        np.testing.assert_allclose(xyz, [[1, 0, 0]], atol=1e-12)

    def test_roundtrip_conversion(self):
        """sph_to_cart followed by cart_to_sph recovers original angles."""
        rng = np.random.default_rng(42)
        theta = rng.uniform(0.1, np.pi - 0.1, size=10)
        phi = rng.uniform(0, 2 * np.pi, size=10)

        xyz = sph_to_cart(theta, phi)
        theta2, phi2 = cart_to_sph(xyz)

        np.testing.assert_allclose(theta, theta2, atol=1e-12)
        np.testing.assert_allclose(phi % (2 * np.pi), phi2 % (2 * np.pi), atol=1e-12)

    def test_sph_to_cart_unit_vectors(self):
        """All points on a unit sphere have distance 1 from origin."""
        rng = np.random.default_rng(42)
        theta = rng.uniform(0.0, np.pi, size=100)
        phi = rng.uniform(0.0, 2 * np.pi, size=100)
        xyz = sph_to_cart(theta, phi)
        distances = np.linalg.norm(xyz, axis=1)
        np.testing.assert_allclose(distances, 1.0, atol=1e-12)


class TestFibonacciSphere:
    """Tests for fibonacci_sphere_angles."""

    def test_correct_count(self):
        """Returns requested number of points."""
        theta, phi = fibonacci_sphere_angles(50, seed=0)
        assert len(theta) == 50
        assert len(phi) == 50

    def test_theta_range(self):
        """All theta values in [0, pi]."""
        theta, _ = fibonacci_sphere_angles(100, seed=0)
        assert np.all(theta >= 0)
        assert np.all(theta <= np.pi)

    def test_phi_range(self):
        """All phi values in [0, 2*pi]."""
        _, phi = fibonacci_sphere_angles(100, seed=0)
        assert np.all(phi >= 0)
        assert np.all(phi < 2 * np.pi + 1e-10)

    def test_reproducible_with_seed(self):
        """Same seed produces same angles."""
        t1, p1 = fibonacci_sphere_angles(50, seed=42)
        t2, p2 = fibonacci_sphere_angles(50, seed=42)
        np.testing.assert_array_equal(t1, t2)
        np.testing.assert_array_equal(p1, p2)


class TestMinimizeCoulombOnSphere:
    """Tests for minimize_coulomb_on_sphere."""

    def test_two_charges_antipodal(self):
        """Two charges should end up ~diametrically opposite."""
        center = np.array([0.0, 0.0, 0.0])
        radius = 10.0
        xyz = minimize_coulomb_on_sphere(2, radius, center, seed=42)

        assert xyz.shape == (2, 3)
        dist = np.linalg.norm(xyz[0] - xyz[1])
        np.testing.assert_allclose(dist, 2 * radius, atol=0.5)

    def test_single_charge(self):
        """Single charge stays on sphere at correct distance."""
        center = np.array([1.0, 2.0, 3.0])
        radius = 5.0
        xyz = minimize_coulomb_on_sphere(1, radius, center, seed=42)

        assert xyz.shape == (1, 3)
        dist = np.linalg.norm(xyz[0] - center)
        np.testing.assert_allclose(dist, radius, atol=0.01)

    def test_center_offset(self):
        """All points are at the correct radius from a non-zero center."""
        center = np.array([5.0, -3.0, 7.0])
        radius = 8.0
        xyz = minimize_coulomb_on_sphere(10, radius, center, seed=42)

        distances = np.linalg.norm(xyz - center, axis=1)
        np.testing.assert_allclose(distances, radius, atol=0.01)

    def test_three_charges_equilateral(self):
        """Three charges should form an equilateral triangle on a great circle."""
        center = np.array([0.0, 0.0, 0.0])
        radius = 10.0
        xyz = minimize_coulomb_on_sphere(3, radius, center, seed=42)

        # All pairwise distances should be equal
        d01 = np.linalg.norm(xyz[0] - xyz[1])
        d02 = np.linalg.norm(xyz[0] - xyz[2])
        d12 = np.linalg.norm(xyz[1] - xyz[2])
        np.testing.assert_allclose(d01, d02, atol=0.2)
        np.testing.assert_allclose(d01, d12, atol=0.2)

    def test_reproducible_with_seed(self):
        """Same seed produces identical placement."""
        center = np.array([0.0, 0.0, 0.0])
        xyz1 = minimize_coulomb_on_sphere(5, 10.0, center, seed=123)
        xyz2 = minimize_coulomb_on_sphere(5, 10.0, center, seed=123)
        np.testing.assert_array_equal(xyz1, xyz2)


def _make_pdb_line(serial, name, resname, resseq, x, y, z):
    """Generate a PDB ATOM line."""
    return (
        f"ATOM  {serial:5d} {name:<4s} {resname:<4s} {resseq:4d}    "
        f"{x:8.3f}{y:8.3f}{z:8.3f}  1.00  0.00\n"
    )


class TestPlaceCounterWater:
    """Tests for co-alchemical water-to-ion counter-water placement.

    Uses a real QligFEP instance with Tyk2 tutorial data. Verifies that
    counter-water atoms are appended to the merged PDB as solute atoms
    with correct topology indices.
    """

    TUTORIAL_DIR = Path(__file__).parents[2] / "tutorials" / "Tyk2" / "setupFEP"
    LIG1 = "ejm_31"
    LIG2 = "ejm_42"

    def _make_qligfep(self, tmp_path, system="water", sphereradius="25"):
        """Create a QligFEP instance in tmp_path with real tutorial ligand files."""
        from QligFEP.qligfep import QligFEP

        for lig in (self.LIG1, self.LIG2):
            for ext in (".lib", ".prm", ".pdb"):
                src = self.TUTORIAL_DIR / f"{lig}{ext}"
                if src.exists():
                    shutil.copy(src, tmp_path / f"{lig}{ext}")

        original_cwd = os.getcwd()
        os.chdir(tmp_path)
        try:
            run = QligFEP(
                lig1=self.LIG1,
                lig2=self.LIG2,
                FF="AMBER14sb",
                system=system,
                cluster="TETRA",
                sphereradius=sphereradius,
            )
        finally:
            os.chdir(original_cwd)
        return run

    def _prepare_merged_pdb(self, run, tmp_path):
        """Create inputdir and merged PDB."""
        original_cwd = os.getcwd()
        os.chdir(tmp_path)
        try:
            writedir = run.makedir()
            inputdir = writedir + "/inputfiles"
            run.read_files()
            run.merge_pdbs(inputdir)
            return inputdir
        finally:
            os.chdir(original_cwd)

    def _run_place_counter_water(self, run, inputdir, tmp_path):
        """Run place_counter_water in the correct cwd."""
        original_cwd = os.getcwd()
        os.chdir(tmp_path)
        try:
            return run.place_counter_water(inputdir)
        finally:
            os.chdir(original_cwd)

    def test_same_charge_no_counter_water(self, tmp_path):
        """lig1=0, lig2=0 (same charge) -> no counter-water placed."""
        run = self._make_qligfep(tmp_path)
        inputdir = self._prepare_merged_pdb(run, tmp_path)
        n_ions = self._run_place_counter_water(run, inputdir, tmp_path)
        assert n_ions == 0
        assert run.n_counter_ions == 0
        assert run.counter_water_atoms is None

    def test_neutral_to_positive_places_water_for_chloride(self, tmp_path):
        """lig1=0, lig2=+1: places water, O->CHL, H->DUM in state 2."""
        run = self._make_qligfep(tmp_path)
        inputdir = self._prepare_merged_pdb(run, tmp_path)

        run.charge_lig2 = 1
        n_ions = self._run_place_counter_water(run, inputdir, tmp_path)

        assert n_ions == 1
        assert run.ion_type == "CHL"
        assert run.n_counter_ions == 1

        assert len(run.counter_water_atoms) == 1
        cw = run.counter_water_atoms[0]
        assert len(cw["topology_indices"]) == 3
        assert len(cw["qatoms"]) == 3

        # Ion is real in state 2 (lig2 is charged)
        o_qatom = cw["qatoms"][0]
        assert o_qatom["type_s1"] == "OW"
        assert o_qatom["type_s2"] == "CHL"
        assert o_qatom["charge_s1"] == pytest.approx(-0.834)
        assert o_qatom["charge_s2"] == pytest.approx(-1.0)

        h1_qatom = cw["qatoms"][1]
        assert h1_qatom["type_s1"] == "HW"
        assert h1_qatom["type_s2"] == "DUM"
        assert h1_qatom["charge_s1"] == pytest.approx(0.417)
        assert h1_qatom["charge_s2"] == pytest.approx(0.0)

    def test_positive_to_neutral_places_water_for_chloride(self, tmp_path):
        """lig1=+1, lig2=0: ion real in state 1, CHL->OW."""
        run = self._make_qligfep(tmp_path)
        inputdir = self._prepare_merged_pdb(run, tmp_path)

        run.charge_lig1 = 1
        n_ions = self._run_place_counter_water(run, inputdir, tmp_path)

        assert n_ions == 1
        assert run.ion_type == "CHL"

        cw = run.counter_water_atoms[0]
        o_qatom = cw["qatoms"][0]
        assert o_qatom["type_s1"] == "CHL"
        assert o_qatom["type_s2"] == "OW"
        assert o_qatom["charge_s1"] == pytest.approx(-1.0)
        assert o_qatom["charge_s2"] == pytest.approx(-0.834)

        h1_qatom = cw["qatoms"][1]
        assert h1_qatom["type_s1"] == "DUM"
        assert h1_qatom["type_s2"] == "HW"
        assert h1_qatom["charge_s1"] == pytest.approx(0.0)
        assert h1_qatom["charge_s2"] == pytest.approx(0.417)

    def test_negative_to_neutral_places_water_for_sodium(self, tmp_path):
        """lig1=-1, lig2=0: SOD real in state 1."""
        run = self._make_qligfep(tmp_path)
        inputdir = self._prepare_merged_pdb(run, tmp_path)

        run.charge_lig1 = -1
        n_ions = self._run_place_counter_water(run, inputdir, tmp_path)

        assert n_ions == 1
        assert run.ion_type == "SOD"

        cw = run.counter_water_atoms[0]
        o_qatom = cw["qatoms"][0]
        assert o_qatom["type_s1"] == "SOD"
        assert o_qatom["type_s2"] == "OW"
        assert o_qatom["charge_s1"] == pytest.approx(1.0)
        assert o_qatom["charge_s2"] == pytest.approx(-0.834)

    def test_atoms_appended_to_merged_pdb(self, tmp_path):
        """Counter-water atoms are appended to the merged PDB file."""
        from QligFEP.pdb_utils import read_pdb_to_dataframe

        run = self._make_qligfep(tmp_path)
        inputdir = self._prepare_merged_pdb(run, tmp_path)

        pdb_path = Path(inputdir) / run.pdb_fname
        pdb_before = read_pdb_to_dataframe(pdb_path)
        n_atoms_before = len(pdb_before)

        run.charge_lig2 = 1
        self._run_place_counter_water(run, inputdir, tmp_path)

        pdb_after = read_pdb_to_dataframe(pdb_path)
        n_atoms_after = len(pdb_after)

        # 3 atoms added per counter-water
        assert n_atoms_after == n_atoms_before + 3

        # Last 3 atoms should be CWT (counter-water, not HOH which qprep treats as solvent)
        from QligFEP.qligfep import COUNTER_WATER_RESNAME
        last_3 = pdb_after.tail(3)
        assert all(last_3["residue_name"] == COUNTER_WATER_RESNAME)

    def test_topology_indices_are_sequential(self, tmp_path):
        """Topology indices continue sequentially after existing atoms."""
        from QligFEP.pdb_utils import read_pdb_to_dataframe

        run = self._make_qligfep(tmp_path)
        inputdir = self._prepare_merged_pdb(run, tmp_path)

        pdb_path = Path(inputdir) / run.pdb_fname
        pdb_before = read_pdb_to_dataframe(pdb_path)
        last_serial = int(pdb_before["atom_serial_number"].max())

        run.charge_lig2 = 1
        self._run_place_counter_water(run, inputdir, tmp_path)

        cw = run.counter_water_atoms[0]
        indices = cw["topology_indices"]
        assert indices[0] == last_serial + 1
        assert indices[1] == last_serial + 2
        assert indices[2] == last_serial + 3

    def test_three_qatoms_per_counter_water(self, tmp_path):
        """Each counter-water produces 3 Q-atom descriptors (O, H1, H2)."""
        run = self._make_qligfep(tmp_path)
        inputdir = self._prepare_merged_pdb(run, tmp_path)

        run.charge_lig2 = 1
        self._run_place_counter_water(run, inputdir, tmp_path)

        cw = run.counter_water_atoms[0]
        assert len(cw["qatoms"]) == 3
        assert len(cw["topology_indices"]) == 3
        # Topology indices should be consecutive (O, H1, H2)
        indices = cw["topology_indices"]
        assert indices[1] == indices[0] + 1
        assert indices[2] == indices[0] + 2

    def test_no_softcore_needed(self, tmp_path):
        """All softcore values are 0 for water-to-ion swap."""
        run = self._make_qligfep(tmp_path)
        inputdir = self._prepare_merged_pdb(run, tmp_path)

        run.charge_lig2 = 1
        self._run_place_counter_water(run, inputdir, tmp_path)

        cw = run.counter_water_atoms[0]
        for qatom in cw["qatoms"]:
            assert qatom["softcore_s1"] == "0"
            assert qatom["softcore_s2"] == "0"

    def test_vdw_params_include_water_types(self, tmp_path):
        """VdW params include OW and HW lines for AMBER14sb."""
        run = self._make_qligfep(tmp_path)
        inputdir = self._prepare_merged_pdb(run, tmp_path)

        run.charge_lig2 = 1
        self._run_place_counter_water(run, inputdir, tmp_path)

        vdw_lines = run.counter_ion_vdw
        assert isinstance(vdw_lines, list)
        vdw_types = [line.split()[0] for line in vdw_lines]
        assert "OW" in vdw_types
        assert "HW" in vdw_types
        assert "CHL" in vdw_types

    def test_water_placed_at_target_distance(self, tmp_path):
        """Counter-water O is placed near target distance from ligand COG."""
        from QligFEP.pdb_utils import read_pdb_to_dataframe

        run = self._make_qligfep(tmp_path)
        inputdir = self._prepare_merged_pdb(run, tmp_path)

        run.charge_lig2 = 1
        self._run_place_counter_water(run, inputdir, tmp_path)

        pdb_df = read_pdb_to_dataframe(Path(inputdir) / run.pdb_fname)
        lig_df = pdb_df[pdb_df["residue_name"] == "LIG"]
        lig_cog = np.array([lig_df["x"].mean(), lig_df["y"].mean(), lig_df["z"].mean()])

        o_idx = run.counter_water_atoms[0]["topology_indices"][0]
        o_row = pdb_df[pdb_df["atom_serial_number"] == o_idx].iloc[0]
        o_pos = np.array([o_row["x"], o_row["y"], o_row["z"]])

        dist = np.linalg.norm(o_pos - lig_cog)
        target = max(int(run.sphereradius) - 11, 10)
        assert abs(dist - target) < 1.0

    def test_protein_system_places_away_from_protein(self, tmp_path):
        """In protein systems, water is placed away from protein bulk."""
        from QligFEP.pdb_utils import read_pdb_to_dataframe

        src_pdb = self.TUTORIAL_DIR / "protein.pdb"
        shutil.copy(src_pdb, tmp_path / "protein.pdb")

        run = self._make_qligfep(tmp_path, system="protein")
        inputdir = self._prepare_merged_pdb(run, tmp_path)

        pdb_before = read_pdb_to_dataframe(Path(inputdir) / run.pdb_fname)
        protein_df = pdb_before[~pdb_before["residue_name"].isin({"LIG", "LID", "HOH"})]
        protein_com = np.array([
            protein_df["x"].mean(), protein_df["y"].mean(), protein_df["z"].mean(),
        ])
        lig_df = pdb_before[pdb_before["residue_name"] == "LIG"]
        lig_cog = np.array([lig_df["x"].mean(), lig_df["y"].mean(), lig_df["z"].mean()])

        run.charge_lig2 = 1
        n_ions = self._run_place_counter_water(run, inputdir, tmp_path)
        assert n_ions == 1

        pdb_after = read_pdb_to_dataframe(Path(inputdir) / run.pdb_fname)
        o_idx = run.counter_water_atoms[0]["topology_indices"][0]
        o_row = pdb_after[pdb_after["atom_serial_number"] == o_idx].iloc[0]
        o_pos = np.array([o_row["x"], o_row["y"], o_row["z"]])

        # Water should be farther from protein COM than ligand is
        water_to_prot = np.linalg.norm(o_pos - protein_com)
        lig_to_prot = np.linalg.norm(lig_cog - protein_com)
        assert water_to_prot > lig_to_prot

    def test_small_sphere_warns(self, tmp_path):
        """Small sphere radius triggers a warning for charged perturbations."""
        from io import StringIO

        from loguru import logger

        run = self._make_qligfep(tmp_path, sphereradius="16")
        inputdir = self._prepare_merged_pdb(run, tmp_path)

        run.charge_lig2 = 1
        log_capture = StringIO()
        sink_id = logger.add(log_capture, level="WARNING", format="{message}")
        try:
            self._run_place_counter_water(run, inputdir, tmp_path)
        finally:
            logger.remove(sink_id)
        assert "narrow" in log_capture.getvalue().lower()

    def test_tip3p_geometry(self, tmp_path):
        """Placed water has correct TIP3P bond lengths and angle."""
        from QligFEP.pdb_utils import read_pdb_to_dataframe

        run = self._make_qligfep(tmp_path)
        inputdir = self._prepare_merged_pdb(run, tmp_path)

        run.charge_lig2 = 1
        self._run_place_counter_water(run, inputdir, tmp_path)

        pdb_df = read_pdb_to_dataframe(Path(inputdir) / run.pdb_fname)
        indices = run.counter_water_atoms[0]["topology_indices"]

        coords = []
        for idx in indices:
            row = pdb_df[pdb_df["atom_serial_number"] == idx].iloc[0]
            coords.append(np.array([row["x"], row["y"], row["z"]]))
        o, h1, h2 = coords

        # O-H bond lengths should be ~0.9572
        assert np.linalg.norm(h1 - o) == pytest.approx(0.9572, abs=0.01)
        assert np.linalg.norm(h2 - o) == pytest.approx(0.9572, abs=0.01)

        # H-O-H angle should be ~104.52 degrees
        v1 = h1 - o
        v2 = h2 - o
        cos_angle = np.dot(v1, v2) / (np.linalg.norm(v1) * np.linalg.norm(v2))
        angle_deg = np.degrees(np.arccos(np.clip(cos_angle, -1, 1)))
        assert angle_deg == pytest.approx(104.52, abs=0.5)


class TestFEPFileWithCounterWater:
    """Tests for FEP file output with counter-water Q-atoms."""

    TUTORIAL_DIR = Path(__file__).parents[2] / "tutorials" / "Tyk2" / "setupFEP"
    LIG1 = "ejm_31"
    LIG2 = "ejm_42"

    def _setup_fep(self, tmp_path, charge_lig1=0, charge_lig2=0):
        """Set up QligFEP, place counter-water, and generate FEP file."""
        from QligFEP.qligfep import QligFEP

        for lig in (self.LIG1, self.LIG2):
            for ext in (".lib", ".prm", ".pdb"):
                src = self.TUTORIAL_DIR / f"{lig}{ext}"
                if src.exists():
                    shutil.copy(src, tmp_path / f"{lig}{ext}")

        original_cwd = os.getcwd()
        os.chdir(tmp_path)
        try:
            run = QligFEP(
                lig1=self.LIG1, lig2=self.LIG2,
                FF="AMBER14sb", system="water",
                cluster="TETRA", sphereradius="25",
            )
            writedir = run.makedir()
            inputdir = writedir + "/inputfiles"
            a = run.read_files()
            change_charges = a[1][0]
            change_vdw = a[1][1]
            lig_size1, lig_size2 = a[2][0], a[2][1]
            run.change_lib(a[0][1], inputdir)
            FEP_vdw = run.change_prm(a[0][1], inputdir)
            run.merge_pdbs(inputdir)

            # Set charges and place counter-water
            run.charge_lig1 = charge_lig1
            run.charge_lig2 = charge_lig2
            run.place_counter_water(inputdir)

            # Create top_p.pdb from merged PDB (normally qprep does this)
            shutil.copy(
                Path(inputdir) / run.pdb_fname,
                Path(inputdir) / "top_p.pdb",
            )

            # Write FEP file
            run.write_FEP_file(
                change_charges, change_vdw, FEP_vdw,
                inputdir, lig_size1, lig_size2,
            )

            fep_text = (Path(inputdir) / "FEP1.fep").read_text()
            return run, fep_text
        finally:
            os.chdir(original_cwd)

    def _parse_fep_section(self, fep_text, section_name):
        """Extract lines from a FEP file section."""
        lines = fep_text.split("\n")
        in_section = False
        result = []
        for line in lines:
            if line.strip() == f"[{section_name}]":
                in_section = True
                continue
            if in_section:
                if line.startswith("[") or line.startswith("!"):
                    break
                stripped = line.strip()
                if stripped:
                    result.append(stripped)
        return result

    def test_fep_atoms_section_has_counter_water(self, tmp_path):
        """[atoms] section includes 3 Q-atom entries for counter-water."""
        run, fep_text = self._setup_fep(tmp_path, charge_lig2=1)
        atoms_lines = self._parse_fep_section(fep_text, "atoms")

        # Last 3 entries should be the counter-water topology indices
        cw = run.counter_water_atoms[0]
        total_lig_atoms = len(atoms_lines) - 3
        for i, topo_idx in enumerate(cw["topology_indices"]):
            q_idx = total_lig_atoms + 1 + i
            parts = atoms_lines[total_lig_atoms + i].split()
            assert int(parts[0]) == q_idx
            assert int(parts[1]) == topo_idx

    def test_fep_change_charges_has_counter_water(self, tmp_path):
        """[change_charges] section includes water-to-ion charges."""
        run, fep_text = self._setup_fep(tmp_path, charge_lig2=1)
        charges_lines = self._parse_fep_section(fep_text, "change_charges")

        # Last 3 lines should be counter-water charges
        cw = run.counter_water_atoms[0]
        for i, qatom in enumerate(cw["qatoms"]):
            line = charges_lines[-(3 - i)]
            parts = line.split()
            assert float(parts[1]) == pytest.approx(qatom["charge_s1"], abs=0.001)
            assert float(parts[2]) == pytest.approx(qatom["charge_s2"], abs=0.001)

    def test_fep_atom_types_has_water_and_ion_vdw(self, tmp_path):
        """[atom_types] section includes OW, HW, CHL, and DUM VdW lines."""
        _, fep_text = self._setup_fep(tmp_path, charge_lig2=1)
        types_lines = self._parse_fep_section(fep_text, "atom_types")

        type_names = [line.split()[0] for line in types_lines]
        assert "DUM" in type_names
        assert "CHL" in type_names
        assert "OW" in type_names

    def test_fep_softcore_counter_water_all_zero(self, tmp_path):
        """[softcore] section has 0/0 for all counter-water Q-atoms."""
        run, fep_text = self._setup_fep(tmp_path, charge_lig2=1)
        sc_lines = self._parse_fep_section(fep_text, "softcore")

        # Last 3 lines should be counter-water softcore (all 0)
        for line in sc_lines[-3:]:
            parts = line.split()
            assert parts[1] == "0"
            assert parts[2] == "0"

    def test_fep_change_atoms_has_counter_water(self, tmp_path):
        """[change_atoms] section includes OW->CHL, HW->DUM entries."""
        _, fep_text = self._setup_fep(tmp_path, charge_lig2=1)
        atoms_lines = self._parse_fep_section(fep_text, "change_atoms")

        # Last 3 lines should be counter-water type changes
        o_parts = atoms_lines[-3].split()
        assert o_parts[1] == "OW"
        assert o_parts[2] == "CHL"

        h1_parts = atoms_lines[-2].split()
        assert h1_parts[1] == "HW"
        assert h1_parts[2] == "DUM"

        h2_parts = atoms_lines[-1].split()
        assert h2_parts[1] == "HW"
        assert h2_parts[2] == "DUM"

    def test_no_charge_change_no_counter_water_in_fep(self, tmp_path):
        """Same-charge perturbation has no counter-water entries in FEP file."""
        _, fep_text = self._setup_fep(tmp_path, charge_lig1=0, charge_lig2=0)
        atoms_lines = self._parse_fep_section(fep_text, "atoms")
        types_lines = self._parse_fep_section(fep_text, "atom_types")

        type_names = [line.split()[0] for line in types_lines]
        assert "CHL" not in type_names
        assert "OW" not in type_names


class TestCounterWaterIntegration:
    """Integration test: full qligfep setup with charge-changing perturbation.

    Runs through merge_pdbs → place_counter_water → write_qprep → qprep →
    write_FEP_file and verifies that counter-water topology indices are valid
    solute atoms (≤ nat_solute).
    """

    CMET_DIR = Path(__file__).parents[2] / "tutorials" / "cmet_charge_test"
    # CHEMBL3402744_300 is neutral (charge=0), CHEMBL3402741_400 is charged (+1)
    LIG1 = "CHEMBL3402744_300"
    LIG2 = "CHEMBL3402741_400"

    @pytest.fixture
    def fep_dir(self, tmp_path):
        """Set up and run the full FEP pipeline for a charge-changing perturbation."""
        from QligFEP.qligfep import QligFEP

        # Copy ligand files
        for lig in (self.LIG1, self.LIG2):
            for ext in (".lib", ".prm", ".pdb", ".sdf"):
                src = self.CMET_DIR / f"{lig}{ext}"
                if src.exists():
                    shutil.copy(src, tmp_path / f"{lig}{ext}")

        # Copy protein and water files
        shutil.copy(self.CMET_DIR / "protein.pdb", tmp_path / "protein.pdb")
        shutil.copy(self.CMET_DIR / "water.pdb", tmp_path / "water.pdb")

        original_cwd = os.getcwd()
        os.chdir(tmp_path)
        try:
            run = QligFEP(
                lig1=self.LIG1, lig2=self.LIG2,
                FF="AMBER14sb", system="protein",
                cluster="TETRA", sphereradius="25",
            )
            writedir = run.makedir()
            inputdir = writedir + "/inputfiles"
            a = run.read_files()
            change_charges = a[1][0]
            change_vdw = a[1][1]
            lig_size1, lig_size2 = a[2][0], a[2][1]
            run.change_lib(a[0][1], inputdir)
            FEP_vdw = run.change_prm(a[0][1], inputdir)
            run.merge_pdbs(inputdir)
            run.write_water_pdb(inputdir)

            run.avoid_water_protein_clashes(
                inputdir, header=f"{run.sphereradius}.0 SPHERE",
            )

            run.place_counter_water(inputdir)
            run.write_qprep(inputdir)
            run.qprep(inputdir)
            run.update_counter_water_indices(inputdir)

            run.write_FEP_file(
                change_charges, change_vdw, FEP_vdw,
                inputdir, lig_size1, lig_size2,
                softcore_method="gapsys",
            )

            yield run, inputdir
        finally:
            os.chdir(original_cwd)

    @pytest.mark.slow
    def test_counter_water_indices_within_solute(self, fep_dir):
        """Counter-water topology indices must be ≤ nat_solute."""
        from QligFEP.pdb_utils import read_pdb_to_dataframe

        run, inputdir = fep_dir
        assert run.counter_water_atoms is not None
        assert len(run.counter_water_atoms) == 1

        # Read top_p.pdb to count solute atoms (non-HOH)
        pdb_df = read_pdb_to_dataframe(Path(inputdir) / "top_p.pdb")
        solute_df = pdb_df[pdb_df["residue_name"] != "HOH"]
        nat_solute = len(solute_df)

        # All counter-water topology indices must be valid solute atoms
        for cw in run.counter_water_atoms:
            for topo_idx in cw["topology_indices"]:
                assert topo_idx <= nat_solute, (
                    f"Topology index {topo_idx} exceeds nat_solute={nat_solute}"
                )

    @pytest.mark.slow
    def test_cwt_lib_loaded_by_qprep(self, fep_dir):
        """qprep.inp loads cwt.lib for the counter-water residue."""
        _, inputdir = fep_dir
        qprep_content = (Path(inputdir) / "qprep.inp").read_text()
        assert "rl cwt.lib" in qprep_content

    @pytest.mark.slow
    def test_fep_file_valid_atom_mapping(self, fep_dir):
        """FEP file [atoms] section maps counter-water to valid topology indices."""
        run, inputdir = fep_dir
        fep_text = (Path(inputdir) / "FEP1.fep").read_text()

        # Parse [atoms] section
        lines = fep_text.split("\n")
        in_atoms = False
        atom_mappings = []
        for line in lines:
            if line.strip() == "[atoms]":
                in_atoms = True
                continue
            if in_atoms:
                if line.startswith("[") or line.startswith("!"):
                    break
                stripped = line.strip()
                if stripped:
                    parts = stripped.split()
                    atom_mappings.append((int(parts[0]), int(parts[1])))

        # Last 3 entries should be counter-water
        cw_indices = run.counter_water_atoms[0]["topology_indices"]
        last_3 = atom_mappings[-3:]
        for (q_idx, topo_idx), expected_topo in zip(last_3, cw_indices):
            assert topo_idx == expected_topo
