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

        np.testing.assert_allclose(theta2, theta, atol=1e-10)
        np.testing.assert_allclose(phi2, phi, atol=1e-10)

    def test_sph_to_cart_unit_vectors(self):
        """All output vectors have unit norm."""
        rng = np.random.default_rng(7)
        theta = rng.uniform(0, np.pi, size=50)
        phi = rng.uniform(0, 2 * np.pi, size=50)
        xyz = sph_to_cart(theta, phi)
        norms = np.linalg.norm(xyz, axis=1)
        np.testing.assert_allclose(norms, 1.0, atol=1e-12)


class TestFibonacciSphere:
    """Tests for Fibonacci sphere angle initialization."""

    def test_correct_count(self):
        """Returns the requested number of points."""
        theta, phi = fibonacci_sphere_angles(20, seed=0)
        assert theta.shape == (20,)
        assert phi.shape == (20,)

    def test_theta_range(self):
        """Theta values are in [0, pi]."""
        theta, _ = fibonacci_sphere_angles(100, seed=0)
        assert np.all(theta >= 0)
        assert np.all(theta <= np.pi)

    def test_phi_range(self):
        """Phi values are in [0, 2*pi)."""
        _, phi = fibonacci_sphere_angles(100, seed=0)
        assert np.all(phi >= 0)
        assert np.all(phi < 2 * np.pi)

    def test_reproducible_with_seed(self):
        """Same seed produces identical angles."""
        t1, p1 = fibonacci_sphere_angles(10, seed=42)
        t2, p2 = fibonacci_sphere_angles(10, seed=42)
        np.testing.assert_array_equal(t1, t2)
        np.testing.assert_array_equal(p1, p2)


class TestMinimizeCoulombOnSphere:
    """Tests for the Coulomb minimization on a sphere."""

    def test_two_charges_antipodal(self):
        """Two charges should settle at opposite ends of a diameter."""
        center = np.array([0.0, 0.0, 0.0])
        radius = 10.0
        xyz = minimize_coulomb_on_sphere(2, radius, center, seed=42)

        assert xyz.shape == (2, 3)
        # Both should be at distance `radius` from center
        dists = np.linalg.norm(xyz - center, axis=1)
        np.testing.assert_allclose(dists, radius, atol=0.1)

        # They should be diametrically opposed (distance = 2*radius)
        pair_dist = np.linalg.norm(xyz[0] - xyz[1])
        np.testing.assert_allclose(pair_dist, 2 * radius, atol=0.1)

    def test_single_charge(self):
        """Single charge returns one point on the sphere."""
        center = np.array([5.0, 5.0, 5.0])
        radius = 14.0
        xyz = minimize_coulomb_on_sphere(1, radius, center, seed=42)

        assert xyz.shape == (1, 3)
        dist = np.linalg.norm(xyz[0] - center)
        np.testing.assert_allclose(dist, radius, atol=0.1)

    def test_center_offset(self):
        """Points are centered on the given center, not the origin."""
        center = np.array([10.0, -5.0, 3.0])
        radius = 8.0
        xyz = minimize_coulomb_on_sphere(4, radius, center, seed=42)

        dists = np.linalg.norm(xyz - center, axis=1)
        np.testing.assert_allclose(dists, radius, atol=0.1)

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


def _make_top_pdb(lig_center, waters, path):
    """Create a synthetic top_p.pdb with LIG atoms and HOH residues.

    Args:
        lig_center: (x, y, z) coordinates for ligand atoms
        waters: list of (x, y, z) positions for water oxygens
        path: output file path
    """
    serial = 0
    resseq = 0
    lines = []

    # LIG residue: 3 atoms near lig_center
    resseq += 1
    cx, cy, cz = lig_center
    for dx, name in [(0.0, "C1"), (0.5, "C2"), (-0.5, "C3")]:
        serial += 1
        lines.append(_make_pdb_line(serial, name, "LIG", resseq, cx + dx, cy, cz))

    # LID residue: 3 atoms near lig_center (offset slightly)
    resseq += 1
    for dx, name in [(0.0, "C1"), (0.5, "C2"), (-0.5, "C3")]:
        serial += 1
        lines.append(_make_pdb_line(serial, name, "LID", resseq, cx + dx + 0.001, cy + 0.001, cz + 0.001))

    # HOH residues
    for wx, wy, wz in waters:
        resseq += 1
        serial += 1
        lines.append(_make_pdb_line(serial, "O", "HOH", resseq, wx, wy, wz))
        serial += 1
        lines.append(_make_pdb_line(serial, "H1", "HOH", resseq, wx + 0.8, wy + 0.6, wz))
        serial += 1
        lines.append(_make_pdb_line(serial, "H2", "HOH", resseq, wx - 0.8, wy + 0.6, wz))

    Path(path).write_text("".join(lines))


class TestSelectCounterWater:
    """Tests for co-alchemical water-to-ion counter-water selection.

    Uses a real QligFEP instance with Tyk2 tutorial data and a synthetic
    top_p.pdb to test that counter-waters are selected as Q-atoms.
    """

    TUTORIAL_DIR = Path(__file__).parents[2] / "tutorials" / "Tyk2" / "setupFEP"
    LIG1 = "ejm_31"
    LIG2 = "ejm_42"

    def _make_qligfep(self, tmp_path, system="water"):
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
                sphereradius="25",
            )
        finally:
            os.chdir(original_cwd)
        return run

    def _prepare_with_top_pdb(self, run, tmp_path, waters=None):
        """Create inputdir and synthetic top_p.pdb with HOH residues.

        Default waters are placed at various distances from the ligand center (0,0,0).
        """
        original_cwd = os.getcwd()
        os.chdir(tmp_path)
        try:
            writedir = run.makedir()
            inputdir = writedir + "/inputfiles"
            run.read_files()
            run.merge_pdbs(inputdir)

            # Create synthetic top_p.pdb
            if waters is None:
                # Ligand is at ~(0,0,0) for water system
                # Place waters at various distances:
                waters = [
                    (5.0, 0.0, 0.0),     # 5A - too close (< 10A)
                    (14.0, 0.0, 0.0),    # 14A - ideal (target = 25-11 = 14A)
                    (13.0, 3.0, 0.0),    # ~13.3A - good candidate
                    (18.0, 0.0, 0.0),    # 18A - valid but farther
                    (22.0, 0.0, 0.0),    # 22A - too far (> 25-5 = 20A)
                ]
            _make_top_pdb(
                lig_center=(0.0, 0.0, 0.0),
                waters=waters,
                path=Path(inputdir) / "top_p.pdb",
            )
            return inputdir
        finally:
            os.chdir(original_cwd)

    def _run_select_counter_water(self, run, inputdir, tmp_path):
        """Run select_counter_water in the correct cwd."""
        original_cwd = os.getcwd()
        os.chdir(tmp_path)
        try:
            return run.select_counter_water(inputdir)
        finally:
            os.chdir(original_cwd)

    def test_same_charge_no_counter_water(self, tmp_path):
        """lig1=0, lig2=0 (same charge) -> no counter-water selected."""
        run = self._make_qligfep(tmp_path)
        inputdir = self._prepare_with_top_pdb(run, tmp_path)
        n_ions = self._run_select_counter_water(run, inputdir, tmp_path)
        assert n_ions == 0
        assert run.n_counter_ions == 0
        assert run.counter_water_atoms is None

    def test_neutral_to_positive_selects_water_for_chloride(self, tmp_path):
        """lig1=0, lig2=+1: selects water, O->CHL, H->DUM in state 2."""
        run = self._make_qligfep(tmp_path)
        inputdir = self._prepare_with_top_pdb(run, tmp_path)

        run.charge_lig2 = 1
        n_ions = self._run_select_counter_water(run, inputdir, tmp_path)

        assert n_ions == 1
        assert run.ion_type == "CHL"
        assert run.n_counter_ions == 1

        # Should have 1 counter-water with 3 Q-atoms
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

    def test_positive_to_neutral_selects_water_for_chloride(self, tmp_path):
        """lig1=+1, lig2=0: ion real in state 1, CHL->OW."""
        run = self._make_qligfep(tmp_path)
        inputdir = self._prepare_with_top_pdb(run, tmp_path)

        run.charge_lig1 = 1
        n_ions = self._run_select_counter_water(run, inputdir, tmp_path)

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

    def test_negative_to_neutral_selects_water_for_sodium(self, tmp_path):
        """lig1=-1, lig2=0: SOD real in state 1."""
        run = self._make_qligfep(tmp_path)
        inputdir = self._prepare_with_top_pdb(run, tmp_path)

        run.charge_lig1 = -1
        n_ions = self._run_select_counter_water(run, inputdir, tmp_path)

        assert n_ions == 1
        assert run.ion_type == "SOD"

        cw = run.counter_water_atoms[0]
        o_qatom = cw["qatoms"][0]
        assert o_qatom["type_s1"] == "SOD"
        assert o_qatom["type_s2"] == "OW"
        assert o_qatom["charge_s1"] == pytest.approx(1.0)
        assert o_qatom["charge_s2"] == pytest.approx(-0.834)

    def test_water_selection_distance_criteria(self, tmp_path):
        """Selected water is within valid distance range from ligand center."""
        run = self._make_qligfep(tmp_path)
        inputdir = self._prepare_with_top_pdb(run, tmp_path)

        run.charge_lig2 = 1
        self._run_select_counter_water(run, inputdir, tmp_path)

        # With sphereradius=25: valid range is 10A to 20A, target is 14A
        # The water at (14,0,0) is exactly at the target distance
        cw = run.counter_water_atoms[0]
        # Check we picked the water at 14A (atom serial 8 = 4th water O,
        # but actually the 2nd water O at 14A is serial 10)
        from QligFEP.pdb_utils import read_pdb_to_dataframe
        pdb_df = read_pdb_to_dataframe(Path(inputdir) / "top_p.pdb")
        o_idx = cw["topology_indices"][0]
        o_row = pdb_df[pdb_df["atom_serial_number"] == o_idx].iloc[0]
        dist = np.sqrt(o_row["x"]**2 + o_row["y"]**2 + o_row["z"]**2)
        assert 10.0 <= dist <= 20.0

    def test_three_qatoms_per_counter_water(self, tmp_path):
        """Each counter-water produces 3 Q-atom descriptors (O, H1, H2)."""
        run = self._make_qligfep(tmp_path)
        inputdir = self._prepare_with_top_pdb(run, tmp_path)

        run.charge_lig2 = 1
        self._run_select_counter_water(run, inputdir, tmp_path)

        cw = run.counter_water_atoms[0]
        assert len(cw["qatoms"]) == 3
        assert len(cw["topology_indices"]) == 3
        # Topology indices should be consecutive (O, H1, H2 in same residue)
        indices = cw["topology_indices"]
        assert indices[1] == indices[0] + 1
        assert indices[2] == indices[0] + 2

    def test_no_softcore_needed(self, tmp_path):
        """All softcore values are 0 for water-to-ion swap."""
        run = self._make_qligfep(tmp_path)
        inputdir = self._prepare_with_top_pdb(run, tmp_path)

        run.charge_lig2 = 1
        self._run_select_counter_water(run, inputdir, tmp_path)

        cw = run.counter_water_atoms[0]
        for qatom in cw["qatoms"]:
            assert qatom["softcore_s1"] == "0"
            assert qatom["softcore_s2"] == "0"

    def test_vdw_params_include_water_types(self, tmp_path):
        """VdW params include OW and HW lines for AMBER14sb."""
        run = self._make_qligfep(tmp_path)
        inputdir = self._prepare_with_top_pdb(run, tmp_path)

        run.charge_lig2 = 1
        self._run_select_counter_water(run, inputdir, tmp_path)

        vdw_lines = run.counter_ion_vdw
        assert isinstance(vdw_lines, list)
        vdw_types = [line.split()[0] for line in vdw_lines]
        assert "OW" in vdw_types
        assert "HW" in vdw_types
        assert "CHL" in vdw_types

    def test_protein_system_also_gets_counter_water(self, tmp_path):
        """Counter-water is selected in protein system too."""
        src_pdb = self.TUTORIAL_DIR / "ejm_31.pdb"
        shutil.copy(src_pdb, tmp_path / "protein.pdb")

        run = self._make_qligfep(tmp_path, system="protein")
        inputdir = self._prepare_with_top_pdb(run, tmp_path)

        run.charge_lig2 = 1
        n_ions = self._run_select_counter_water(run, inputdir, tmp_path)
        assert n_ions == 1
        assert run.ion_type == "CHL"

    def test_avoids_water_near_protein(self, tmp_path):
        """Counter-water should not be selected near protein atoms."""
        src_pdb = self.TUTORIAL_DIR / "ejm_31.pdb"
        shutil.copy(src_pdb, tmp_path / "protein.pdb")

        run = self._make_qligfep(tmp_path, system="protein")

        original_cwd = os.getcwd()
        os.chdir(tmp_path)
        try:
            writedir = run.makedir()
            inputdir = writedir + "/inputfiles"
            run.read_files()
            run.merge_pdbs(inputdir)

            # Build a top_p.pdb with:
            # - protein atom at (13.5, 0, 0) — near the 14A water
            # - LIG at origin
            # - water at (14, 0, 0) — only 0.5A from protein → should be skipped
            # - water at (16, 0, 0) — 2.5A from protein → should also be skipped
            # - water at (14, 14, 0) — ~19.8A from lig, far from protein → should be picked
            serial = 0
            resseq = 0
            lines = []

            # Protein atom
            resseq += 1
            serial += 1
            lines.append(_make_pdb_line(serial, "CA", "ALA", resseq, 13.5, 0.0, 0.0))

            # LIG
            resseq += 1
            for dx, name in [(0.0, "C1"), (0.5, "C2"), (-0.5, "C3")]:
                serial += 1
                lines.append(_make_pdb_line(serial, name, "LIG", resseq, dx, 0.0, 0.0))

            # LID
            resseq += 1
            for dx, name in [(0.0, "C1"), (0.5, "C2"), (-0.5, "C3")]:
                serial += 1
                lines.append(_make_pdb_line(serial, name, "LID", resseq, dx + 0.001, 0.001, 0.001))

            # Water near protein (should be filtered out)
            for wx, wy, wz in [(14.0, 0.0, 0.0), (16.0, 0.0, 0.0)]:
                resseq += 1
                serial += 1
                lines.append(_make_pdb_line(serial, "O", "HOH", resseq, wx, wy, wz))
                serial += 1
                lines.append(_make_pdb_line(serial, "H1", "HOH", resseq, wx + 0.8, wy + 0.6, wz))
                serial += 1
                lines.append(_make_pdb_line(serial, "H2", "HOH", resseq, wx - 0.8, wy + 0.6, wz))

            # Water far from protein (should be picked)
            resseq += 1
            serial += 1
            lines.append(_make_pdb_line(serial, "O", "HOH", resseq, 14.0, 14.0, 0.0))
            serial += 1
            lines.append(_make_pdb_line(serial, "H1", "HOH", resseq, 14.8, 14.6, 0.0))
            serial += 1
            lines.append(_make_pdb_line(serial, "H2", "HOH", resseq, 13.2, 14.6, 0.0))

            Path(inputdir, "top_p.pdb").write_text("".join(lines))
        finally:
            os.chdir(original_cwd)

        run.charge_lig2 = 1
        self._run_select_counter_water(run, inputdir, tmp_path)

        # Should have picked the water at (14, 14, 0), not the ones near protein
        from QligFEP.pdb_utils import read_pdb_to_dataframe
        pdb_df = read_pdb_to_dataframe(Path(inputdir) / "top_p.pdb")
        o_idx = run.counter_water_atoms[0]["topology_indices"][0]
        o_row = pdb_df[pdb_df["atom_serial_number"] == o_idx].iloc[0]
        assert o_row["x"] == pytest.approx(14.0)
        assert o_row["y"] == pytest.approx(14.0)

    def test_small_sphere_warns(self, tmp_path):
        """Small sphere radius triggers a warning for charged perturbations."""
        from io import StringIO

        from loguru import logger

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
                cluster="TETRA", sphereradius="16",
            )
            writedir = run.makedir()
            inputdir = writedir + "/inputfiles"
            run.read_files()
            run.merge_pdbs(inputdir)

            # With R=16: valid band is [10, 11] — very narrow
            waters = [(10.5, 0.0, 0.0)]
            _make_top_pdb(
                lig_center=(0.0, 0.0, 0.0),
                waters=waters,
                path=Path(inputdir) / "top_p.pdb",
            )

            run.charge_lig2 = 1
            log_capture = StringIO()
            sink_id = logger.add(log_capture, level="WARNING", format="{message}")
            try:
                run.select_counter_water(inputdir)
            finally:
                logger.remove(sink_id)
            assert "narrow" in log_capture.getvalue().lower()
        finally:
            os.chdir(original_cwd)


class TestFEPFileWithCounterWater:
    """Tests for FEP file output with counter-water Q-atoms."""

    TUTORIAL_DIR = Path(__file__).parents[2] / "tutorials" / "Tyk2" / "setupFEP"
    LIG1 = "ejm_31"
    LIG2 = "ejm_42"

    def _setup_fep(self, tmp_path, charge_lig1=0, charge_lig2=0):
        """Set up QligFEP, create inputdir with top_p.pdb, and run through to FEP file."""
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

            # Create synthetic top_p.pdb with waters
            waters = [
                (14.0, 0.0, 0.0),
                (13.0, 3.0, 0.0),
                (18.0, 0.0, 0.0),
            ]
            _make_top_pdb(
                lig_center=(0.0, 0.0, 0.0),
                waters=waters,
                path=Path(inputdir) / "top_p.pdb",
            )

            # Set charges and select counter-water
            run.charge_lig1 = charge_lig1
            run.charge_lig2 = charge_lig2
            run.select_counter_water(inputdir)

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
