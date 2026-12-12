"""Tests for topology-gated CShM shape classification."""

import json
import os

import numpy as np
import pytest

from molcrys_kit.analysis.shape import (
    AMBIGUOUS_GAP,
    DISTORTED_CSHM,
    classify_shell,
    cshm,
    cshm_fit,
    eta_plane,
    topology_signature,
)
from molcrys_kit.structures.polyhedra import (
    get_polyhedron,
    ideal_polyhedra_for_cn,
    list_polyhedra,
)

SY_BX10_UNIT = np.array(
    [
        [-0.010183, 0.585285, 0.810764],
        [-0.009656, 0.704126, -0.710010],
        [-0.007929, -0.874757, -0.484496],
        [0.836505, -0.218096, -0.502686],
        [-0.840957, -0.215366, -0.496396],
        [0.817665, -0.177084, 0.547782],
        [-0.822472, -0.174965, 0.541227],
        [-0.007013, -0.881995, 0.471206],
        [0.772137, 0.635413, -0.007389],
        [-0.777679, 0.628619, -0.007310],
    ],
    dtype=float,
)

EAP4_AX11_UNIT = np.array(
    [
        [0.737505, 0.547393, -0.395534],
        [-0.737505, -0.547393, -0.395534],
        [0.000000, 0.000000, -1.000000],
        [0.516923, 0.503351, 0.692408],
        [-0.516923, -0.503351, 0.692408],
        [0.675385, -0.497826, 0.544081],
        [-0.675385, 0.497826, 0.544081],
        [0.631204, -0.618904, -0.467482],
        [-0.631204, 0.618904, -0.467482],
        [0.000000, -0.997303, 0.073398],
        [0.000000, 0.997303, 0.073398],
    ],
    dtype=float,
)


def _rotation(seed=7):
    rng = np.random.default_rng(seed)
    q, _ = np.linalg.qr(rng.normal(size=(3, 3)))
    if np.linalg.det(q) < 0:
        q[:, 0] *= -1
    return q


def test_seesaw_matches_about_the_coordination_center():
    from molcrys_kit.analysis.packing_shell import angular_rmsd_vs_ideals

    directions = np.array(
        [[1, 0, 0], [-0.5, np.sqrt(3) / 2, 0], [0, 0, 1], [0, 0, -1]]
    )
    center = np.array([2.0, -1.0, 0.5])
    coordinates = directions[[2, 0, 3, 1]] @ _rotation() + center

    angles = angular_rmsd_vs_ideals(coordinates, center=center)
    assert angles["best_match"]["name"] == "seesaw"
    assert angles["best_match"]["angular_rmsd"] == pytest.approx(0.0, abs=1e-6)
    result = classify_shell(coordinates, center=center)
    assert result["primary_label"] == "seesaw"
    assert result["cshm_value"] == pytest.approx(0.0, abs=1e-8)


def test_coplanar_vertices_are_not_classified_as_seesaw():
    from molcrys_kit.analysis.packing_shell import angular_rmsd_vs_ideals

    coordinates = np.array([[-2, -1, 0], [2, -1, 0], [2, 1, 0], [-2, 1, 0]])
    center = np.array([1.0, 0.5, 0.1])

    angles = angular_rmsd_vs_ideals(coordinates, center=center)
    assert angles["best_match"]["name"] == "square_planar"
    result = classify_shell(coordinates, center=center)
    # All CN=4 templates remain candidates; CShM, not a rank/hull gate,
    # decides that a coplanar shell is not seesaw.
    assert "seesaw" in result["topology"]["candidate_names"]
    assert "square_planar" in result["topology"]["candidate_names"]
    assert result["primary_label"] == "square_planar"
    assert result["eta_plane"] == pytest.approx(0.0, abs=1e-12)


def test_self_cshm_is_zero_for_registered_ideals():
    for poly in list_polyhedra():
        result = cshm(poly.vertices, poly.vertices, n_random_inits=1)
        assert result["cshm"] < 1e-6, f"{poly.name}: {result['cshm']}"


def test_classify_shell_is_rotation_invariant_for_cube():
    cube = get_polyhedron("cube")
    rotated = cube.vertices @ _rotation()

    baseline = classify_shell(cube.vertices, n_random_inits=2)
    result = classify_shell(rotated, n_random_inits=2)

    assert result["primary_label"] == baseline["primary_label"] == "cube"
    assert result["label_modifier"] == baseline["label_modifier"] == "clean"
    np.testing.assert_allclose(result["cshm_value"], baseline["cshm_value"], atol=1e-8)


def test_cshm_is_permutation_invariant_for_cuboctahedron():
    cuboctahedron = get_polyhedron("cuboctahedron")
    rng = np.random.default_rng(11)
    permuted = cuboctahedron.vertices[rng.permutation(cuboctahedron.cn)]

    baseline = cshm(cuboctahedron.vertices, cuboctahedron.vertices, n_random_inits=2)
    result = cshm(permuted, cuboctahedron.vertices, n_random_inits=2)

    np.testing.assert_allclose(result["cshm"], baseline["cshm"], atol=1e-8)


def test_cshm_increases_with_radial_noise_for_cube():
    cube = get_polyhedron("cube")
    rng = np.random.default_rng(23)
    noise = rng.normal(size=cube.vertices.shape)
    noise -= np.sum(noise * cube.vertices, axis=1, keepdims=True) * cube.vertices

    values = []
    for sigma in (0.02, 0.05, 0.10):
        distorted = cube.vertices + sigma * noise
        result = classify_shell(distorted, n_random_inits=4, topology_match=False)
        assert result["primary_label"] == "cube"
        values.append(result["cshm_value"])

    assert values[0] < values[1] < values[2]


def test_classify_shell_default_is_json_safe():
    cube = get_polyhedron("cube")
    result = classify_shell(cube.vertices, n_random_inits=1)

    json.dumps(result)
    assert "faces" not in result["topology"]
    assert "edges" not in result["topology"]
    assert "topology" not in result["core"] or "faces" not in result["core"]["topology"]


def test_classify_shell_can_include_rich_topology():
    cube = get_polyhedron("cube")
    result = classify_shell(cube.vertices, n_random_inits=1, include_topology=True)

    assert result["topology"]["faces"]
    assert result["core"]["topology"]["edges"]


def test_topology_gate_keeps_octahedron_candidate_specific():
    octahedron = get_polyhedron("octahedron")
    signature = topology_signature(octahedron.vertices)
    result = classify_shell(octahedron.vertices, n_random_inits=2)

    assert signature["face_signature"] == {3: 8}
    assert signature["edge_count"] == 12
    assert result["topology"]["gate"] == "matched"
    assert result["topology"]["candidate_names"] == ["octahedron"]
    assert result["primary_label"] == "octahedron"


@pytest.mark.parametrize(
    "case_name, ideal_name, expected_modifier",
    [
        ("DAP-4 BX6", "octahedron", "clean"),
        ("DAP-4 AX12", "cuboctahedron", "clean"),
        ("EAP-4 AX11", "tricapped_cube", "clean"),
        ("PEP/SY/MPEP/HPEP BX10", "bicapped_square_antiprism", "clean"),
    ],
)
def test_mix_regression_reference_labels(case_name, ideal_name, expected_modifier):
    """Pin the selected MIX labels against ideal reference shells.

    The production CIF-to-fragment extraction happens downstream in MatterVis;
    these cases pin the labels expected once the fragment shell reaches the new
    CShM classifier. Optional example CIFs are checked below when available.
    """
    poly = get_polyhedron(ideal_name)
    assert poly is not None, f"{case_name}: missing registered ideal {ideal_name}"
    result = classify_shell(poly.vertices, n_random_inits=2)
    assert result["primary_label"] == ideal_name
    assert result["label_modifier"] == expected_modifier


def test_sy_bx10_decomposes_to_bicapped_cube():
    result = classify_shell(SY_BX10_UNIT, n_random_inits=4)

    assert result["primary_label"] == "bicapped_cube"
    # Coordination-centered core fitting does not re-subtract the core
    # centroid, so the cube CShM sits above DISTORTED_CSHM.
    assert result["label_modifier"] == "irregular"
    assert result["label_source"] == "registered"
    assert result["core"]["prototype"] == "cube"
    assert result["core"]["cshm"] == pytest.approx(4.16, abs=0.1)
    assert len(result["residuals"]) == 2
    assert {res["role"] for res in result["residuals"]} <= {"face_cap", "off_axis_cap"}


def test_eap4_ax11_decomposes_to_tricapped_cube():
    # The competing dodecahedron core fit reaches its global CShM from about
    # 21 % of random starts (7.3 or 8.2 local minima otherwise), so 4 starts
    # left the label to the rotation stream. With 48 starts a stream misses it
    # with probability about 0.79**47 ~ 1e-5; the cube core needs far fewer.
    result = classify_shell(EAP4_AX11_UNIT, n_random_inits=48, top_k=0)

    assert result["primary_label"] == "tricapped_cube"
    assert result["core"]["prototype"] == "cube"
    assert len(result["residuals"]) == 3
    assert {res["role"] for res in result["residuals"]} <= {"face_cap", "off_axis_cap"}

    # The coordination-centered cube core is close to a competing
    # dodecahedron residual description, so the modifier is ambiguous.
    best = result["alternatives"][0]
    competitor = next(
        alt
        for alt in result["alternatives"]
        if alt["core"]["prototype"] == "dodecahedron"
    )
    assert competitor["primary_label"] == "dodecahedron + 3 face_cap"
    # The competitor's core sits at the optimum of a high-restart reference
    # fit (same framing: unit directions about the ligand centroid). 1e-5 CShM
    # units is about ten times the ICP stopping tolerance (100 * 1e-7 / 8).
    unit = EAP4_AX11_UNIT - EAP4_AX11_UNIT.mean(axis=0)
    unit /= np.linalg.norm(unit, axis=1)[:, None]
    reference = cshm_fit(
        unit[competitor["core"]["indices"]],
        ideal_polyhedra_for_cn(8)["dodecahedron"],
        n_random_inits=512,
        random_seed=1,
    )
    assert competitor["core"]["cshm"] == pytest.approx(
        reference["cshm"], abs=1e-5, rel=0.0
    )
    # Both descriptions are within the ambiguity margin of each other and
    # both are poor (above DISTORTED_CSHM) but bounded fits (scores 3.25, 3.27).
    assert best["score"] <= competitor["score"]
    assert competitor["score"] - best["score"] < AMBIGUOUS_GAP
    assert DISTORTED_CSHM <= best["score"] <= 3.3
    assert competitor["score"] <= 3.3
    assert result["label_modifier"] == "ambiguous"


def test_dap4_ax12_keeps_rigid_cuboctahedron_at_k0():
    cuboctahedron = get_polyhedron("cuboctahedron")
    result = classify_shell(cuboctahedron.vertices, n_random_inits=2)

    assert result["primary_label"] == "cuboctahedron"
    assert result["core"]["prototype"] == "cuboctahedron"
    assert result["diagnostics"]["k_used"] == 0
    assert result["residuals"] == []


def test_ad_hoc_label_when_residual_roles_unusual():
    cube = get_polyhedron("cube")
    shell = np.vstack([cube.vertices, np.array([[0.0, 0.0, 1.0]])])
    result = classify_shell(shell, n_random_inits=2)

    assert result["core"]["prototype"] == "cube"
    assert result["label_source"] == "ad_hoc"
    assert "cube" in result["primary_label"]
    assert result["structural_description"]


def test_search_mode_evaluates_greedy_for_k4():
    octahedron = get_polyhedron("octahedron")
    extra = np.array(
        [[1.0, 1.0, 0.0], [-1.0, 1.0, 0.0], [1.0, -1.0, 0.0], [-1.0, -1.0, 0.0]],
        dtype=float,
    )
    shell = np.vstack([octahedron.vertices, extra])
    result = classify_shell(shell, n_random_inits=1, max_strip=4, top_k=0)

    assert "greedy_2swap" in result["diagnostics"]["search_modes_evaluated"]
    assert any(
        alt["diagnostics"]["k_used"] == 4
        and alt["diagnostics"]["search_mode"] == "greedy_2swap"
        for alt in result["alternatives"]
    )


def test_optional_cif_fixtures_are_available_for_manual_regression():
    cif_data_dir = os.path.normpath(
        os.path.join(os.path.dirname(__file__), "..", "..", "data", "cif")
    )
    required = [
        "DAP-4.cif",
        "298k-SY.cif",
        "298k-PEP.cif",
        "298K-MPEP.cif",
        "298k-HPEP.cif",
    ]
    missing = [name for name in required if not os.path.exists(os.path.join(cif_data_dir, name))]
    if missing:
        pytest.skip(f"optional MIX CIF fixtures are not installed: {missing}")
    for name in required:
        assert os.path.getsize(os.path.join(cif_data_dir, name)) > 0

def _rotate_about_z(point, deg):
    theta = np.deg2rad(deg)
    cosine, sine = np.cos(theta), np.sin(theta)
    x, y, z = point
    return np.array([cosine * x - sine * y, sine * x + cosine * y, z])


def test_cshm_distinguishes_coordination_and_centroid_centered_seesaw():
    """Public cshm stays centroid-centered; classify_shell is coordination-centered."""
    seesaw = get_polyhedron("seesaw")
    centroid = seesaw.vertices.mean(axis=0)
    assert np.linalg.norm(centroid) == pytest.approx(0.25, abs=1e-8)

    rotated = seesaw.vertices.copy()
    rotated[0] = _rotate_about_z(rotated[0], 8.0)

    centroid_metric = cshm(rotated, seesaw.vertices, n_random_inits=8)
    coordination_metric = cshm(
        rotated,
        seesaw.vertices,
        center=np.zeros(3),
        center_at_centroid=False,
        n_random_inits=8,
    )
    assert centroid_metric["centering"] == "centroid"
    assert coordination_metric["centering"] == "coordination"
    assert centroid_metric["cshm"] == pytest.approx(0.136, abs=0.002)
    assert coordination_metric["cshm"] == pytest.approx(0.244, abs=0.002)
    # Fitting pre-normalized coordination directions must not recenter.
    direct = cshm_fit(rotated, seesaw.vertices, n_random_inits=8)
    assert direct["cshm"] == pytest.approx(coordination_metric["cshm"], abs=1e-12)

    ligands = seesaw.vertices.copy()
    metal = np.array([0.15, 0.0, 0.0])
    centroid_shifted = cshm(
        ligands, seesaw.vertices, center=metal, center_at_centroid=True, n_random_inits=8
    )
    # Default public path recenters after the caller has already projected
    # about the metal, which is the historical (incorrect for seesaw) path.
    from molcrys_kit.analysis.shape import _unit_sphere

    projected = _unit_sphere(ligands, center=metal)
    historical = cshm(projected, seesaw.vertices, n_random_inits=8)
    coordination_shifted = cshm(
        ligands, seesaw.vertices, center=metal, center_at_centroid=False, n_random_inits=8
    )
    assert historical["cshm"] == pytest.approx(0.022, abs=0.002)
    assert coordination_shifted["cshm"] == pytest.approx(1.829, abs=0.002)
    # The default wrapper is still centroid-centered even if a metal centre
    # is supplied; that argument only applies when center_at_centroid=False.
    assert centroid_shifted["cshm"] == pytest.approx(0.0, abs=1e-8)

    classified = classify_shell(ligands, center=metal, n_random_inits=8)
    assert classified["diagnostics"]["cshm_centering"] == "coordination"
    assert classified["cshm_value"] == pytest.approx(1.829, abs=0.002)


def _cshm_for(result, name):
    for alt in result["alternatives"]:
        if alt["core"]["prototype"] == name:
            return float(alt["core"]["cshm"])
    raise AssertionError(f"{name} missing from alternatives: {result['alternatives']}")


def test_d2d_buckle_stays_square_planar():
    """A 0.01 Å D2d buckle must not be hard-filtered away from square_planar."""
    dz = 0.01
    coords = np.array(
        [[2.0, 0.0, dz], [-2.0, 0.0, dz], [0.0, 2.0, -dz], [0.0, -2.0, -dz]],
        dtype=float,
    )
    result = classify_shell(coords, center=np.zeros(3), n_random_inits=8, top_k=0)
    assert result["eta_plane"] == pytest.approx(0.007, abs=0.001)
    assert result["primary_label"] == "square_planar"
    assert set(result["topology"]["candidate_names"]) == {
        "square_planar",
        "tetrahedron",
        "seesaw",
    }
    cshm_sp = _cshm_for(result, "square_planar")
    cshm_seesaw = _cshm_for(result, "seesaw")
    assert cshm_sp == pytest.approx(0.0025, abs=0.0005)
    assert cshm_sp < 0.05
    assert cshm_seesaw > 1.0
    assert cshm_sp < cshm_seesaw / 100.0
    assert eta_plane(coords) == pytest.approx(result["eta_plane"])


def test_one_ligand_out_of_plane_stays_square_planar():
    """A 0.05 Å one-ligand out-of-plane displacement stays square_planar."""
    coords = np.array(
        [[2.0, 0.0, 0.05], [-2.0, 0.0, 0.0], [0.0, 2.0, 0.0], [0.0, -2.0, 0.0]],
        dtype=float,
    )
    result = classify_shell(coords, center=np.zeros(3), n_random_inits=8, top_k=0)
    assert result["primary_label"] == "square_planar"
    assert set(result["topology"]["candidate_names"]) == {
        "square_planar",
        "tetrahedron",
        "seesaw",
    }
    cshm_sp = _cshm_for(result, "square_planar")
    cshm_seesaw = _cshm_for(result, "seesaw")
    assert cshm_sp < 0.05
    assert cshm_seesaw > 1.0
    assert cshm_sp < cshm_seesaw / 100.0
