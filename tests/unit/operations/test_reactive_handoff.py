"""Handoff contract, writer interface, and the example writer and NEB driver.

All structures are synthetic test geometries. The Lennard-Jones runs check
the workflow and its failure states; their energies have no physical meaning.
"""

import dataclasses
import importlib.util
import json
import sys
from pathlib import Path
from urllib.parse import quote, unquote

import numpy as np
import pytest
from ase import Atoms
from ase.calculators.calculator import Calculator, all_changes
from ase.constraints import FixAtoms

from molcrys_kit.io import (
    available_neb_input_writers,
    register_neb_input_writer,
    write_neb_input,
)
from molcrys_kit.io import neb_input as neb_input_module
from molcrys_kit.operations import (
    BondChange,
    ReactiveHandoffError,
    ReactiveHandoffFormatError,
    ReactiveHandoffVersionError,
    ReactivePathConfig,
    RigidGroup,
    check_reactive_bond_invariant,
    interpolate_reactive_path,
    reactive_path_from_ase_images,
    reactive_path_to_ase_images,
    read_reactive_path_trajectory,
    write_reactive_path_trajectory,
)
from molcrys_kit.structures.crystal import MolecularCrystal

EXAMPLES = Path(__file__).resolve().parents[3] / "examples"
DRIVER_PATH = EXAMPLES / "reactive_neb_driver.py"
EXAMPLE_WRITER_PATH = EXAMPLES / "neb_input_cp2k.py"
CELL = np.array([[10.0, 0.0, 0.0], [1.5, 9.0, 0.0], [0.5, 0.7, 8.0]])


@pytest.fixture(scope="module")
def driver():
    spec = importlib.util.spec_from_file_location("reactive_neb_driver", DRIVER_PATH)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    yield module
    sys.modules.pop(spec.name, None)


@pytest.fixture
def clean_writer_registry(monkeypatch):
    """Each test sees an empty registry and leaves none of its writers behind."""
    monkeypatch.setattr(neb_input_module, "_REGISTERED_WRITERS", {})


@pytest.fixture
def example_writer(clean_writer_registry):
    """The engine writer under ``examples/``, loaded by path and registered."""
    spec = importlib.util.spec_from_file_location("neb_input_cp2k", EXAMPLE_WRITER_PATH)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    module.register_cp2k_writer()
    return module


def _path_result(n_images=5, include_endpoints=True):
    """Plain interpolator result: a permuted product and a face-crossing atom."""
    symbols = ["N", "C", "F", "H", "O", "S", "Cl"]
    start = np.array(
        [
            [9.0, 5.0, 5.0],
            [9.0, 6.2, 5.0],
            [8.2, 5.0, 5.4],
            [9.8, 5.0, 5.0],
            [1.8, 5.0, 5.0],
            [1.8, 3.4, 5.0],
            [2.8, 5.0, 5.5],
        ]
    )
    target = start.copy()
    target[3] = [0.85, 5.0, 5.0]
    frames = []
    for positions in (start, target):
        atoms = Atoms(symbols, positions=positions, cell=CELL, pbc=True)
        atoms.set_array("atom_id", np.arange(7))
        atoms.set_array("molecule_index", np.array([0, 0, 0, 0, 1, 1, 1]))
        frames.append(atoms)
    permutation = np.array([4, 5, 6, 3, 0, 1, 2])
    product = MolecularCrystal.from_ase_atoms(frames[1][permutation])
    inverse = tuple(int(np.where(permutation == index)[0][0]) for index in range(7))
    return interpolate_reactive_path(
        MolecularCrystal.from_ase_atoms(frames[0]),
        product,
        rigid_groups=[RigidGroup((0, 1, 2), "donor"), RigidGroup((4, 5, 6), "acceptor")],
        product_index_by_reactant=inverse,
        bond_changes=[BondChange(0, 3, True, False), BondChange(3, 4, False, True)],
        config=ReactivePathConfig(n_images=n_images, include_endpoints=include_endpoints),
    )


# -- export / import ---------------------------------------------------------


@pytest.mark.parametrize("suffix", [".extxyz", ".traj"])
def test_round_trip_keeps_mapping_bond_changes_state_and_lambda(tmp_path, suffix):
    result = _path_result()
    target = write_reactive_path_trajectory(
        result,
        tmp_path / f"band{suffix}",
        charge=0,
        multiplicity=1,
        provenance={"label": "synthetic", "note": 'quotes " and = survive'},
    )
    handoff = read_reactive_path_trajectory(target)

    assert handoff.version == "1.0"
    assert (handoff.charge, handoff.multiplicity) == (0, 1)
    assert handoff.electronic_state["n_electrons"] == 64
    assert handoff.bond_changes == (
        BondChange(0, 3, True, False),
        BondChange(3, 4, False, True),
    )
    assert handoff.result.product_index_by_reactant == result.product_index_by_reactant
    assert handoff.result.product_index_by_reactant != tuple(range(7))
    assert handoff.result.product_image_shifts == result.product_image_shifts
    assert handoff.result.product_image_shifts[3] == (1, 0, 0)
    np.testing.assert_allclose(handoff.lambdas, [0.0, 0.25, 0.5, 0.75, 1.0])
    assert handoff.provenance["user"]["note"] == 'quotes " and = survive'
    assert handoff.provenance["generator_schema"] == "molcrys_kit.reactive_path.v2"
    assert len(handoff.provenance["path_sha256"]) == 64

    expected = json.loads(json.dumps(result.metadata))
    restored = dict(handoff.result.metadata)
    assert restored.pop("electronic_state")["charge"] == 0
    assert restored == expected

    for index, (frame, original) in enumerate(zip(handoff.images, result.images)):
        np.testing.assert_allclose(frame.positions, original.positions, atol=1e-7)
        np.testing.assert_allclose(frame.cell, CELL, atol=1e-7)
        assert frame.get_chemical_symbols() == original.get_chemical_symbols()
        assert frame.info["path_image_index"] == index
        assert frame.info["path_image_count"] == 5
        assert frame.info["charge"] == 0 and frame.info["multiplicity"] == 1
    if suffix == ".extxyz":
        np.testing.assert_array_equal(
            handoff.images[0].arrays["product_index"], result.product_index_by_reactant
        )
        np.testing.assert_array_equal(handoff.images[0].arrays["reactant_index"], np.arange(7))
        np.testing.assert_array_equal(handoff.images[0].arrays["atom_id"], np.arange(7))

    # A written band can be written again without the generator result.
    again = write_reactive_path_trajectory(handoff.images, tmp_path / f"again{suffix}")
    assert read_reactive_path_trajectory(again).result.metadata == handoff.result.metadata


def test_export_is_deterministic_and_does_not_modify_the_result():
    result = _path_result()
    before = json.dumps(result.metadata, sort_keys=True)
    first = reactive_path_to_ase_images(result, charge=0, multiplicity=1)
    second = reactive_path_to_ase_images(result, charge=0, multiplicity=1)
    assert json.dumps(result.metadata, sort_keys=True) == before
    assert "mck_handoff_payload" not in result.images[0].info
    for left, right in zip(first, second):
        assert left.info == right.info


def test_export_needs_a_declared_and_possible_electronic_state():
    result = _path_result()
    with pytest.raises(ReactiveHandoffError, match="must be declared"):
        reactive_path_to_ase_images(result)
    with pytest.raises(ReactiveHandoffError, match="must be declared"):
        reactive_path_to_ase_images(result, charge=0)
    with pytest.raises(ReactiveHandoffError, match="parity"):
        reactive_path_to_ase_images(result, charge=0, multiplicity=2)
    assert reactive_path_to_ase_images(result, charge=1, multiplicity=2)[0].info["charge"] == 1
    result.metadata["electronic_state"] = {"charge": 0, "multiplicity": 1}
    with pytest.raises(ReactiveHandoffError, match="contradicts"):
        reactive_path_to_ase_images(result, charge=2)


def _images():
    return reactive_path_to_ase_images(_path_result(), charge=0, multiplicity=1)


def test_reader_refuses_unknown_versions():
    images = _images()
    for image in images:
        image.info["mck_handoff_version"] = "2.0"
    with pytest.raises(ReactiveHandoffVersionError, match="major version 1"):
        reactive_path_from_ase_images(images)
    images = _images()
    for image in images:
        image.info["mck_handoff_schema"] = "another.schema"
    with pytest.raises(ReactiveHandoffVersionError, match="unknown handoff schema"):
        reactive_path_from_ase_images(images)


def _drop_payload(images):
    del images[1].info["mck_handoff_payload"]


def _corrupt_payload(images):
    for image in images:
        image.info["mck_handoff_payload"] = "%7Bnot-json"


def _strip_mapping(images):
    _edit_payload(images, lambda payload: payload.pop("atom_mapping"))


def _reorder(images):
    images[1], images[2] = images[2], images[1]


def _change_cell(images):
    images[2].set_cell(CELL * 1.02, scale_atoms=False)


def _change_charge(images):
    images[3].info["charge"] = 2


def _drop_image(images):
    del images[-1]


def _break_array(images):
    images[0].arrays["product_index"][:] = np.arange(7)


def _bare(images):
    for image in images:
        image.info.clear()


@pytest.mark.parametrize(
    "damage, message",
    [
        (_drop_payload, "encoded JSON object"),
        (_corrupt_payload, "not valid JSON"),
        (_strip_mapping, "atom_mapping"),
        (_reorder, "path_image_index"),
        (_change_cell, "fixed-cell"),
        (_change_charge, r"info\['charge'\] = 2 disagrees"),
        (_drop_image, "declares 5 images"),
        (_break_array, r"arrays\['product_index'\] disagrees"),
        (_bare, "no reactive handoff schema"),
    ],
)
def test_reader_refuses_malformed_payloads(damage, message):
    images = _images()
    damage(images)
    with pytest.raises(ReactiveHandoffFormatError, match=message):
        reactive_path_from_ase_images(images)


def _edit_payload(images, edit):
    payload = json.loads(unquote(images[0].info["mck_handoff_payload"]))
    edit(payload)
    for image in images:
        image.info["mck_handoff_payload"] = quote(json.dumps(payload), safe="")


def _edit_image_record(image, **changes):
    record = json.loads(unquote(image.info["mck_handoff_image"]))
    record.update(changes)
    image.info["mck_handoff_image"] = quote(json.dumps(record), safe="")


def _set_info(index, key, value):
    def damage(images):
        images[index].info[key] = value

    return damage


def _set_array(index, key, row, value):
    def damage(images):
        images[index].arrays[key][row] = value

    return damage


def _set_path(key, value):
    return lambda images: _edit_payload(images, lambda payload: payload["path"].update({key: value}))


@pytest.mark.parametrize(
    "damage, field",
    [
        (_set_info(2, "charge", 1), r"image 2: info\['charge'\]"),
        (_set_info(4, "multiplicity", 3), r"image 4: info\['multiplicity'\]"),
        (_set_info(1, "path_image_index", 3), r"image 1: info\['path_image_index'\]"),
        (_set_info(0, "path_image_count", 6), r"image 0: info\['path_image_count'\]"),
        (_set_info(3, "path_kind", "kinematic"), r"image 3: info\['path_kind'\]"),
        (_set_info(2, "path_lambda", 0.55), r"image 2: mck_handoff_image lambda"),
        (_set_array(1, "reactant_index", 0, 5), r"image 1: arrays\['reactant_index'\]"),
        (_set_array(3, "product_index", 0, 0), r"image 3: arrays\['product_index'\]"),
        (_set_array(4, "product_image_shift", 2, 1), r"image 4: arrays\['product_image_shift'\]"),
        (lambda images: _edit_image_record(images[2], image_index=1), "image 2: mck_handoff_image image_index"),
        (
            lambda images: _edit_payload(
                images, lambda payload: payload["electronic_state"].update(charge=1)
            ),
            r"electronic_state\.charge",
        ),
        (
            lambda images: _edit_payload(
                images, lambda payload: payload["electronic_state"].update(multiplicity=3)
            ),
            r"electronic_state\.multiplicity",
        ),
        (_set_path("product_index_by_reactant", list(range(7))), r"path\.product_index_by_reactant"),
        (_set_path("product_image_shifts", [[0, 0, 0]] * 7), r"path\.product_image_shifts"),
        (_set_path("bond_changes", []), r"path\.bond_changes"),
        (_set_path("bond_scale", 1.3), r"path\.bond_scale"),
    ],
)
def test_reader_names_every_contradicting_duplicate(damage, field):
    images = _images()
    reactive_path_from_ase_images(images)
    damage(images)
    with pytest.raises(ReactiveHandoffFormatError, match=field):
        reactive_path_from_ase_images(images)


def _set_bond_changes(payload, changes):
    payload["bond_changes"] = changes
    payload["path"]["bond_changes"] = changes


@pytest.mark.parametrize("count", [None, True, 64, 65.5])
def test_reader_checks_electrons_against_atomic_numbers_and_charge(count):
    images = reactive_path_to_ase_images(_path_result(), charge=-1, multiplicity=2)

    def edit(payload):
        state = payload["electronic_state"]
        assert state["n_electrons"] == 65
        if count is None:
            del state["n_electrons"]
        else:
            state["n_electrons"] = count

    _edit_payload(images, edit)
    with pytest.raises(ReactiveHandoffFormatError, match=r"electronic_state\.n_electrons"):
        reactive_path_from_ase_images(images)


def test_import_and_export_refuse_shifts_along_nonperiodic_axes():
    result = _path_result()
    images = reactive_path_to_ase_images(result, charge=0, multiplicity=1)
    for frame in [*result.images, *images]:
        frame.pbc = (True, True, False)
    shifts = [list(row) for row in result.product_image_shifts]
    shifts[3][2] = -1
    result.product_image_shifts = tuple(tuple(row) for row in shifts)
    result.metadata["product_image_shifts"] = shifts

    def edit(payload):
        payload["atom_mapping"]["product_image_shifts"] = shifts
        payload["path"]["product_image_shifts"] = shifts

    _edit_payload(images, edit)
    for image in images:
        image.arrays["product_image_shift"][:] = shifts
    with pytest.raises(ReactiveHandoffFormatError, match="product_image_shifts.*non-periodic axis 2"):
        reactive_path_from_ase_images(images)
    with pytest.raises(ReactiveHandoffFormatError, match="product_image_shifts.*non-periodic axis 2"):
        reactive_path_to_ase_images(result, charge=0, multiplicity=1)


@pytest.mark.parametrize(
    "before, after, problem", [(True, False, "duplicate"), (False, True, "contradictory")]
)
def test_import_and_export_refuse_repeated_unordered_bond_pairs(before, after, problem):
    result = _path_result()
    images = reactive_path_to_ase_images(result, charge=0, multiplicity=1)
    repeats = [
        *result.metadata["bond_changes"],
        {"atoms": [3, 0], "reactant_bonded": before, "product_bonded": after},
    ]
    _edit_payload(images, lambda payload: _set_bond_changes(payload, repeats))
    result.metadata["bond_changes"] = repeats
    message = rf"bond_changes.*{problem}.*\(0, 3\)"
    with pytest.raises(ReactiveHandoffFormatError, match=message):
        reactive_path_from_ase_images(images)
    with pytest.raises(ReactiveHandoffFormatError, match=message):
        reactive_path_to_ase_images(result, charge=0, multiplicity=1)


def test_bond_invariant_reports_undeclared_changes():
    images = _images()
    assert check_reactive_bond_invariant(images)["satisfied"]
    images[2].positions[1, 1] += 2.5  # atom 1 leaves both of its neighbours
    report = check_reactive_bond_invariant(images)
    assert not report["satisfied"]
    assert report["images"][2]["undeclared_broken"] == [[0, 1], [1, 2]]
    assert report["images"][1]["undeclared_broken"] == []
    # Leaving a declared pair out of the list turns it into a violation.
    partial = check_reactive_bond_invariant(
        _images(), [BondChange(0, 3, True, False)], bond_scale=1.0
    )
    assert any("[3, 4]" in line for line in partial["violations"])


# -- engine-neutral input writer --------------------------------------------


def _plain_writer(handoff, directory, *, tag):
    target = directory / "deck.txt"
    target.write_text(
        f"{tag} q={handoff.charge} m={handoff.multiplicity} n={len(handoff.images)}\n",
        encoding="utf-8",
    )
    return [target]


def test_package_ships_no_engine_writer(tmp_path, clean_writer_registry):
    """The core interface names no external code; a writer has to be registered."""
    assert available_neb_input_writers() == ()
    with pytest.raises(ValueError, match="no input writer"):
        write_neb_input(_images(), tmp_path, engine="any-code")
    import molcrys_kit.io as io_package

    assert not [name for name in io_package.__all__ if "cp2k" in name.lower()]


def test_writer_interface_is_engine_neutral(tmp_path, clean_writer_registry):
    register_neb_input_writer("test-code", _plain_writer)
    assert available_neb_input_writers() == ("test-code",)
    (deck,) = write_neb_input(_images(), tmp_path / "other", engine="test-code", tag="x")
    assert deck.read_text(encoding="utf-8") == "x q=0 m=1 n=5\n"
    with pytest.raises(ValueError, match="already exists"):
        register_neb_input_writer("test-code", _plain_writer)
    register_neb_input_writer("test-code", _plain_writer, overwrite=True)
    with pytest.raises(TypeError):
        register_neb_input_writer("broken", "not callable")
    # Images without a declared charge and multiplicity never reach a writer.
    with pytest.raises(ReactiveHandoffFormatError):
        write_neb_input(_path_result().images, tmp_path, engine="test-code", tag="x")


def test_example_engine_writer_dry_run(tmp_path, example_writer):
    images = _images()
    written = write_neb_input(images, tmp_path, engine="cp2k", project="band", k_spring=0.02)
    assert written[0].name == "band.inp" and len(written) == 1 + len(images)
    deck = example_writer.read_cp2k_band_input(written[0])
    assert deck["run_type"] == "BAND" and deck["band_type"] == "CI-NEB"
    assert deck["number_of_replica"] == len(images) == len(deck["replica_files"])
    assert deck["charge"] == 0 and deck["multiplicity"] == 1 and deck["uks"] is False
    assert deck["periodic"] == "XYZ"
    assert deck["basis_set_file"] == "BASIS_MOLOPT"
    assert deck["potential_file"] == "GTH_POTENTIALS"
    np.testing.assert_allclose(deck["cell"], images[0].cell, atol=1e-9)
    assert deck["symbols"] == images[0].get_chemical_symbols()
    assert deck["kinds"] == sorted(set(deck["symbols"]))
    np.testing.assert_allclose(deck["positions"], images[0].positions, atol=1e-9)
    for symbols, positions, image in zip(
        deck["replica_symbols"], deck["replica_positions"], images
    ):
        assert symbols == image.get_chemical_symbols()
        np.testing.assert_allclose(positions, image.positions, atol=1e-9)
    text = written[0].read_text(encoding="utf-8")
    assert "ALIGN_FRAMES .FALSE." in text and "K_SPRING 0.02000000" in text


def test_example_engine_writer_carries_an_open_shell_state(tmp_path, example_writer):
    images = reactive_path_to_ase_images(_path_result(), charge=-1, multiplicity=2)
    deck = example_writer.read_cp2k_band_input(
        write_neb_input(images, tmp_path, engine="cp2k")[0]
    )
    assert (deck["charge"], deck["multiplicity"], deck["uks"]) == (-1, 2, True)


@pytest.mark.parametrize(
    "damage, status, message",
    [
        ("two_images", "missing_endpoints", "at least three images"),
        ("interior_only", "missing_endpoints", "declared endpoints at 0 and 1"),
        ("reactant", "broken_constraint", "not in its reactant state"),
        ("product", "broken_constraint", "not in its product state"),
    ],
)
def test_neb_consumers_refuse_invalid_bands(tmp_path, driver, example_writer, damage, status, message):
    if damage in {"two_images", "interior_only"}:
        result = _path_result(
            n_images=2 if damage == "two_images" else 3,
            include_endpoints=damage != "interior_only",
        )
        images = reactive_path_to_ase_images(result, charge=0, multiplicity=1)
    else:
        images = _images()
        if damage == "reactant":
            images[0].positions[3] = images[-1].positions[3]
        else:
            images[-1].positions[3] = images[0].positions[3]

    def unused_calculator(*args, **kwargs):
        pytest.fail("an invalid band cannot invoke a calculator")

    # The generic handoff still imports and exports these paths.
    source = read_reactive_path_trajectory(
        write_reactive_path_trajectory(images, tmp_path / "source.extxyz")
    )
    with pytest.raises(ReactiveHandoffFormatError, match=message):
        write_neb_input(source, tmp_path / "cp2k", engine="cp2k")
    assert not list((tmp_path / "cp2k").iterdir())
    report = driver.run_neb(source, calculator=unused_calculator, workdir=tmp_path / "ase")
    assert report.status == status and message in report.message
    assert not report.steps and report.barrier_forward_eV is None


@pytest.mark.parametrize(
    "damage, message",
    [
        ("fixed_atoms", "ASE image constraints"),
        ("formal_charges", r"electronic_state\.reactant.*site-specific"),
        ("radical_sites", r"electronic_state\.product.*radical sites"),
        ("initial_moments", "initial atomic charges or magnetic moments"),
        ("spin_override", "conflicts with the declared electronic state"),
    ],
)
def test_cp2k_refuses_state_or_constraints_it_cannot_write(
    tmp_path, driver, example_writer, damage, message
):
    images = _images()
    options = {}
    if damage == "fixed_atoms":
        images[2].set_constraint(FixAtoms(indices=[0]))
    elif damage == "formal_charges":
        images, _ = driver.build_synthetic_example()
    elif damage == "radical_sites":
        _edit_payload(
            images,
            lambda payload: payload["electronic_state"].update(
                unrestricted=True, product={"radical_sites": [0, 1]}
            ),
        )
    elif damage == "initial_moments":
        images[-1].set_initial_magnetic_moments([0, 0, 0, 0, 1, 0, 0])
    else:
        images = reactive_path_to_ase_images(_path_result(), charge=-1, multiplicity=2)
        options["unrestricted"] = False

    existing = tmp_path / "reactive_band.inp"
    existing.write_bytes(b"existing deck")
    with pytest.raises(ValueError, match=message):
        write_neb_input(images, tmp_path, engine="cp2k", **options)
    assert list(tmp_path.iterdir()) == [existing]
    assert existing.read_bytes() == b"existing deck"


# -- reference driver --------------------------------------------------------


def test_driver_converges_logs_and_reports(tmp_path, driver):
    images, settings = driver.build_synthetic_example()
    band = write_reactive_path_trajectory(images, tmp_path / "initial.extxyz")
    report = driver.run_neb(band, calculator="lj", workdir=tmp_path / "run", settings=settings)
    assert report.status == "converged" and report.converged
    report.raise_for_status()
    assert report.calculator == "lj" and (report.charge, report.multiplicity) == (0, 1)
    assert report.n_images == 7 and report.fmax_criterion == settings.fmax
    assert report.final_fmax <= settings.fmax
    assert 0 < report.highest_image < 6
    assert report.barrier_forward_eV > 0 and report.barrier_reverse_eV > 0
    assert report.bond_invariant["satisfied"]
    assert report.path_sha256 == reactive_path_from_ase_images(images).provenance["path_sha256"]

    log = json.loads(Path(report.log_path).read_text(encoding="utf-8"))
    assert log["report"]["status"] == "converged"
    assert log["settings"]["calculator_parameters"] == settings.calculator_parameters
    assert len(log["steps"]) == report.steps > 1
    for step in log["steps"]:
        assert len(step["energies_eV"]) == len(step["max_forces_eV_per_A"]) == 7
    assert log["steps"][-1]["band_fmax_eV_per_A"] < log["steps"][0]["band_fmax_eV_per_A"]

    stored = read_reactive_path_trajectory(report.band_path)
    assert stored.bond_changes == reactive_path_from_ase_images(images).bond_changes
    assert stored.images[3].info["neb_energy_eV"] == pytest.approx(report.energies_eV[3])
    fixed = list(settings.fixed_atoms)
    np.testing.assert_allclose(stored.images[3].positions[fixed], images[3].positions[fixed], atol=1e-7)
    summary = (tmp_path / "run" / "neb_report.txt").read_text(encoding="utf-8")
    assert "forward barrier" in summary and "total charge: 0" in summary

    repeat = driver.run_neb(band, calculator="lj", workdir=tmp_path / "repeat", settings=settings)
    repeated = json.loads(Path(repeat.log_path).read_text(encoding="utf-8"))
    assert repeated["steps"] == log["steps"] and repeated["report"] == log["report"]


def test_driver_reports_unconverged_and_restarts(tmp_path, driver):
    images, settings = driver.build_synthetic_example()
    short = dataclasses.replace(settings, max_steps=2)
    first = driver.run_neb(images, calculator="lj", workdir=tmp_path, settings=short)
    assert first.status == "unconverged" and first.barrier_forward_eV is None
    assert "no barrier" in first.summary()
    with pytest.raises(driver.NEBUnconvergedError):
        first.raise_for_status()
    resumed = driver.run_neb(
        images, calculator="lj", workdir=tmp_path, settings=settings, restart=True
    )
    assert resumed.status == "converged" and resumed.restarts == 1
    assert resumed.steps > first.steps
    reference = driver.run_neb(
        images, calculator="lj", workdir=tmp_path / "reference", settings=settings
    )
    assert resumed.barrier_forward_eV == pytest.approx(reference.barrier_forward_eV, abs=2e-3)


def test_driver_names_a_broken_constraint(tmp_path, driver):
    images, settings = driver.build_synthetic_example()
    images[3].positions[6, 1] += 2.5  # the spectator bond breaks in one image
    report = driver.run_neb(images, calculator="lj", workdir=tmp_path, settings=settings)
    assert report.status == "broken_constraint"
    assert not report.bond_invariant["satisfied"]
    assert "undeclared bonds broken" in report.message
    assert report.barrier_forward_eV is None
    with pytest.raises(driver.NEBConstraintError):
        report.raise_for_status()


def test_driver_names_a_calculator_error(tmp_path, driver):
    class Failing(Calculator):
        implemented_properties = ["energy", "forces"]

        def calculate(self, atoms=None, properties=("energy",), system_changes=all_changes):
            raise RuntimeError("SCF did not converge")

    seen = []

    def factory(state, **parameters):
        seen.append((state.charge, state.multiplicity))
        return Failing()

    images, settings = driver.build_synthetic_example()
    report = driver.run_neb(images, calculator=factory, workdir=tmp_path, settings=settings)
    assert report.status == "calculator_error"
    assert "SCF did not converge" in report.message
    assert seen and set(seen) == {(0, 1)}
    with pytest.raises(driver.NEBCalculatorError):
        report.raise_for_status()
    assert json.loads(Path(report.log_path).read_text(encoding="utf-8"))["report"]["status"] == (
        "calculator_error"
    )


# -- review findings ---------------------------------------------------------


def test_driver_reports_no_barrier_without_declared_endpoints(tmp_path, driver):
    interior = reactive_path_to_ase_images(
        _path_result(n_images=3, include_endpoints=False), charge=0, multiplicity=1
    )
    assert [image.info["path_lambda"] for image in interior] == [0.25, 0.5, 0.75]
    report = driver.run_neb(interior, calculator="lj", workdir=tmp_path)
    assert report.status == "missing_endpoints"
    assert (report.first_lambda, report.last_lambda) == (0.25, 0.75)
    assert report.barrier_forward_eV is None and report.barrier_reverse_eV is None
    assert report.steps == 0 and "no barrier is reported" in report.summary()
    with pytest.raises(driver.NEBMissingEndpointsError):
        report.raise_for_status()

    images, settings = driver.build_synthetic_example()
    full = driver.run_neb(images, calculator="lj", workdir=tmp_path / "full", settings=settings)
    assert full.converged and (full.first_lambda, full.last_lambda) == (0.0, 1.0)
    assert "single-point energies of the supplied endpoint geometries" in full.summary()
    assert "not relaxed" in full.endpoint_energy_note


def _doublet_images():
    from molcrys_kit.operations import (
        DeclaredReaction,
        ReactiveElectronicState,
        build_reactive_endpoints,
        interpolate_reactive_endpoints,
    )

    frame = Atoms(
        "BFCN",
        positions=[[2.0, 2.0, 2.0], [3.4, 2.0, 2.0], [6.0, 2.0, 2.0], [6.0, 3.4, 2.0]],
        cell=CELL,
        pbc=True,
    )
    endpoints = build_reactive_endpoints(
        frame,
        DeclaredReaction.atom_transfer(0, 1, 2, transferred_charge=-1),
        electronic_state=ReactiveElectronicState(0, 2, {0: -1, 2: 1}, radical_sites=(3,)),
    )
    return reactive_path_to_ase_images(
        interpolate_reactive_endpoints(endpoints, config=ReactivePathConfig(n_images=5))
    )


def test_driver_refuses_open_shell_state_for_a_state_blind_calculator(tmp_path, driver):
    images = _doublet_images()
    settings = driver.NEBSettings(max_steps=1, fixed_atoms=(0, 2, 3))
    report = driver.run_neb(images, calculator="lj", workdir=tmp_path, settings=settings)
    assert report.status == "unsupported_electronic_state"
    assert "multiplicity 2" in report.message and report.steps == 0
    with pytest.raises(driver.NEBElectronicStateError):
        report.raise_for_status()

    def blind(state, **parameters):
        raise AssertionError("must not be called")

    assert (
        driver.run_neb(images, calculator=blind, workdir=tmp_path / "blind", settings=settings).status
        == "unsupported_electronic_state"
    )


def test_driver_passes_the_full_declared_state_and_sets_it_on_images(tmp_path, driver):
    from ase.calculators.lj import LennardJones

    images = _doublet_images()
    seen = []

    def factory(state, **parameters):
        seen.append(state)
        return LennardJones(**parameters)

    driver.register_calculator("state-aware-test", factory, supports_electronic_state=True)
    try:
        settings = driver.NEBSettings(
            max_steps=1, fixed_atoms=(0, 2, 3), calculator_parameters={"sigma": 0.95}
        )
        report = driver.run_neb(
            images, calculator="state-aware-test", workdir=tmp_path, settings=settings
        )
    finally:
        driver.CALCULATORS.pop("state-aware-test")
        driver.STATE_AWARE_CALCULATORS.discard("state-aware-test")
    assert report.status in {"converged", "unconverged"}
    state = seen[0]
    assert len(seen) == 5 and isinstance(state, driver.DeclaredElectronicState)
    assert (state.charge, state.multiplicity, state.unrestricted) == (0, 2, True)
    assert state.reactant_formal_charges == ((0, -1), (2, 1))
    assert state.product_formal_charges == ()
    assert state.reactant_radical_sites == state.product_radical_sites == (3,)
    assert state.record["n_electrons"] == 27
    assert report.electronic_state["unrestricted"] is True
    assert report.state_on_images["initial_magnetic_moments"] == "one per radical site"
    assert report.state_on_images["atoms_changing_formal_charge"] == [0, 2]

    stored = read_reactive_path_trajectory(report.band_path).images
    for image in stored:
        np.testing.assert_array_equal(image.get_initial_magnetic_moments(), [0, 0, 0, 1])
    np.testing.assert_array_equal(stored[0].get_initial_charges(), [-1, 0, 1, 0])
    np.testing.assert_array_equal(stored[2].get_initial_charges(), [0, 0, 0, 0])
    np.testing.assert_array_equal(stored[-1].get_initial_charges(), [0, 0, 0, 0])


def test_driver_binds_a_restart_to_path_calculator_and_state(tmp_path, driver):
    from ase.calculators.lj import LennardJones

    def factory(state, **parameters):
        return LennardJones(**parameters)

    factory.supports_electronic_state = True
    result = _path_result()
    neutral = reactive_path_to_ase_images(result, charge=0, multiplicity=1)
    cation = reactive_path_to_ase_images(result, charge=1, multiplicity=2)
    other_path = reactive_path_to_ase_images(_path_result(n_images=7), charge=0, multiplicity=1)
    settings = driver.NEBSettings(
        max_steps=1, fixed_atoms=(0, 1, 2, 4, 5, 6), calculator_parameters={"sigma": 0.9}
    )
    first = driver.run_neb(neutral, calculator=factory, workdir=tmp_path, settings=settings)
    assert first.status in {"converged", "unconverged"}
    log_before = Path(first.log_path).read_text(encoding="utf-8")
    band_before = Path(first.band_path).read_bytes()

    def restart(images, calculator=factory, changed=settings):
        report = driver.run_neb(
            images, calculator=calculator, workdir=tmp_path, settings=changed, restart=True
        )
        assert Path(first.log_path).read_text(encoding="utf-8") == log_before
        assert Path(first.band_path).read_bytes() == band_before
        return report

    for report, field in (
        (restart(neutral, calculator="lj"), "'calculator'"),
        (
            restart(
                neutral,
                changed=dataclasses.replace(settings, calculator_parameters={"sigma": 1.0}),
            ),
            "'calculator_fingerprint'",
        ),
        (restart(cation), "'charge'"),
        (restart(other_path), "'path_sha256'"),
        (restart(neutral, changed=dataclasses.replace(settings, fixed_atoms=(0, 1))), "'fixed_atoms'"),
    ):
        assert report.status == "restart_mismatch", report.message
        assert field in report.message and report.barrier_forward_eV is None
        with pytest.raises(driver.NEBRestartMismatchError):
            report.raise_for_status()
    assert "'multiplicity'" in restart(cation).message

    same = driver.run_neb(
        neutral, calculator=factory, workdir=tmp_path, settings=settings, restart=True
    )
    assert same.status in {"converged", "unconverged"} and same.restarts == 1
    assert json.loads(Path(same.log_path).read_text(encoding="utf-8"))["binding"]["charge"] == 0


@pytest.mark.parametrize(
    "damage, message",
    [
        ("missing_directory", "requires both"),
        ("only_log", "requires both"),
        ("only_band", "requires both"),
        ("missing_binding", "incomplete restart log"),
        ("invalid_log", "invalid restart log"),
        ("changed_band", "does not match the restart log"),
        ("old_schema", "unsupported restart log schema"),
    ],
)
def test_restart_refuses_missing_or_incomplete_checkpoints(tmp_path, driver, damage, message):
    images, settings = driver.build_synthetic_example()
    settings = dataclasses.replace(settings, max_steps=1)
    target = tmp_path / "run"
    log = target / driver.LOG_NAME
    band = target / driver.BAND_NAME
    if damage != "missing_directory":
        driver.run_neb(images, calculator="lj", workdir=target, settings=settings)
    if damage == "only_log":
        band.unlink()
    elif damage == "only_band":
        log.unlink()
    elif damage == "missing_binding":
        record = json.loads(log.read_text(encoding="utf-8"))
        del record["binding"]
        log.write_text(json.dumps(record), encoding="utf-8")
    elif damage == "invalid_log":
        log.write_text("{", encoding="utf-8")
    elif damage == "changed_band":
        checkpoint = read_reactive_path_trajectory(band)
        checkpoint.images[1].positions[2, 1] += 0.01
        write_reactive_path_trajectory(checkpoint.images, band)
    elif damage == "old_schema":
        record = json.loads(log.read_text(encoding="utf-8"))
        record["schema"] = "reactive_neb_driver.log.v2"
        log.write_text(json.dumps(record), encoding="utf-8")

    before = {path.name: path.read_bytes() for path in target.glob("*")}
    report = driver.run_neb(images, calculator="lj", workdir=target, settings=settings, restart=True)
    assert report.status == "restart_mismatch" and message in report.message
    assert report.steps == 0 and report.restarts == 0
    assert target.exists() == (damage != "missing_directory")
    assert {path.name: path.read_bytes() for path in target.glob("*")} == before


@pytest.mark.parametrize(
    "field",
    [
        "bond_changes", "bond_scale", "product_index_by_reactant", "product_image_shifts",
        "initial_geometry_sha256", "path_lambdas", "fixed_atoms_from_images",
    ],
)
def test_restart_checks_the_declared_reaction_and_actual_initial_band(tmp_path, driver, field):
    images, settings = driver.build_synthetic_example()
    settings = dataclasses.replace(settings, max_steps=1)
    first = driver.run_neb(images, calculator="lj", workdir=tmp_path, settings=settings)
    assert first.status in {"converged", "unconverged"}
    before = {path.name: path.read_bytes() for path in tmp_path.iterdir()}

    def edit(payload):
        if field == "bond_changes":
            _set_bond_changes(payload, payload["bond_changes"][:1])
        elif field == "bond_scale":
            payload["bond_scale"] *= 1.01
            payload["path"]["bond_scale"] = payload["bond_scale"]
        elif field in {"product_index_by_reactant", "product_image_shifts"}:
            mapping = payload["atom_mapping"][field]
            if field == "product_index_by_reactant":
                mapping[1], mapping[4] = mapping[4], mapping[1]  # both carbon
            else:
                mapping[2][0] += 1
            payload["path"][field] = mapping

    _edit_payload(images, edit)
    if field == "product_index_by_reactant":
        for image in images:
            del image.arrays["product_index"]
    elif field == "product_image_shifts":
        for image in images:
            del image.arrays["product_image_shift"]
    elif field == "initial_geometry_sha256":
        images[1].positions[2, 1] += 0.01  # leave the provenance hash unchanged
    elif field == "path_lambdas":
        images[1].info["path_lambda"] = 0.2
        _edit_image_record(images[1], **{"lambda": 0.2})
    elif field == "fixed_atoms_from_images":
        for image in images:
            image.set_constraint(FixAtoms(indices=[settings.fixed_atoms[0]]))

    report = driver.run_neb(images, calculator="lj", workdir=tmp_path, settings=settings, restart=True)
    assert report.status == "restart_mismatch" and repr(field) in report.message
    assert {path.name: path.read_bytes() for path in tmp_path.iterdir()} == before


def test_restart_accepts_equivalent_unordered_bond_declarations(tmp_path, driver):
    images, settings = driver.build_synthetic_example()
    settings = dataclasses.replace(settings, max_steps=1)
    first = driver.run_neb(images, calculator="lj", workdir=tmp_path, settings=settings)
    assert first.status == "unconverged"

    def edit(payload):
        reordered = [
            {**record, "atoms": record["atoms"][::-1]}
            for record in reversed(payload["bond_changes"])
        ]
        _set_bond_changes(payload, reordered)

    _edit_payload(images, edit)
    source = write_reactive_path_trajectory(images, tmp_path / "initial.extxyz")
    resumed = driver.run_neb(source, calculator="lj", workdir=tmp_path, settings=settings, restart=True)
    assert resumed.status in {"converged", "unconverged"}
    assert resumed.restarts == 1 and resumed.steps > first.steps


def test_restart_keeps_builtin_calculator_identity_across_entry_points(tmp_path, driver, monkeypatch):
    images, settings = driver.build_synthetic_example()
    settings = dataclasses.replace(settings, max_steps=1)
    first = driver.run_neb(images, calculator="lj", workdir=tmp_path, settings=settings)
    assert first.status == "unconverged"

    # The example uses __main__ as its module when it is run as a script.
    monkeypatch.setattr(driver, "__name__", "__main__")
    monkeypatch.setattr(driver.CALCULATORS["lj"], "__module__", "__main__")
    resumed = driver.run_neb(images, calculator="lj", workdir=tmp_path, settings=settings, restart=True)
    assert resumed.status in {"converged", "unconverged"}
    assert resumed.restarts == 1 and resumed.steps > first.steps


def test_driver_keeps_constraints_carried_by_the_images(tmp_path, driver):
    images, settings = driver.build_synthetic_example()
    for image in images:
        image.set_constraint(FixAtoms(indices=[0, 1]))
    partial = dataclasses.replace(settings, fixed_atoms=(3, 4, 5, 6))
    report = driver.run_neb(images, calculator="lj", workdir=tmp_path, settings=partial)
    assert report.converged
    assert report.fixed_atoms == [0, 1, 3, 4, 5, 6]
    assert report.fixed_atoms_from_images == [0, 1]
    assert "carried by the images: [0, 1]" in report.summary()
    stored = read_reactive_path_trajectory(report.band_path).images
    for image, original in zip(stored, images):
        assert [list(c.get_indices()) for c in image.constraints] == [[0, 1]]
        np.testing.assert_allclose(image.positions[[0, 1]], original.positions[[0, 1]], atol=1e-7)
    assert [list(c.get_indices()) for c in images[0].constraints] == [[0, 1]]

    # Without settings.fixed_atoms the carried constraint still applies alone.
    alone = driver.run_neb(
        images,
        calculator="lj",
        workdir=tmp_path / "alone",
        settings=dataclasses.replace(settings, fixed_atoms=(), max_steps=1),
    )
    assert alone.fixed_atoms == [0, 1]

    uneven = [image.copy() for image in images]
    uneven[2].set_constraint(FixAtoms(indices=[0, 1, 5]))
    conflict = driver.run_neb(uneven, calculator="lj", workdir=tmp_path / "uneven", settings=partial)
    assert conflict.status == "constraint_conflict" and "different FixAtoms" in conflict.message
    frozen = [image.copy() for image in images]
    for image in frozen:
        image.set_constraint(FixAtoms(indices=[0, 1, 2]))
    blocked = driver.run_neb(frozen, calculator="lj", workdir=tmp_path / "frozen", settings=partial)
    assert blocked.status == "constraint_conflict" and "no atom free" in blocked.message
    with pytest.raises(driver.NEBConstraintConflictError):
        blocked.raise_for_status()