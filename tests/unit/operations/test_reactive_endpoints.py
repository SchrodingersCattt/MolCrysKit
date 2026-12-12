"""Endpoint builder for declared reactions.

Every structure in this file is a synthetic geometry invented for the test.
None is derived from a simulated or experimental frame, and none models a
particular material.
"""

import json

import numpy as np
import pytest
from ase import Atoms

from molcrys_kit.operations import (
    AtomPlacement,
    BondChange,
    CellMismatchError,
    ChargeMultiplicityError,
    DeclaredBondChangeError,
    DeclaredReaction,
    FormulaMismatchError,
    MissingAtomMappingError,
    ReactiveElectronicState,
    ReactiveEndpointError,
    ReactiveHandoffFormatError,
    ReactivePathConfig,
    UnbalancedChargeError,
    UndeclaredTopologyChangeError,
    UnsupportedReactionError,
    build_reactive_endpoints,
    check_reactive_bond_invariant,
    interpolate_reactive_endpoints,
    reactive_path_from_ase_images,
    reactive_path_to_ase_images,
)
from molcrys_kit.structures.crystal import MolecularCrystal

CELL = np.array([[9.0, 0.0, 0.0], [0.8, 8.5, 0.0], [0.3, 0.4, 8.0]])


def _transfer_frame():
    """Donor N-C with H, acceptor O-C stored across the a face, one spectator."""
    positions = np.array(
        [
            [8.2, 4.0, 4.0],
            [8.2, 5.4, 4.0],
            [9.23, 4.0, 4.0],
            [1.9, 4.0, 4.0],  # image of x = 10.9: the formed bond crosses a face
            [1.9, 2.6, 4.0],
            [4.0, 1.0, 1.0],
            [4.0, 2.35, 1.0],
        ]
    )
    return Atoms("NCHOCFB", positions=positions, cell=CELL, pbc=True)


TRANSFER_STATE = ReactiveElectronicState(0, 1, {0: 1, 3: -1})
TRANSFER = DeclaredReaction.proton_transfer(donor=0, hydrogen=2, acceptor=3)


def _ring_frames():
    """Four-membered ring stored across a cell face, and an opened product."""
    ring = np.array([[0.0, 0.0, 3.0], [1.5, 0.0, 3.0], [1.5, 1.5, 3.0], [0.0, 1.5, 3.0]])
    ring += np.array([-0.6, 3.0, 0.0])
    spectator = np.array([[5.0, 6.0, 6.0], [6.1, 6.0, 6.0]])
    reactant = np.vstack([ring, spectator])
    reactant[[0, 3]] += CELL[0]  # two ring atoms stored in the next cell
    product = reactant.copy()
    angle = np.deg2rad(120.0)
    # Stored on the image of atom 2, one cell away from its reactant row.
    product[3] = reactant[2] + 1.5 * np.array([np.cos(angle), np.sin(angle), 0.0])
    return (
        Atoms("CCCCNN", positions=reactant, cell=CELL, pbc=True),
        Atoms("CCCCNN", positions=product, cell=CELL, pbc=True),
    )


def _mic_distance(atoms, i, j):
    return float(atoms.get_distance(i, j, mic=True))


def test_proton_transfer_preset_places_the_atom_across_a_cell_face():
    endpoints = build_reactive_endpoints(
        _transfer_frame(), TRANSFER, electronic_state=TRANSFER_STATE, source="synthetic"
    )
    reactant, product = endpoints.reactant.to_ase(), endpoints.product.to_ase()
    np.testing.assert_allclose(reactant.cell, product.cell)
    assert tuple(reactant.pbc) == tuple(product.pbc)
    assert endpoints.product_index_by_reactant == tuple(range(7))
    assert endpoints.bond_changes == (
        BondChange(0, 2, True, False),
        BondChange(2, 3, False, True),
    )
    # Covalent radii of O and H from the constants table: 0.66 + 0.37.
    assert _mic_distance(product, 2, 3) == pytest.approx(1.03, abs=1e-9)
    assert _mic_distance(product, 0, 2) > 1.5
    moved = np.linalg.norm(product.positions - reactant.positions, axis=1)
    assert np.count_nonzero(moved > 1e-12) == 1 and moved[2] > 0.5

    record = endpoints.bookkeeping.to_dict()
    assert record["charge"] == 0 and record["multiplicity"] == 1
    assert record["n_electrons"] == 42 and record["unrestricted"] is False
    assert record["reactant"]["fragments"] == [[0, 1, 2], [3, 4], [5, 6]]
    assert record["reactant"]["fragment_charges"] == [1, -1, 0]
    assert record["product"]["fragments"] == [[0, 1], [2, 3, 4], [5, 6]]
    assert record["product"]["fragment_charges"] == [0, 0, 0]
    assert sum(record["product"]["fragment_charges"]) == record["total_charge"]


def test_path_from_built_endpoints_keeps_the_bond_change_invariant():
    endpoints = build_reactive_endpoints(
        _transfer_frame(), TRANSFER, electronic_state=TRANSFER_STATE
    )
    result = interpolate_reactive_endpoints(endpoints, config=ReactivePathConfig(n_images=9))
    np.testing.assert_allclose(
        result.images[0].positions, endpoints.reactant.to_ase().positions, atol=1e-12
    )
    shifts = np.asarray(result.product_image_shifts) @ CELL
    np.testing.assert_allclose(
        result.images[-1].positions, endpoints.product.to_ase().positions + shifts, atol=1e-8
    )
    assert all(record["validated"] for record in result.metadata["bond_changes"])
    assert result.metadata["electronic_state"]["reactant"]["fragment_charges"] == [1, -1, 0]

    images = reactive_path_to_ase_images(result)
    report = check_reactive_bond_invariant(images)
    assert report["satisfied"] and report["endpoint_states_checked"]
    assert len(report["images"]) == 9
    for record in report["images"]:
        assert record["undeclared_formed"] == [] and record["undeclared_broken"] == []
    assert report["images"][0]["declared_bonded"] == {"0-2": True, "2-3": False}
    assert report["images"][-1]["declared_bonded"] == {"0-2": False, "2-3": True}

    handoff = reactive_path_from_ase_images(images)
    assert (handoff.charge, handoff.multiplicity) == (0, 1)
    assert handoff.electronic_state["product"]["fragment_charges"] == [0, 0, 0]
    assert handoff.provenance["endpoints"]["reaction"]["name"] == "proton_transfer"


def test_molecular_crystal_input_gives_the_same_endpoints():
    atoms = _transfer_frame()
    atoms.set_array("atom_id", np.arange(7))
    atoms.set_array("molecule_index", np.array([0, 0, 0, 1, 1, 2, 2]))
    crystal = MolecularCrystal.from_ase_atoms(atoms)
    from_crystal = build_reactive_endpoints(crystal, TRANSFER, electronic_state=TRANSFER_STATE)
    from_atoms = build_reactive_endpoints(atoms, TRANSFER, electronic_state=TRANSFER_STATE)
    assert from_crystal.reactant is crystal
    np.testing.assert_allclose(
        from_crystal.product.to_ase().positions, from_atoms.product.to_ase().positions
    )
    assert from_crystal.bookkeeping == from_atoms.bookkeeping


def test_generic_atom_transfer_does_not_assume_hydrogen_or_closed_shells():
    # An anion fragment moves between two centres in a doublet cell.
    frame = Atoms(
        "BFCN",
        positions=[[2.0, 2.0, 2.0], [3.4, 2.0, 2.0], [6.0, 2.0, 2.0], [6.0, 3.4, 2.0]],
        cell=CELL,
        pbc=True,
    )
    reaction = DeclaredReaction.atom_transfer(0, 1, 2, transferred_charge=-1)
    state = ReactiveElectronicState(
        total_charge=0, multiplicity=2, formal_charges={0: -1, 2: 1}, radical_sites=(3,)
    )
    endpoints = build_reactive_endpoints(frame, reaction, electronic_state=state)
    product = endpoints.product.to_ase()
    assert _mic_distance(product, 1, 2) == pytest.approx(0.57 + 0.76, abs=1e-9)
    record = endpoints.bookkeeping.to_dict()
    assert record["n_electrons"] == 27 and record["unrestricted"] is True
    assert record["reactant"]["fragment_charges"] == [-1, 1]
    assert record["product"]["fragment_charges"] == [0, 0]
    assert record["product"]["radical_sites"] == [3]


def test_hand_written_declaration_is_equivalent_to_the_preset():
    by_hand = DeclaredReaction(
        bond_changes=(BondChange(0, 2, True, False), BondChange(2, 3, False, True)),
        formal_charge_changes=((0, -1), (3, 1)),
        placements=(AtomPlacement(2, 3, 0),),
        name="by_hand",
    )
    first = build_reactive_endpoints(_transfer_frame(), by_hand, electronic_state=TRANSFER_STATE)
    second = build_reactive_endpoints(_transfer_frame(), TRANSFER, electronic_state=TRANSFER_STATE)
    np.testing.assert_allclose(first.product.to_ase().positions, second.product.to_ase().positions)
    assert first.bookkeeping == second.bookkeeping


@pytest.mark.parametrize(
    "electrons, pair_to, formal, radicals, unrestricted",
    [
        ("heterolytic", 0, [[0, -1], [3, 1]], [], False),
        ("homolytic", None, [], [0, 3], True),
    ],
)
def test_bond_cleavage_records_where_the_electrons_go(
    electrons, pair_to, formal, radicals, unrestricted
):
    reactant, product = _ring_frames()
    reaction = DeclaredReaction.bond_cleavage(0, 3, electrons=electrons, electron_pair_to=pair_to)
    endpoints = build_reactive_endpoints(
        reactant,
        reaction,
        electronic_state=ReactiveElectronicState(0, 1),
        product_frame=product,
        product_index_by_reactant="identity",
    )
    record = endpoints.bookkeeping.to_dict()
    assert record["multiplicity"] == 1 and record["unrestricted"] is unrestricted
    assert record["product"]["formal_charges"] == formal
    assert record["product"]["radical_sites"] == radicals
    assert record["product"]["radical_count"] == len(radicals)
    assert record["reactant"]["fragments"] == record["product"]["fragments"] == [[0, 1, 2, 3], [4, 5]]
    assert record["product"]["fragment_charges"] == [0, 0]
    assert endpoints.provenance["product_geometry"] == "supplied_product_frame"

    result = interpolate_reactive_endpoints(endpoints, config=ReactivePathConfig(n_images=7))
    assert [group["atom_indices"] for group in result.metadata["rigid_groups"]] == [[4, 5]]
    report = check_reactive_bond_invariant(reactive_path_to_ase_images(result))
    assert report["satisfied"], report["violations"]
    assert report["images"][0]["declared_bonded"] == {"0-3": True}
    assert report["images"][-1]["declared_bonded"] == {"0-3": False}
    exported = reactive_path_from_ase_images(reactive_path_to_ase_images(result))
    assert exported.electronic_state["unrestricted"] is unrestricted


def test_product_frame_mapping_from_permutation_and_from_atom_ids():
    reactant, product = _ring_frames()
    order = np.array([4, 5, 3, 2, 1, 0])
    permuted = product[order]
    mapping = tuple(int(np.where(order == index)[0][0]) for index in range(6))
    reaction = DeclaredReaction.bond_cleavage(0, 3, electrons="homolytic")
    state = ReactiveElectronicState(0, 1)
    explicit = build_reactive_endpoints(
        reactant, reaction, electronic_state=state,
        product_frame=permuted, product_index_by_reactant=mapping,
    )
    assert explicit.provenance["source_product_index_by_reactant"] == list(mapping)
    assert explicit.product.to_ase().get_chemical_symbols() == list("CCCCNN")

    tagged_reactant, tagged_product = reactant.copy(), permuted.copy()
    tagged_reactant.set_array("atom_id", np.arange(6) + 100)
    tagged_product.set_array("atom_id", order + 100)
    by_id = build_reactive_endpoints(
        tagged_reactant, reaction, electronic_state=state, product_frame=tagged_product
    )
    np.testing.assert_allclose(
        by_id.product.to_ase().positions, explicit.product.to_ase().positions
    )


def test_provenance_is_deterministic_and_json_ready():
    first = build_reactive_endpoints(
        _transfer_frame(), TRANSFER, electronic_state=TRANSFER_STATE, source="synthetic"
    )
    second = build_reactive_endpoints(
        _transfer_frame(), TRANSFER, electronic_state=TRANSFER_STATE, source="synthetic"
    )
    assert json.dumps(first.provenance, sort_keys=True) == json.dumps(
        second.provenance, sort_keys=True
    )
    assert first.provenance["source"] == "synthetic"
    assert len(first.provenance["reactant_sha256"]) == 64
    assert first.provenance["reactant_sha256"] != first.provenance["product_sha256"]
    shifted = _transfer_frame()
    shifted.positions[5, 0] += 0.01
    other = build_reactive_endpoints(shifted, TRANSFER, electronic_state=TRANSFER_STATE)
    assert other.provenance["reactant_sha256"] != first.provenance["reactant_sha256"]

    paths = [
        reactive_path_to_ase_images(
            interpolate_reactive_endpoints(item, config=ReactivePathConfig(n_images=5))
        )
        for item in (first, second)
    ]
    assert paths[0][2].info == paths[1][2].info


# -- refusal states ----------------------------------------------------------


def _refused(error_type, state, **overrides):
    arguments = {
        "frame": _transfer_frame(),
        "reaction": TRANSFER,
        "electronic_state": TRANSFER_STATE,
    }
    arguments.update(overrides)
    frame = arguments.pop("frame")
    reaction = arguments.pop("reaction")
    with pytest.raises(error_type) as caught:
        build_reactive_endpoints(frame, reaction, **arguments)
    assert isinstance(caught.value, ReactiveEndpointError)
    assert caught.value.state == state
    return caught.value


def test_unbalanced_charge_is_refused():
    _refused(
        UnbalancedChargeError,
        "unbalanced_charge",
        electronic_state=ReactiveElectronicState(0, 1, {0: 1}),
    )
    leaking = DeclaredReaction(
        bond_changes=TRANSFER.bond_changes,
        formal_charge_changes=((0, -1),),
        placements=TRANSFER.placements,
    )
    error = _refused(UnbalancedChargeError, "unbalanced_charge", reaction=leaking)
    assert "sum to zero" in str(error)


def test_unmatched_formula_is_refused():
    reactant, product = _ring_frames()
    product.symbols[5] = "O"
    _refused(
        FormulaMismatchError,
        "unmatched_formula",
        frame=reactant,
        reaction=DeclaredReaction.bond_cleavage(0, 3, electrons="homolytic"),
        electronic_state=ReactiveElectronicState(0, 1),
        product_frame=product,
        product_index_by_reactant="identity",
    )


def test_topology_change_outside_the_declared_list_is_refused():
    reactant, product = _ring_frames()
    product.positions[5, 0] += 2.5  # the spectator bond breaks as well
    error = _refused(
        UndeclaredTopologyChangeError,
        "undeclared_topology_change",
        frame=reactant,
        reaction=DeclaredReaction.bond_cleavage(0, 3, electrons="homolytic"),
        electronic_state=ReactiveElectronicState(0, 1),
        product_frame=product,
        product_index_by_reactant="identity",
    )
    assert "[4, 5]" in str(error)


def test_declared_change_that_the_geometry_does_not_show_is_refused():
    too_far = DeclaredReaction.proton_transfer(0, 2, 3, bond_length_A=1.6)
    _refused(DeclaredBondChangeError, "declared_bond_change_not_observed", reaction=too_far)
    reactant, _ = _ring_frames()
    _refused(
        DeclaredBondChangeError,
        "declared_bond_change_not_observed",
        frame=reactant,
        reaction=DeclaredReaction.bond_cleavage(0, 3, electrons="homolytic"),
        electronic_state=ReactiveElectronicState(0, 1),
        product_frame=reactant.copy(),
        product_index_by_reactant="identity",
    )


@pytest.mark.parametrize("change", ["cell", "pbc"])
def test_cell_or_pbc_mismatch_is_refused(change):
    reactant, product = _ring_frames()
    if change == "cell":
        product.set_cell(CELL * 1.01, scale_atoms=False)
    else:
        product.pbc = (True, True, False)
    _refused(
        CellMismatchError,
        "cell_pbc_mismatch",
        frame=reactant,
        reaction=DeclaredReaction.bond_cleavage(0, 3, electrons="homolytic"),
        electronic_state=ReactiveElectronicState(0, 1),
        product_frame=product,
        product_index_by_reactant="identity",
    )


def test_missing_or_broken_atom_mapping_is_refused():
    reactant, product = _ring_frames()
    common = {
        "frame": reactant,
        "reaction": DeclaredReaction.bond_cleavage(0, 3, electrons="homolytic"),
        "electronic_state": ReactiveElectronicState(0, 1),
        "product_frame": product,
    }
    _refused(MissingAtomMappingError, "missing_atom_mapping", **common)
    _refused(
        MissingAtomMappingError,
        "missing_atom_mapping",
        product_index_by_reactant=(0, 1, 2, 3, 4),
        **common,
    )
    _refused(
        MissingAtomMappingError,
        "missing_atom_mapping",
        product_index_by_reactant=(4, 1, 2, 3, 0, 5),  # maps C onto N
        **common,
    )


def test_inconsistent_charge_and_multiplicity_is_refused():
    # 42 electrons cannot be a doublet.
    _refused(
        ChargeMultiplicityError,
        "inconsistent_charge_multiplicity",
        electronic_state=ReactiveElectronicState(0, 2, {0: 1, 3: -1}),
    )
    # A triplet needs two declared radical sites at both endpoints.
    _refused(
        ChargeMultiplicityError,
        "inconsistent_charge_multiplicity",
        electronic_state=ReactiveElectronicState(0, 3, {0: 1, 3: -1}),
    )
    # A charged cell changes the electron count and with it the parity.
    _refused(
        ChargeMultiplicityError,
        "inconsistent_charge_multiplicity",
        electronic_state=ReactiveElectronicState(1, 1, {0: 1}),
    )


def test_cleavage_without_a_product_frame_is_refused_not_guessed():
    reactant, _ = _ring_frames()
    error = _refused(
        UnsupportedReactionError,
        "no_product_geometry",
        frame=reactant,
        reaction=DeclaredReaction.bond_cleavage(0, 3, electrons="heterolytic", electron_pair_to=3),
        electronic_state=ReactiveElectronicState(0, 1),
    )
    assert "product_frame" in str(error)


@pytest.mark.parametrize("before, after", [(True, False), (False, True)])
def test_endpoint_builder_rejects_repeated_bond_pairs_in_reverse_order(before, after):
    reaction = DeclaredReaction(
        (*TRANSFER.bond_changes, BondChange(2, 0, before, after))
    )
    error = _refused(ReactiveEndpointError, "invalid_declaration", reaction=reaction)
    assert "duplicate BondChange for atom pair (0, 2)" in str(error)


def test_endpoint_handoff_checks_recorded_electron_count_before_export():
    endpoints = build_reactive_endpoints(_transfer_frame(), TRANSFER, electronic_state=TRANSFER_STATE)
    result = interpolate_reactive_endpoints(endpoints, config=ReactivePathConfig(n_images=3))
    result.metadata["electronic_state"]["n_electrons"] += 2
    with pytest.raises(ReactiveHandoffFormatError, match=r"electronic_state\.n_electrons.*expected 42"):
        reactive_path_to_ase_images(result)


def test_invalid_declarations_are_refused():
    _refused(
        ReactiveEndpointError,
        "invalid_declaration",
        reaction=DeclaredReaction.proton_transfer(donor=0, hydrogen=1, acceptor=3),
    )
    _refused(
        ReactiveEndpointError,
        "invalid_declaration",
        reaction=DeclaredReaction((BondChange(0, 99, True, False),)),
    )
    with pytest.raises(ReactiveEndpointError, match="electron_pair_to"):
        DeclaredReaction.bond_cleavage(0, 3, electrons="heterolytic")
    with pytest.raises(ReactiveEndpointError, match="heterolytic"):
        DeclaredReaction.bond_cleavage(0, 3, electrons="concerted")
