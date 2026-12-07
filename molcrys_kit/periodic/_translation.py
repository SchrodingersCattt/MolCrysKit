"""Exact rank, independent witnesses and integer bases of translation lattices."""

from __future__ import annotations

from collections.abc import Iterable, Sequence

from ._lattice import ImageShift, canonical_shift, cross, exact_int


def distinct_cycle_translations(vectors: Iterable[ImageShift]) -> tuple[ImageShift, ...]:
    """Orient, deduplicate and order nonzero cycle translations."""
    unique = {canonical_shift(vector) for vector in vectors if any(vector)}
    return tuple(sorted(unique, key=translation_sort_key))


def independent_translations(vectors: Iterable[ImageShift]) -> tuple[ImageShift, ...]:
    """Choose a short independent set while preserving nonprimitive witnesses."""
    independent: list[ImageShift] = []
    for candidate in distinct_cycle_translations(vectors):
        if integer_rank((*independent, candidate)) > len(independent):
            independent.append(candidate)
        if len(independent) == 3:
            break
    return tuple(independent)


def integer_translation_basis(
    vectors: Iterable[Sequence[int]],
) -> tuple[ImageShift, ...]:
    """Return the column-style Hermite basis of an integer translation lattice.

    ``vectors`` are the columns of a 3×n integer matrix. Unimodular column
    operations reduce that matrix to lower-triangular Hermite form: positive
    pivots, zeros strictly above each pivot, and entries below a pivot reduced
    into ``[0, pivot)``. The nonzero columns are the basis of every integer
    combination of the input. A single ``(2, 0, 0)`` therefore stays
    ``(2, 0, 0)``; ``(2, 0, 0)`` together with ``(3, 0, 0)`` becomes
    ``(1, 0, 0)``.

    Independent cycle witnesses can be selected separately with
    :func:`independent_translations`.
    """
    columns: list[list[int]] = []
    for vector in vectors:
        if len(vector) != 3:
            raise ValueError("a translation vector must have three components")
        column = [exact_int(component) for component in vector]
        if any(column):
            columns.append(column)
    return tuple(tuple(column) for column in _column_hermite_form(columns))


def _extended_gcd(left: int, right: int) -> tuple[int, int, int]:
    """Return ``(g, s, t)`` with ``g = s * left + t * right`` and ``g > 0``."""
    old_r, current_r = left, right
    old_s, current_s = 1, 0
    old_t, current_t = 0, 1
    while current_r != 0:
        quotient = old_r // current_r
        old_r, current_r = current_r, old_r - quotient * current_r
        old_s, current_s = current_s, old_s - quotient * current_s
        old_t, current_t = current_t, old_t - quotient * current_t
    if old_r < 0:
        return -old_r, -old_s, -old_t
    return old_r, old_s, old_t


def _column_hermite_form(columns: list[list[int]]) -> list[list[int]]:
    """Lower-triangular column Hermite form; zero columns are dropped."""
    if not columns:
        return []
    matrix = [list(column) for column in columns]
    width = len(matrix)
    pivot_column = 0
    for row in range(3):
        if pivot_column >= width:
            break
        source = next(
            (
                column
                for column in range(pivot_column, width)
                if matrix[column][row] != 0
            ),
            None,
        )
        if source is None:
            continue
        if source != pivot_column:
            matrix[pivot_column], matrix[source] = matrix[source], matrix[pivot_column]
        for other in range(pivot_column + 1, width):
            if matrix[other][row] == 0:
                continue
            pivot_value = matrix[pivot_column][row]
            other_value = matrix[other][row]
            gcd, pivot_coeff, other_coeff = _extended_gcd(pivot_value, other_value)
            combined = [
                pivot_coeff * matrix[pivot_column][index]
                + other_coeff * matrix[other][index]
                for index in range(3)
            ]
            complement_pivot = -(other_value // gcd)
            complement_other = pivot_value // gcd
            complement = [
                complement_pivot * matrix[pivot_column][index]
                + complement_other * matrix[other][index]
                for index in range(3)
            ]
            matrix[pivot_column] = combined
            matrix[other] = complement
        if matrix[pivot_column][row] < 0:
            matrix[pivot_column] = [-value for value in matrix[pivot_column]]
        pivot_value = matrix[pivot_column][row]
        for earlier in range(pivot_column):
            quotient = matrix[earlier][row] // pivot_value
            if quotient:
                matrix[earlier] = [
                    value - quotient * pivot
                    for value, pivot in zip(matrix[earlier], matrix[pivot_column])
                ]
        pivot_column += 1
    return [column for column in matrix[:pivot_column] if any(column)]


def translation_sort_key(vector: ImageShift) -> tuple[int, int, int, int, int]:
    first_axis = next(index for index, value in enumerate(vector) if value)
    return (sum(value * value for value in vector), first_axis, *vector)


def integer_rank(vectors: tuple[ImageShift, ...]) -> int:
    nonzero = [vector for vector in vectors if any(vector)]
    if not nonzero:
        return 0
    first = nonzero[0]
    second = next(
        (vector for vector in nonzero[1:] if any(cross(first, vector))),
        None,
    )
    if second is None:
        return 1
    for third in nonzero[1:]:
        normal = cross(second, third)
        determinant = sum(left * right for left, right in zip(first, normal))
        if determinant != 0:
            return 3
    return 2
