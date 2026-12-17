from __future__ import annotations

from collections.abc import Iterable as IterableABC

from ...autodiff.graph import get_active_builder
from ...autodiff.protocol import AutodiffError
from ...autodiff.shape import (
    elementwise_broadcast_shape,
    normalize_reduction_axes,
    reduction_output_shape,
    transpose_output_shape,
)
from ...state.base import State
from ...state.scalar import Number, Scalar, TCRef, _scalar_form


def reduction(
    shape: tuple[object, ...] | None, axes: object, keepdims: bool
) -> tuple[dict[str, object], tuple[object, ...] | None]:
    """Use the same axes for the operation and its inferred dimensions."""
    params: dict[str, object] = {}
    if keepdims:
        params["keepdims"] = keepdims
    if axes is None or (isinstance(axes, State) and _scalar_form(axes) is None):
        if not keepdims:
            return params, ()
        return params, None if shape is None else (1,) * len(shape)

    if not isinstance(axes, State):
        if isinstance(axes, IterableABC) and not isinstance(axes, (str, bytes, bytearray)):
            axes = list(axes)
        else:
            axes = [axes]
    params["axes"] = axes
    if shape is None:
        return params, None

    form = _scalar_form(axes)
    indices = tuple(map(_scalar_form, form)) if isinstance(form, (tuple, list)) else (form,)
    if any(isinstance(axis, TCRef) for axis in indices):
        return params, None

    try:
        normalized = normalize_reduction_axes(indices, len(shape))
    except AutodiffError as error:
        if get_active_builder() is not None:
            raise
        raise ValueError(error.message) from error

    params["axes"] = list(normalized)
    return params, reduction_output_shape(shape, normalized, keepdims)


def comparison_dimensions(
    left: tuple[object, ...] | None, right: tuple[object, ...] | None
) -> tuple[object, ...] | None:
    if left is None or right is None:
        return None
    if None in left or None in right:
        return (None,) * max(len(left), len(right))
    try:
        return elementwise_broadcast_shape(left, right)
    except AutodiffError:
        return None


def slice_dimensions(
    shape: tuple[object, ...], key: Scalar
) -> tuple[object, ...] | None:
    """Retain the axes of a normalized selection without evaluating its bounds."""
    form = _scalar_form(key)
    if form is None:
        return shape

    axes = form if isinstance(form, (list, tuple)) else (key,)
    if len(axes) > len(shape):
        return None

    dimensions = []
    for axis, dimension in zip(axes, shape):
        index = _scalar_form(axis)
        if type(index) is int or (isinstance(axis, Number) and isinstance(index, TCRef)):
            continue
        if index is None:
            dimensions.append(dimension)
        elif isinstance(index, (list, tuple)) and 1 <= len(index) <= 3:
            dimensions.append(None)
        else:
            return None

    return tuple(dimensions) + shape[len(axes):]


def declared_dimensions(shape: object) -> tuple[int | None, ...] | None:
    """Read the known axes of a declared shape without evaluating its references."""
    shape = _scalar_form(shape)
    if not isinstance(shape, (list, tuple)):
        return None

    dims: list[int | None] = []
    size = 1
    for field in shape:
        dim = _scalar_form(field)
        if isinstance(dim, TCRef):
            dims.append(None)
            continue

        if type(dim) is not int or dim <= 0 or dim.bit_length() > 64:
            return None

        size *= dim
        if size.bit_length() > 64:
            return None

        dims.append(dim)

    return tuple(dims)


def transpose_dimensions(
    shape: tuple[object, ...], permutation: Scalar
) -> tuple[object, ...] | None:
    """Permute known dimensions while leaving symbolic permutations to the host."""
    form = _scalar_form(permutation)
    if form is None:
        return shape[::-1]
    if isinstance(form, TCRef):
        return (None,) * len(shape)

    axes = tuple(_scalar_form(axis) for axis in form) if isinstance(form, (list, tuple)) else (form,)
    if len(axes) == len(shape) and any(isinstance(axis, TCRef) for axis in axes):
        return (None,) * len(shape)

    try:
        return transpose_output_shape(shape, axes)
    except AutodiffError:
        return None
