from __future__ import annotations

from collections.abc import Iterable, Iterator
from math import prod

from ...autodiff.graph import get_active_builder
from ...autodiff.tracing import record_operation
from ...graph_reflection import TypeSpec
from ...state.collection import Collection
from ...state.scalar import (
    Bool,
    Comparable,
    Numeric,
    Scalar,
    Tuple,
    _scalar_form,
    autobox,
)
from ...state.value import Number
from ...uri import URI
from ._common import (
    comparison_dimensions,
    declared_dimensions,
    reduction,
    slice_dimensions,
    transpose_dimensions,
)

_Element = int | float | complex


def _selection_key(bounds: object) -> Scalar:
    def axis(bound):
        if not isinstance(bound, slice):
            return bound
        if bound.step is not None:
            return (bound.start, bound.stop, bound.step)
        if bound.stop is not None:
            return (bound.start, bound.stop)
        return None if bound.start is None else (bound.start,)

    if isinstance(bounds, slice):
        bounds = (bounds,)
    if isinstance(bounds, (list, tuple)):
        bounds = [axis(bound) for bound in bounds]
    return autobox(bounds)


class _Point(Number):
    def _operation_result_type(self):
        return Number

    def _with_form(self, form: object):
        value = super()._with_form(form)
        value._selection = self._selection
        return value

    def write(self, value: object) -> Tensor:
        tensor, key = self._selection
        return tensor._write_selection(key, value)


class Tensor(Comparable["Tensor"], Collection):
    """TinyChain tensor.

    Authored tensors describe how to construct a value. A host result supports
    iteration over the constructed contents.

    Comparisons return elementwise masks. Reducing every axis returns a number
    unless dimensions are retained. With unknown rank, explicit axes offer
    the Tensor API until the host determines the result.
    """

    __slots__ = ("_inferred_spec",)

    __uri__: URI = URI(Collection, "collection", "tensor")

    def __init__(self, form: object = None):
        super().__init__(form)
        if isinstance(form, Tensor) and self._form is form._form and hasattr(form, "_inferred_spec"):
            self._inferred_spec = form._inferred_spec

    def _with_form(self, form: object) -> Tensor:
        value = super()._with_form(form)
        spec = self.type_spec
        if spec.params:
            value._inferred_spec = spec
        return value

    @classmethod
    def dense(
        cls,
        dtype: str,
        shape: list[int] | tuple[int, ...],
        values: Iterable[_Element] | None = None,
    ) -> "Tensor":
        """Describe a dense Tensor or omit values to declare a Service member."""
        return cls._from_input(dtype, shape, values, sparse=False)

    @classmethod
    def sparse(
        cls,
        dtype: str,
        shape: list[int] | tuple[int, ...],
        entries: Iterable[tuple[list[int] | tuple[int, ...], _Element]] | None = None,
        *,
        sparse_axis: int | None = None,
    ) -> "Tensor":
        """Describe a sparse Tensor.

        Omitted entries allow a Service declaration or describe an all-zero value.
        """
        return cls._from_input(dtype, shape, entries, sparse=True, sparse_axis=sparse_axis)

    @classmethod
    def _from_input(cls, dtype, shape, contents, *, sparse, sparse_axis=None):
        from ..._native import _tensor_input

        (path, shape, axis), rows = _tensor_input(dtype, shape, contents, sparse, sparse_axis)
        schema = (URI.parse(path), tuple(shape))
        if axis is not None:
            schema += (axis,)
        return cls._from_form((schema, None if contents is None else rows))

    def _lower(self, scope):
        if not isinstance(self._form, tuple):
            return super()._lower(scope)

        schema, rows = self._form
        if rows is None:
            if len(schema) == 2:
                raise TypeError("a dense Tensor value requires contents")

            rows = ()

        subject = str(URI(type(self)))
        if scope.request:
            return scope.rows(subject, schema, rows)
        return scope.get(subject, (schema, rows))

    def _declaration(self):
        if isinstance(self._form, tuple):
            _, rows = self._form
            if rows is not None:
                raise ValueError("omit Tensor contents when declaring a Service member")

        return super()._declaration()

    @property
    def schema(self) -> list[str | list[int] | int]:
        """Return the canonical schema of a declared or resolved Tensor."""
        info = self._tensor_info()
        if info is None:
            raise AttributeError("Tensor schema requires a declared schema or host result")

        dtype, shape, axis = info
        schema: list[str | list[int] | int] = [dtype, shape]
        if axis is not None and axis + 1 < len(shape):
            schema.append(axis)
        return schema

    @property
    def dtype(self) -> str | Scalar:
        info = self._tensor_info()
        return self._get("dtype", rtype=Scalar) if info is None else info[0]

    @property
    def type_spec(self) -> TypeSpec:
        """Advisory Tensor metadata, with ``None`` for unresolved reshape dimensions."""
        info = self._tensor_info()
        if info is not None:
            dtype, shape, axis = info
            return TypeSpec(str(Tensor.__uri__), {"dtype": dtype, "shape": shape, "sparse_axis": axis})

        builder = get_active_builder()
        if builder is not None and (metadata := builder._metadata_for(self)) is not None:
            from ..._native import _tensor_dtype_path

            return TypeSpec(str(Tensor.__uri__), {
                "dtype": _tensor_dtype_path(metadata["dtype"]), "shape": metadata["shape"],
            })

        if hasattr(self, "_inferred_spec"):
            return self._inferred_spec
        return TypeSpec(str(Tensor.__uri__), {})

    @property
    def ndim(self) -> int | Number:
        info = self._tensor_info()
        return self._get("ndim", rtype=Number) if info is None else len(info[1])

    @property
    def shape(self) -> list[int] | Tuple:
        info = self._tensor_info()
        return self._get("shape", rtype=Tuple) if info is None else info[1]

    @property
    def size(self) -> int | Number:
        info = self._tensor_info()
        if info is None:
            return self._get("size", rtype=Number)
        size = prod(info[1])
        if size.bit_length() > 64:
            raise OverflowError("Tensor logical size exceeds u64")
        return size

    def _with_spec(self, shape: tuple[object, ...] | None, dtype: str | None = None) -> Tensor:
        facts = {}
        if dtype is not None:
            facts["dtype"] = dtype
        if shape is not None:
            facts["shape"] = shape
        if facts:
            self._inferred_spec = TypeSpec(str(Tensor.__uri__), facts)
        return self

    def _compare(self, method: str, other: object, reverse: str) -> Tensor:
        from ..._native import _tensor_dtype_path

        right = autobox(other)
        shape = self.type_spec.params.get("shape")
        if isinstance(right, Tensor):
            shape = comparison_dimensions(shape, right.type_spec.params.get("shape"))
        elif not isinstance(right, Numeric):
            raise TypeError("expected a number or Tensor comparison operand")

        result = self._post(method, {"r": right}, rtype=Tensor)
        return result._with_spec(shape, _tensor_dtype_path("u8"))

    def all(self) -> Bool:
        return self._post("all", rtype=Bool)

    def any(self) -> Bool:
        return self._post("any", rtype=Bool)

    def as_dense(self) -> "Tensor":
        """Include implicit zeros in operations which require a dense result."""
        result = self._get("as_dense")
        result._inferred_spec = TypeSpec(str(Tensor.__uri__), dict(self.type_spec.params, sparse_axis=None))
        return result

    def broadcast(self, shape: object) -> "Tensor":
        target = autobox(shape)
        result = self._get("broadcast", target)
        return result._with_spec(declared_dimensions(target), self.type_spec.params.get("dtype"))

    def cast(self, number_type: object) -> "Tensor":
        from ..._native import _tensor_dtype_path

        target = autobox(number_type)
        result = self._get("cast", target)
        path = _scalar_form(target)
        dtype = _tensor_dtype_path(path) if isinstance(path, str) and path.startswith("/") else None
        return result._with_spec(self.type_spec.params.get("shape"), dtype)

    def copy(self) -> "Tensor":
        result = self._get("copy")
        result._inferred_spec = self.type_spec
        return result

    def exp(self) -> "Tensor":
        """Exponentiate dense values; convert sparse inputs with ``as_dense`` first."""
        return self._post("exp")

    def expand_dims(self, axes: object = None) -> "Tensor":
        return self._get("expand_dims", axes)

    def cond(self, then: object, or_else: object) -> "Tensor":
        return self._post("cond", {"then": then, "or_else": or_else})

    def _reduce(self, method: str, axes: object, keepdims: bool) -> Tensor | Number:
        params, shape = reduction(self.type_spec.params.get("shape"), axes, keepdims)
        result = self._post(method, params, rtype=Number if shape == () and not keepdims else Tensor)
        record_operation(method, (self,), result, params)
        return result._with_spec(shape) if isinstance(result, Tensor) else result

    def max(self, axes: object = None, keepdims: bool = False) -> Tensor | Number:
        return self._reduce("max", axes, keepdims)

    def min(self, axes: object = None, keepdims: bool = False) -> Tensor | Number:
        return self._reduce("min", axes, keepdims)

    def mean(self, axes: object = None, keepdims: bool = False) -> Tensor | Number:
        return self._reduce("mean", axes, keepdims)

    def norm(self, axis: object = None, keepdims: bool = False) -> Tensor | Number:
        return self._reduce("norm", axis, keepdims)

    def product(self, axes: object = None, keepdims: bool = False) -> Tensor | Number:
        return self._reduce("product", axes, keepdims)

    def std(self, axes: object = None, keepdims: bool = False) -> Tensor | Number:
        return self._reduce("std", axes, keepdims)

    def sum(self, axes: object = None, keepdims: bool = False) -> Tensor | Number:
        return self._reduce("sum", axes, keepdims)

    def reshape(self, shape: object) -> "Tensor":
        target = autobox(shape)
        result = self._get("reshape", target)
        return result._with_spec(declared_dimensions(target), self.type_spec.params.get("dtype"))

    def slice(self, bounds: object) -> Tensor | Number:
        """Select a point or view. ``write`` addresses this Tensor with the same bounds.

        A selection that fixes every axis of a known-rank Tensor supports numeric
        operations. Other selections use the Tensor API. Further operations use
        the selection as their subject.
        """
        key = _selection_key(bounds)
        spec = self.type_spec
        shape = spec.params.get("shape")
        dimensions = slice_dimensions(shape, key) if isinstance(shape, tuple) else None
        point = dimensions == () and _scalar_form(key) is not None
        if point:
            return self._select(key, rtype=_Point)
        return self._select(key)._with_spec(dimensions, spec.params.get("dtype"))

    def _write_selection(self, bounds: object, value: object) -> "Tensor":
        return self._put(value, key=_selection_key(bounds))

    def transpose(self, permutation: object = None) -> "Tensor":
        perm = autobox(permutation)
        result = self._get("transpose", perm)
        spec = self.type_spec
        shape = spec.params.get("shape")
        dimensions = transpose_dimensions(shape, perm) if isinstance(shape, tuple) else None
        record_operation("transpose", (self,), result, {"permutation": permutation})
        return result._with_spec(dimensions, spec.params.get("dtype"))

    def write(self, value: object) -> "Tensor":
        tensor, key = getattr(self, "_selection", (self, None))
        return tensor._write_selection(key, value)

    def matmul(self, other: object) -> "Tensor":
        return self._arithmetic("matmul", other)

    def logical_and(self, other: object) -> "Tensor":
        return self._post("and", {"r": other})

    def logical_not(self) -> "Tensor":
        return self._post("not")

    def logical_or(self, other: object) -> "Tensor":
        return self._post("or", {"r": other})

    def logical_xor(self, other: object) -> "Tensor":
        return self._post("xor", {"r": other})

    def __getitem__(self, bounds: object) -> Tensor | Number:
        return self.slice(bounds)

    def __matmul__(self, other: object) -> "Tensor":
        return self.matmul(other)

    def _arithmetic(self, method: str, other: object) -> Tensor:
        result = self._post(method, {"r": other})
        record_operation(method, (self, other), result)
        return result

    def add(self, other: object) -> Tensor:
        """Add a number or a broadcast-compatible Tensor elementwise."""
        return self._arithmetic("add", other)

    def sub(self, other: object) -> Tensor:
        """Subtract a number or a broadcast-compatible Tensor elementwise."""
        return self._arithmetic("sub", other)

    def mul(self, other: object) -> Tensor:
        """Multiply by a number or a broadcast-compatible Tensor elementwise."""
        return self._arithmetic("mul", other)

    def div(self, other: object) -> Tensor:
        """Divide by a number or a broadcast-compatible Tensor elementwise."""
        return self._arithmetic("div", other)

    def __add__(self, other: object) -> Tensor:
        return self.add(other)

    def __radd__(self, other: object) -> Tensor:
        return self.add(other)

    def __sub__(self, other: object) -> Tensor:
        return self.sub(other)

    def __mul__(self, other: object) -> Tensor:
        return self.mul(other)

    def __rmul__(self, other: object) -> Tensor:
        return self.mul(other)

    def __truediv__(self, other: object) -> Tensor:
        return self.div(other)

    def _tensor_info(self):
        if isinstance(self._form, tuple):
            schema, _ = self._form
            return str(schema[0]), list(schema[1]), schema[2] if len(schema) == 3 else None

        inspect = getattr(self._form, "tensor_info", None)
        return inspect() if inspect is not None else None

    def iter_elements(self) -> Iterator[_Element | tuple[list[int], _Element]]:
        """Stream row-major numbers or full-coordinate sparse entries."""
        elements = getattr(self._form, "tensor_elements", None)
        if elements is None:
            raise TypeError("resolve the Tensor before iterating")
        return elements()

    def __iter__(self) -> Iterator[_Element | Tensor | tuple[int, ...]]:
        """Iterate a resolved Tensor.

        Dense vectors yield numbers, higher dense ranks yield first-axis slices,
        and sparse tensors yield occupied coordinate prefixes.
        """
        return self._iter_items()

    def _iter_items(self, keys_only: bool | None = None):
        iterate = getattr(self._form, "tensor_items", None)
        if iterate is None:
            raise TypeError("resolve the Tensor before iterating")
        return iterate(keys_only)

    def keys(self) -> Iterator[tuple[int, ...]]:
        """Stream occupied coordinate-prefix tuples."""
        return self._iter_items(True)

    def items(self) -> Iterator[tuple[tuple[int, ...], Tensor]]:
        """Stream occupied coordinate prefixes and their dense sub-tensors."""
        return self._iter_items(False)

    def values(self) -> Iterator[Tensor]:
        """Stream the dense sub-tensors of a sparse Tensor."""
        return (block for _, block in self.items())

    @property
    def layout(self) -> str:
        return "sparse" if self.sparse_axis is not None else "dense"

    @property
    def sparse_axis(self) -> int | None:
        """The last axis of the sparse key, or None for a dense Tensor."""
        info = self._tensor_info()
        if info is None:
            raise AttributeError("Tensor layout requires a declared schema or host result")
        return info[2]

__all__ = ["Tensor"]
