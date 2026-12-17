from __future__ import annotations

import operator
from typing import (
    TYPE_CHECKING,
    Generic,
    Iterator,
    Mapping,
    Sequence,
    TypeVar,
    cast,
    get_args,
    get_origin,
    overload,
)

from ...opref import OpRef as RuntimeOpRef
from ...ref import Ref
from ...uri import URI
from ..base import State, _common_type, _from_hint, form_of
from .opdef import OpDef

if TYPE_CHECKING:
    from ...collection.tensor import Tensor


T = TypeVar("T", bound=State)


def autobox(obj: object) -> State:
    from ..value import _construct_value

    request = obj.op if isinstance(obj, Ref) else form_of(obj)
    if isinstance(request, RuntimeOpRef):
        from ...context import _active_context

        context = _active_context()
        if context is None or context._lower_request is None:
            raise TypeError("runtime requests must be lowered by the Library compiler")
        op = context._lower_request(request)
        return obj._with_form(op) if isinstance(obj, State) else _typed_from_op_ref(op)

    if isinstance(obj, TCRef):
        return _typed_from_tcref(obj)
    if isinstance(obj, OpDef):
        return Scalar(obj)
    if isinstance(obj, State):
        return obj
    if isinstance(obj, dict):
        return Map(obj)
    if isinstance(obj, (list, tuple)):
        return Tuple(obj)

    tensor = _tensor_from_native(obj)
    return tensor if tensor is not None else _construct_value(obj)


def _tensor_from_native(obj: object) -> "State | None":
    # NumPy arrays become ordinary canonical Tensor literals.
    module = type(obj).__module__
    if not (module == "numpy" or module.startswith("numpy.")):
        return None

    from numpy import ndarray

    if not isinstance(obj, ndarray):
        return None

    from ...collection.tensor import Tensor

    dtype = str(obj.dtype)
    if obj.dtype.kind == "c":
        from ..value import C64, C128

        # NumPy counts both components in a complex dtype's width.
        if (number_type := {8: C64, 16: C128}.get(obj.dtype.itemsize)) is not None:
            dtype = str(URI(number_type))

    return Tensor.dense(dtype, obj.shape, (value.item() for value in obj.flat))


def _normalize_opdef_form(form: Sequence[tuple[str, object]]) -> tuple[tuple[str, State], ...]:
    out: list[tuple[str, State]] = []
    for name, value in form:
        if not isinstance(name, str):
            raise TypeError("OpDef form entries must use string ids")
        out.append((name, autobox(value)))
    return tuple(out)


def id(name: str) -> "Scalar":
    return Symbol(IdRef(name))


def scalar_for_hint(name: str, hint: object) -> State:
    cls = get_origin(hint) or hint
    return _from_hint(hint if isinstance(cls, type) and issubclass(cls, State) else Scalar, IdRef(name))


def _typed_from_op_ref(op_ref: OpRef) -> Scalar:
    subject = op_ref.subject
    if not isinstance(subject, str):
        return Symbol(op_ref)
    ref = op_ref

    exact_dispatch: dict[str, type[Scalar]] = {
        str(URI(Scalar, "reflect", "ref_parts")): Tuple,
        str(URI(OpDef, "reflect", "form")): Tuple,
        str(URI(OpDef, "reflect", "scalars")): Tuple,
        str(URI(OpDef, "reflect", "last_id")): String,
    }
    wrapper = exact_dispatch.get(subject)
    if wrapper is not None:
        return wrapper(ref)

    return Symbol(op_ref)


def _branch_result(branch: object) -> State:
    value = autobox(branch)
    form = form_of(value)
    # Cond executes an OpDef branch and returns its final provider.
    if isinstance(form, OpDef) and form.form:
        value = form.form[-1][1]
    return value


def _typed_from_tcref(ref: TCRef) -> State:
    ref_form = form_of(ref)
    if isinstance(ref_form, OpRef):
        return _typed_from_op_ref(ref_form)
    if isinstance(ref_form, Cond):
        left, right = _branch_result(ref_form.then), _branch_result(ref_form.or_else)
        result_type = _common_type(left._operation_result_type(), right._operation_result_type())
        if isinstance(left, Map) and isinstance(right, Map) and result_type is Map:
            return Map._conditional(ref_form, left, right)
    elif isinstance(ref_form, After):
        result_type = autobox(ref_form.then)._operation_result_type()
    elif isinstance(ref_form, While):
        result_type = autobox(ref_form.state)._operation_result_type()
    elif isinstance(ref_form, ForEach):
        return Scalar(ref_form)
    else:
        return Symbol(ref)

    # A computed result cannot forward writes to an unselected branch
    # or skip a dependency by writing directly to a selection's parent.
    return _from_hint(result_type, ref_form)


def while_loop(
    cond: "Scalar | Value | object",
    op: "Scalar | Value | object",
    state: "Scalar | Value | object",
) -> State:
    while_ref = While(
        autobox(cond),
        autobox(op),
        autobox(state),
    )
    return autobox(while_ref)


def cond(
    condition: "TCRef | Scalar | OpRef | IdRef | object",
    then: "Scalar | Value | object",
    or_else: "Scalar | Value | object",
) -> State:
    if isinstance(condition, TCRef):
        cond_ref = condition
    else:
        cond_form = form_of(autobox(condition))
        cond_ref = cond_form if isinstance(cond_form, TCRef) else None
    if cond_ref is None:
        raise TypeError("cond condition must be a ref")
    cond_node = Cond(
        cond_ref,
        autobox(then),
        autobox(or_else),
    )
    return autobox(cond_node)


def after(
    dependency: "Scalar | Value | object",
    then: "Scalar | Value | object",
) -> "State":
    after_ref = After(autobox(dependency), autobox(then))
    return autobox(after_ref)


def for_each(
    items: "Scalar | Value | object",
    *,
    item_name: str,
    op: "OpDef",
) -> "Scalar":
    return autobox(ForEach(autobox(items), autobox(op), item_name))


class _Equality(Generic[T]):
    def eq(self, other: object) -> T:
        return self._compare("eq", other, "eq")

    def ne(self, other: object) -> T:
        return self._compare("ne", other, "ne")

    def __eq__(self, other: object) -> T:
        return self.eq(other)

    def __ne__(self, other: object) -> T:
        return self.ne(other)


class Comparable(_Equality[T]):
    def gt(self, other: object) -> T:
        return self._compare("gt", other, "lt")

    def ge(self, other: object) -> T:
        return self._compare("ge", other, "le")

    def lt(self, other: object) -> T:
        return self._compare("lt", other, "gt")

    def le(self, other: object) -> T:
        return self._compare("le", other, "ge")

    def __gt__(self, other: object) -> T:
        return self.gt(other)

    def __ge__(self, other: object) -> T:
        return self.ge(other)

    def __lt__(self, other: object) -> T:
        return self.lt(other)

    def __le__(self, other: object) -> T:
        return self.le(other)


class Scalar(_Equality["Bool"], State):
    """A symbolic scalar for Python authoring and reflection."""

    __uri__: URI = URI(State, "scalar")

    @property
    def op(self):
        return _as_opref(self._form)

    def _compare(self, method: str, other: object, reverse: str) -> State:
        right = autobox(other)
        if not isinstance(right, Scalar):
            if isinstance(right, Comparable):
                return getattr(right, reverse)(self)
            raise TypeError("expected a scalar comparison operand")

        if _literal_operand(self):
            if _literal_operand(right):
                from ..._native import _value_binary
                from ..value import Bool as ValueBool

                if method not in ("eq", "ne") and isinstance(self, String) and isinstance(right, String):
                    return ValueBool(getattr(operator, method)(_scalar_form(self), _scalar_form(right)))
                return cast(Bool, _value_binary(method, self, right))

            if _as_opref(_scalar_form(right)) is not None:
                return right._post(reverse, {"r": self}, rtype=Bool)

        return self._post(method, {"r": right}, rtype=Bool)

    def _reflect(self, subject: str, payload_key: str, payload_value: object, *, rtype: type["Scalar"]) -> "Scalar":
        return rtype._post_ref(subject, {payload_key: payload_value})

    def class_(self) -> "Scalar":
        return self._reflect(str(URI(Scalar, "reflect", "class")), "scalar", self, rtype=Scalar)

    def ref_parts(self) -> "Tuple":
        return cast(Tuple, self._reflect(str(URI(Scalar, "reflect", "ref_parts")), "scalar", self, rtype=Tuple))

    def reflect_form(self) -> "Tuple":
        return cast(Tuple, self._reflect(str(URI(OpDef, "reflect", "form")), "op", self, rtype=Tuple))

    def reflect_last_id(self) -> "String":
        return cast(String, self._reflect(str(URI(OpDef, "reflect", "last_id")), "op", self, rtype=String))

    def reflect_scalars(self) -> "Tuple":
        return cast(Tuple, self._reflect(str(URI(OpDef, "reflect", "scalars")), "op", self, rtype=Tuple))

# Import ref types after Scalar is defined so TCRef can subclass Scalar without a cycle.
from .refs import (
    After,
    Cond,
    ForEach,
    IdRef,
    OpRef,
    TCRef,
    While,
)


def _as_opref(value: object) -> object | None:
    return value if isinstance(value, (RuntimeOpRef, TCRef)) else None


def _is_concat_operand(left: object, raw: object) -> bool:
    return isinstance(left, (Tuple, Map, String)) or isinstance(raw, (list, tuple, dict, str))


def _reverse_post_call(
    owner: Scalar,
    other: object,
    *,
    method: str,
    rtype: type[Scalar],
    chain_type: type[Scalar] | None = None,
) -> Scalar:
    left = autobox(other)
    if chain_type is not None and isinstance(left, chain_type):
        return getattr(left, method)(owner)
    return left._post(method, {"r": owner}, rtype=rtype)


def _seq_form_or_none(obj: object) -> Sequence | None:
    return obj if isinstance(obj, Sequence) and not isinstance(obj, (str, bytes, bytearray)) else None


def _map_form_or_none(obj: object) -> Mapping | None:
    return obj if isinstance(obj, Mapping) else None


def _scalar_form(value: object) -> object:
    from ..value import Value

    form = form_of(value)
    return form_of(form) if isinstance(form, Value) else form


def _literal_operand(value: Scalar) -> bool:
    form = _scalar_form(value)
    if isinstance(form, list) and isinstance(value, Tuple):
        from ...context import _active_context

        # A tuple in an authored expression may itself contain references.
        return _active_context() is None
    return form is None or isinstance(form, (int, float, complex, str, bytes))


def _literal_map(value: Scalar) -> Mapping:
    form = _map_form_or_none(_scalar_form(value))
    if form is None:
        raise TypeError("resolve the Map before reading its entries")
    return form


def _literal_tuple(value: Scalar) -> Sequence:
    form = _seq_form_or_none(_scalar_form(value))
    if form is None:
        raise TypeError("resolve the Tuple before reading its elements")
    return form


def _element_type(subject: State):
    args = get_args(subject._operation_result_type())
    return args[0] if args else Symbol


def _get_item(subject: Scalar, key: object) -> State:
    if form_of(key) is None:
        raise TypeError("an index is required")
    return subject._get(key=key, rtype=_element_type(subject))


class Numeric(Scalar, Comparable["Bool"]):
    def add(self, other: "Scalar | Value | object") -> "Numeric":
        return self._post("add", {"r": other}, rtype=Numeric)

    def __add__(self, other: object) -> "Numeric":
        return self.add(other)

    def __radd__(self, other: object) -> "Numeric":
        return cast(Numeric, _reverse_post_call(self, other, method="add", rtype=Numeric, chain_type=Numeric))


class Iterable(Scalar, Generic[T]):
    def len(self) -> "Number":
        return self._post("len", rtype=Number)

    def get(self, index: object) -> T:
        return _get_item(self, index)

    @overload
    def __getitem__(self, index: int | Scalar) -> T: ...

    @overload
    def __getitem__(self, index: slice) -> Iterable[T]: ...

    def __getitem__(self, index: object) -> T | Iterable[T]:
        if isinstance(index, slice):
            if index.step is not None:
                raise NotImplementedError(f"slice with step: {index}")
            start = 0 if index.start is None else index.start
            stop = self.len() if index.stop is None else index.stop
            return self.slice(start, stop)
        return self.get(index)

    def slice(self, start: object, stop: object) -> "Iterable":
        return self._post("slice", {"start": start, "stop": stop})

    def concat(self, other: "Scalar | Value | object") -> "Iterable":
        return self._post("concat", {"r": other})


class Symbol(Numeric, Iterable):
    def __add__(self, other: object) -> "Symbol":
        right = autobox(other)
        method = "concat" if _is_concat_operand(right, other) else "add"
        return self._post(method, {"r": right}, rtype=Symbol)

    def __radd__(self, other: object) -> "Symbol":
        left = autobox(other)
        method = "concat" if _is_concat_operand(left, other) else "add"
        return left._post(method, {"r": self}, rtype=Symbol)


class Number(Numeric):
    def _arithmetic(self, method: str, other: object) -> Number | Tensor:
        right = autobox(other)
        if not isinstance(right, Scalar):
            from ...collection.tensor import Tensor

            if isinstance(right, Tensor) and method in ("add", "mul"):
                return getattr(right, method)(self)
            raise TypeError(f"unsupported Number {method} operand {type(right).__name__}")

        if isinstance(_scalar_form(self), (int, float, complex)) and isinstance(
            _scalar_form(right), (int, float, complex)
        ):
            from ..._native import _value_binary

            return cast(Number, _value_binary(method, self, right))

        from ..value import Number as ValueNumber

        return self._post(method, {"r": right}, rtype=ValueNumber)

    def _reverse_arithmetic(self, method: str, other: object) -> "Number":
        left = autobox(other)
        if isinstance(left, Number):
            return getattr(left, method)(self)
        return left._post(method, {"r": self}, rtype=Number)

    def add(self, other: object) -> Number | Tensor:
        return self._arithmetic("add", other)

    def sub(self, other: "Scalar | Value | object") -> "Number":
        return self._arithmetic("sub", other)

    def mul(self, other: object) -> Number | Tensor:
        return self._arithmetic("mul", other)

    def div(self, other: "Scalar | Value | object") -> "Number":
        return self._arithmetic("div", other)

    def __add__(self, other: object) -> Number | Tensor:
        return self.add(other)

    def __radd__(self, other: object) -> "Number":
        return self._reverse_arithmetic("add", other)

    def __sub__(self, other: object) -> "Number":
        return self.sub(other)

    def __rsub__(self, other: object) -> "Number":
        return self._reverse_arithmetic("sub", other)

    def __mul__(self, other: object) -> Number | Tensor:
        return self.mul(other)

    def __rmul__(self, other: object) -> "Number":
        return self._reverse_arithmetic("mul", other)

    def __truediv__(self, other: object) -> "Number":
        return self.div(other)

    def __rtruediv__(self, other: object) -> "Number":
        return self._reverse_arithmetic("div", other)


class Bool(Number):
    def logical_and(self, other: "Scalar | Value | object") -> "Bool":
        return self._post("and", {"r": other}, rtype=Bool)

    def logical_not(self) -> "Bool":
        return self._post("not", rtype=Bool)

    def logical_or(self, other: "Scalar | Value | object") -> "Bool":
        return self._post("or", {"r": other}, rtype=Bool)

    def logical_xor(self, other: "Scalar | Value | object") -> "Bool":
        return self._post("xor", {"r": other}, rtype=Bool)


def _reduce_scalar(
    owner: Scalar,
    op: "OpDef | Scalar | object",
    value: "Scalar | Value | object",
    item_name: str | None,
) -> Scalar:
    from .reduce import infer_reduce_item_name
    from .refs import _validate_id

    if item_name is None:
        item_name = infer_reduce_item_name(op, value)
    item_name = _validate_id(item_name)
    return owner._post("reduce", {"item_name": item_name, "op": op, "value": value}, rtype=Scalar)


class Tuple(Iterable[T]):
    """An ordered sequence of States or a reference to one."""

    __uri__ = URI(Scalar, "tuple")

    def __init__(self, value: object):
        if _as_opref(value) is not None:
            super().__init__(value)
            return

        items = _seq_form_or_none(value)
        if items is None:
            raise TypeError("expected tuple value")
        super().__init__([autobox(item) for item in items])

    @classmethod
    def _uri_for_hint(cls, hint):
        from ..value import Value

        return URI(Value, "tuple") if get_args(hint) == (Value,) else cls.__uri__

    _iteration_type = property(_element_type)

    @classmethod
    def _from_values(cls, form):
        from ..value import Value

        return _from_hint(cls[Value], form)

    def _lower(self, scope):
        from ..value import Value

        if _element_type(self) is Value and isinstance(self._form, list):
            return scope.value_tuple(self._form)
        return self._form

    def __iter__(self) -> Iterator[T]:
        return iter(_literal_tuple(self))

    def __len__(self) -> int:
        return len(_literal_tuple(self))

    def len(self) -> "Number":
        form = _seq_form_or_none(_scalar_form(self))
        if form is not None:
            return Number(len(form))
        return super().len()

    def head(self) -> T:
        return self._post("head", rtype=_element_type(self))

    def tail(self) -> "Tuple[T]":
        return self._post("tail")

    def concat(self, other: "Scalar | Value | object") -> "Tuple":
        form = _seq_form_or_none(form_of(self))
        right = autobox(other)
        right_form = _seq_form_or_none(form_of(right))
        hint = self._operation_result_type()
        if hint != right._operation_result_type() or get_origin(hint) is not Tuple:
            hint = Tuple
        if form is not None and right_form is not None:
            return _from_hint(hint, [*form, *right_form])
        return self._post("concat", {"r": right}, rtype=hint)

    def get(self, index: "Scalar | Value | object") -> T:
        form = _seq_form_or_none(_scalar_form(self))
        if form is not None and isinstance(index, int):
            return form[index]
        return super().get(index)

    def slice(self, start: "Scalar | Value | object", stop: "Scalar | Value | object") -> "Tuple":
        form = _seq_form_or_none(form_of(self))
        start_literal = _scalar_form(start)
        stop_literal = _scalar_form(stop)
        if form is not None and isinstance(start_literal, (int, float)) and isinstance(stop_literal, (int, float)):
            for bound in (start_literal, stop_literal):
                if not -(1 << 63) <= bound < (1 << 63) or int(bound) != bound:
                    raise ValueError("tuple slice bounds must be signed 64-bit integers")
            return self._with_form(form[int(start_literal) : int(stop_literal)])
        return self._post("slice", {"start": start, "stop": stop})

    def __add__(self, other: object) -> "Tuple":
        return self.concat(other)

    def __radd__(self, other: object) -> "Tuple":
        return cast(Tuple, _reverse_post_call(self, other, method="concat", rtype=Tuple, chain_type=Tuple))

    def reduce(
        self,
        *,
        op: "OpDef | Scalar | object",
        value: "Scalar | Value | object",
        item_name: str | None = None,
    ) -> Scalar:
        return _reduce_scalar(self, op, value, item_name)


class Map(Scalar, Generic[T]):
    """A mapping from string keys to States or a reference to one."""

    __uri__ = URI(Scalar, "map")

    def __init__(self, value: object):
        if _as_opref(value) is not None:
            super().__init__(value)
            return

        if not isinstance(value, Mapping):
            raise TypeError("expected map value")

        items = {}
        for key, item in value.items():
            if not isinstance(key, str):
                raise TypeError("expected map key to be a string")
            items[key] = autobox(item)
        super().__init__(items)

    @classmethod
    def _conditional(cls, ref, left, right):
        # An assignment branch returns a map of independently typed bindings.
        def fields(branch):
            form = form_of(branch)
            if isinstance(form, After):
                form = form_of(form.then)
            return form if isinstance(form, dict) else {}

        a, b = fields(left), fields(right)
        result = cls._from_form(ref)
        result._fields = {
            key: _common_type(a[key]._operation_result_type(), b[key]._operation_result_type())
            for key in a.keys() & b.keys()
        }
        return result

    def _with_form(self, form):
        value = super()._with_form(form)
        if hasattr(self, "_fields"):
            value._fields = self._fields
        return value

    @property
    def _iteration_type(self):
        from ..value import String

        return String

    def __iter__(self) -> Iterator[str]:
        return iter(self.keys())

    def keys(self):
        return _literal_map(self).keys()

    def items(self):
        return _literal_map(self).items()

    def values(self):
        return _literal_map(self).values()

    def len(self) -> "Number":
        form = _map_form_or_none(_scalar_form(self))
        if form is not None:
            return Number(len(form))
        return self._post("len", rtype=Number)

    def get(self, index: "Scalar | Value | object") -> T:
        form = _map_form_or_none(_scalar_form(self))
        if form is not None and isinstance(index, str):
            return form[index]
        if isinstance(index, str) and index in getattr(self, "_fields", ()):
            return self._get(key=index, rtype=self._fields[index])
        return _get_item(self, index)

    def __getitem__(self, index: "Scalar | Value | object") -> T:
        return self.get(index)

    def reduce(
        self,
        *,
        op: "OpDef | Scalar | object",
        value: "Scalar | Value | object",
        item_name: str | None = None,
    ) -> Scalar:
        return _reduce_scalar(self, op, value, item_name)


class String(Scalar, Comparable["Bool"]):
    def render(self, params: dict[str, object] | None = None, **kwargs: object) -> "String":
        if params is not None and kwargs:
            raise ValueError("String.render accepts a dict or kwargs, not both")

        render_params = kwargs if params is None else params
        template = _scalar_form(self)
        if isinstance(template, str) and all(
            isinstance(value, (str, bool, int, float, URI)) for value in render_params.values()
        ):
            from ..._native import _render_string

            return self._from_form(_render_string(template, render_params))

        return self._post("render", render_params)

    def concat(self, other: "Scalar | Value | object") -> "String":
        return self._post("concat", {"r": other}, rtype=String)

    def __add__(self, other: object) -> "String":
        return self.concat(other)

    def __radd__(self, other: object) -> "String":
        return cast(String, _reverse_post_call(self, other, method="concat", rtype=String, chain_type=String))
