from __future__ import annotations

import cmath

from ..uri import URI
from . import scalar
from .base import State, form_of
from .scalar import _as_opref


class Value(scalar.Scalar):
    __uri__: URI = URI(State, "scalar", "value")

    def __init__(self, value: object = None):
        super().__init__(value)

    def _lower(self, scope):
        op = self.op
        return op if op is not None else self._lower_literal(scope)

    def _lower_literal(self, scope):
        return self._form


def _construct_value(obj: object) -> Value:
    # Native construction is distinct from decoding untyped wire text.
    if obj is None:
        return Null()
    if isinstance(obj, URI):
        return Link(obj)
    if isinstance(obj, bool):
        return Bool(obj)
    if isinstance(obj, (int, float)):
        return Number(obj)
    if isinstance(obj, complex):
        return Complex(obj)
    if isinstance(obj, str):
        return String(obj)
    if isinstance(obj, bytes):
        return Bytes(obj)
    raise TypeError(f"cannot construct Value from {type(obj).__name__}")


class Null(Value):
    __uri__: URI = URI(Value, "none")

    def __init__(self):
        super().__init__(None)


class Link(Value):
    __uri__: URI = URI(Value, "link")

    def _lower_literal(self, scope):
        return scope.link(self._form)

    def __init__(self, value: URI | str):
        if not isinstance(value, (URI, str)):
            raise TypeError("expected link value")

        from .. import _native

        super().__init__(_native._link_text(str(value)))


class Bytes(Value):
    __uri__: URI = URI(Value, "bytes")

    def __init__(self, value: bytes):
        if not isinstance(value, bytes):
            raise TypeError("expected bytes")
        super().__init__(value)


class String(Value, scalar.String):
    __uri__: URI = URI(Value, "string")

    def __init__(self, value: str | object):
        if _as_opref(value) is None and not isinstance(value, str):
            raise TypeError("expected string value")

        super().__init__(value)


class Number(Value, scalar.Number):
    __uri__: URI = URI(Value, "number")

    def _lower_literal(self, scope):
        return scope.number(self._form, str(URI(type(self))))

    def __init__(self, value: bool | int | float | object):
        op = _as_opref(value)
        if op is not None:
            super().__init__(op)
            return

        if not isinstance(value, (bool, int, float)):
            raise TypeError("expected number value")

        super().__init__(value)


class Integer(Number):
    __uri__: URI = URI(Number, "int")

    def __init__(self, value: int | object):
        op = _as_opref(value)
        if op is not None:
            super().__init__(op)
            return

        if isinstance(value, bool):
            raise TypeError("bool is not an integer")
        if not isinstance(value, int):
            raise TypeError("expected integer value")

        super().__init__(value)


class Float(Number):
    __uri__: URI = URI(Number, "float")

    def __init__(self, value: int | float | object):
        op = _as_opref(value)
        if op is not None:
            super().__init__(op)
            return

        if isinstance(value, bool):
            raise TypeError("bool is not a float")
        if not isinstance(value, (int, float)):
            raise TypeError("expected float value")

        super().__init__(float(value))


class Complex(Number):
    __uri__: URI = URI(Number, "complex")

    def __init__(self, value: complex | object):
        op = _as_opref(value)
        if op is not None:
            super().__init__(op)
            return

        if not isinstance(value, complex):
            raise TypeError("expected complex value")

        Value.__init__(self, value)

    def conjugate(self) -> "Complex":
        if self.op is None:
            value_form = form_of(self)
            assert isinstance(value_form, complex)
            return Complex(value_form.conjugate())

        return self._post("conjugate", rtype=Complex)

    def exp(self) -> "Complex":
        if self.op is None:
            value_form = form_of(self)
            assert isinstance(value_form, complex)
            return Complex(cmath.exp(value_form))

        return self._post("exp", rtype=Complex)

    def log(self) -> "Complex":
        if self.op is None:
            value_form = form_of(self)
            assert isinstance(value_form, complex)
            return Complex(cmath.log(value_form))

        return self._post("log", rtype=Complex)


class I64(Integer):
    __uri__: URI = URI(Integer, "64")


class U64(Integer):
    __uri__: URI = URI(Number, "uint", "64")

    def __init__(self, value: int | object):
        super().__init__(value)

        if self.op is None:
            value_form = form_of(self)
            assert isinstance(value_form, int)
            if value_form < 0:
                raise ValueError("u64 cannot be negative")


class F32(Float):
    __uri__: URI = URI(Float, "32")


class F64(Float):
    __uri__: URI = URI(Float, "64")


class C64(Complex):
    __uri__: URI = URI(Complex, "32")


class C128(Complex):
    __uri__: URI = URI(Complex, "64")


class Bool(Number, scalar.Bool):
    """A Boolean literal or a reference to a Boolean result."""

    __uri__ = URI(Number, "bool")

    def __init__(self, value: object):
        if not isinstance(value, bool) and _as_opref(value) is None:
            raise TypeError("expected a boolean value")
        super().__init__(value)


# The native Value exports also supply the type hints for declared columns.
_VALUE_TYPES = (
    Value, Null, Link, Bool, Bytes, String,
    Number, Integer, I64, U64, Float, F32, F64, Complex, C64, C128,
)


def _value_type(dtype: URI):
    for cls in _VALUE_TYPES:
        if cls.__uri__ == dtype:
            return cls
    if dtype == URI(scalar.Tuple[Value]):
        return scalar.Tuple[Value]
    return scalar.Symbol
