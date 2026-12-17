from __future__ import annotations

from collections.abc import Mapping, Sequence

from .base import State, form_of
from .scalar.refs import ControlRef, OpRef, TCRef


def _freeze_shape(value: object) -> object:
    if isinstance(value, State) and not isinstance(value, TCRef):
        return type(value), _freeze_shape(form_of(value))
    if value is None or isinstance(value, (bool, int, float, complex, str, bytes)):
        return value
    if isinstance(value, Mapping):
        return tuple((key, _freeze_shape(val)) for key, val in sorted(value.items()))
    if isinstance(value, Sequence) and not isinstance(value, (str, bytes, bytearray)):
        return tuple(_freeze_shape(item) for item in value)
    return value


def subject_of(owner: object) -> str:
    from .value import Link

    # An explicit Link subject names a destination. An operation on the
    # Link value itself must use a lexical binding like any other literal.
    if isinstance(owner, Link) and isinstance(path := form_of(owner), str):
        return path
    return _value_subject(owner)


def _value_subject(owner: object) -> str:
    from ..context import _bind_subject

    if isinstance(owner, State) and (subject := owner._direct_subject()) is not None:
        return subject
    if (subject := _bind_subject(owner)) is not None:
        return subject
    if isinstance(form_of(owner), (OpRef, ControlRef)):
        raise TypeError("an intermediate operation requires a lexical Context; use scoped_context() or bind its result")
    raise TypeError("expected a State id ref for an op subject")
