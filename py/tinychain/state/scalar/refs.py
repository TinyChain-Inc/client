from __future__ import annotations

from typing import TYPE_CHECKING, Mapping, Sequence

from . import Scalar
from ...uri import URI
from ..base import State

if TYPE_CHECKING:
    from . import OpDef
    from ..value import Value


_RESERVED_ID_PATTERNS = (
    "/", "..", "~", "$", "`", "&", "|", "=", "^", "{", "}", "<", ">",
    "'", '"', "?", ":", "@", "#", "(", ")",
)


def _validate_id(name: str) -> str:
    if not isinstance(name, str):
        raise TypeError("TinyChain IDs must be strings")
    if not name:
        raise ValueError("TinyChain IDs cannot be empty")
    if any(ord(char) < 0x20 for char in name):
        raise ValueError("TinyChain IDs cannot contain ASCII control characters")
    if any(char.isspace() for char in name):
        raise ValueError("TinyChain IDs cannot contain whitespace")
    for pattern in _RESERVED_ID_PATTERNS:
        if pattern in name:
            raise ValueError(f"TinyChain ID {name!r} contains reserved pattern {pattern!r}")
    return name


def _subject_str(subject: str | URI | State) -> str:
    if isinstance(subject, State):
        from .._ops import subject_of

        return subject_of(subject)
    return str(subject)


class TCRef(Scalar):
    __uri__: URI = URI(Scalar, "ref")
    __ne__ = object.__ne__

    def __init__(self, form: "TCRef | Scalar"):
        if form is self:
            Scalar.__init__(self, self)
            return

        if isinstance(form, TCRef):
            super().__init__(form._form)
            return

        if not isinstance(form, Scalar):
            raise TypeError("TCRef form must be TCRef or Scalar")

        super().__init__(form)

    def _parts(self):
        from .._ops import _freeze_shape

        # Compare syntax without invoking symbolic operators on the operands.
        return _freeze_shape(self._form)

    def __eq__(self, other: object) -> bool:
        return type(self) is type(other) and self._parts() == other._parts()

    def __hash__(self) -> int:
        return hash((type(self), self._parts()))

    def requires(self, required: set[str]) -> None:
        from ..._lexical import requires

        requires(self, required)


class OpRef(TCRef):
    """
    An IR-shaped OpRef encoding used by `tc-ir` and op-graph payloads.

    This is distinct from the runtime `tinychain.OpRef` request stub (HTTP method/path/body).
    """

    __uri__: URI = URI(TCRef, "op")

    METHOD: str = ""

    def __init__(self, subject: str | URI, arguments: object):
        super().__init__(self)
        subject = _subject_str(subject)
        if not isinstance(subject, str):
            raise TypeError(f"expected op subject to be str, got {type(subject).__name__}")
        self._subject = subject
        self._arguments = arguments

    @property
    def method(self) -> str:
        return type(self).METHOD

    @property
    def subject(self) -> str:
        return self._subject

    __eq__ = object.__eq__
    __hash__ = object.__hash__

    def _argument_form(self) -> object:
        return self._arguments


class GetOpRef(OpRef):
    def _lower(self, scope):
        return scope.get(self.subject, self._arguments)

    METHOD = "GET"

    def __init__(self, subject: str | URI, key: "Scalar | Value | object" = None):
        from . import autobox

        super().__init__(subject, autobox(key))


class PutOpRef(OpRef):
    def _lower(self, scope):
        key, value = self._arguments
        return scope.put(self.subject, key, value)

    METHOD = "PUT"

    def __init__(self, subject: str | URI, key: "Scalar | Value | object", value: "Scalar | Value | object"):
        from . import autobox

        super().__init__(subject, (autobox(key), autobox(value)))


class PostOpRef(OpRef):
    def _lower(self, scope):
        return scope.post(self.subject, self._arguments)

    METHOD = "POST"

    def __init__(self, subject: str | URI, params: Mapping[str, "Scalar | Value | object"]):
        from . import autobox

        super().__init__(subject, {key: autobox(value) for key, value in sorted(params.items())})


class DeleteOpRef(OpRef):
    def _lower(self, scope):
        return scope.delete(self.subject, self._arguments)

    METHOD = "DELETE"

    def __init__(self, subject: str | URI, key: "Scalar | Value | object" = None):
        from . import autobox

        super().__init__(subject, autobox(key))


class IdRef(TCRef):
    def _lower(self, scope):
        return scope.idref(self.name)

    def __init__(self, name: str):
        super().__init__(self)
        self.name = _validate_id(name)

    def __eq__(self, other: object) -> bool:
        return isinstance(other, IdRef) and self.name == other.name

    def __hash__(self) -> int:
        return hash(self.name)

    def key(self) -> str:
        return f"${self.name}"


class ControlRef(TCRef):
    __slots__ = ()

    def __init__(self):
        super().__init__(self)

    def _parts(self):
        from .._ops import _freeze_shape

        return tuple(_freeze_shape(getattr(self, field)) for field in self.__slots__)


class After(ControlRef):
    __slots__ = ("when", "then")

    def _lower(self, scope):
        return scope.after(self.when, self.then)

    def __init__(self, when: "Scalar", then: "Scalar"):
        super().__init__()
        self.when = when
        self.then = then


class While(ControlRef):
    __slots__ = ("cond", "op", "state")

    def _lower(self, scope):
        return scope.while_loop(self.cond, self.op, self.state)

    def __init__(self, cond: "Scalar", op: "Scalar", state: "Scalar"):
        super().__init__()
        self.cond = cond
        self.op = op
        self.state = state


class Cond(ControlRef):
    __slots__ = ("cond", "then", "or_else")

    def _lower(self, scope):
        return scope.cond(self.cond, self.then, self.or_else)

    def __init__(self, cond: "TCRef", then: "Scalar", or_else: "Scalar"):
        super().__init__()
        self.cond = cond
        self.then = then
        self.or_else = or_else


class ForEach(ControlRef):
    __slots__ = ("items", "op", "item_name")

    def _lower(self, scope):
        return scope.for_each(self.items, self.op, self.item_name)

    def __init__(self, items: "Scalar", op: "Scalar", item_name: str):
        from ...collection.tensor import Tensor

        if isinstance(items, Tensor):
            raise TypeError("cannot iterate a Tensor in for_each")
        super().__init__()
        self.items = items
        self.op = op
        self.item_name = _validate_id(item_name)
