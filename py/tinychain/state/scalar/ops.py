from __future__ import annotations

from abc import ABC, abstractmethod
from typing import TYPE_CHECKING, Mapping

from ..base import State

if TYPE_CHECKING:
    from . import Scalar, Tuple
    from ..value import Value


class Op(ABC):
    """A callable operation identified by its verb and subject."""

    __slots__ = ("subject",)

    def __init__(self, subject: str):
        self.subject = subject

    def __eq__(self, other: object) -> bool:
        return type(self) is type(other) and self.subject == other.subject

    def __hash__(self) -> int:
        return hash((type(self), self.subject))

    @abstractmethod
    def __call__(self, *args, **kwargs) -> Scalar:
        ...


def _key(op: Op, key: Value | Tuple[Value] | None):
    from . import Tuple
    from ..value import Null, Value

    if key is None:
        return Null()
    if isinstance(key, Value) or (isinstance(key, Tuple) and key._operation_result_type() == Tuple[Value]):
        return key
    raise TypeError(f"{type(op).__name__} expects key to be a Value")


class Get(Op):
    __slots__ = ()

    def __call__(self, key: Value | Tuple[Value] | None = None) -> "Scalar":
        from . import Scalar

        return Scalar._get_ref(self.subject, _key(self, key))


class Put(Op):
    __slots__ = ()

    def __call__(self, key: Scalar, value: State) -> Scalar:
        from . import Scalar

        if not isinstance(key, Scalar):
            raise TypeError("Put expects a scalar key")
        if not isinstance(value, State):
            raise TypeError("Put expects value to be a State")

        return Scalar._put_ref(self.subject, key, value)


class Post(Op):
    __slots__ = ()

    def __call__(self, params: Mapping[str, State]) -> Scalar:
        from . import Scalar

        if not isinstance(params, Mapping):
            raise TypeError("Post expects params to be a map of State values")

        for key, value in params.items():
            if not isinstance(key, str):
                raise TypeError("Post params keys must be strings")
            if not isinstance(value, State):
                raise TypeError("Post expects params to be a map of State values")

        return Scalar._post_ref(self.subject, params)


class Delete(Op):
    __slots__ = ()

    def __call__(self, key: Value | Tuple[Value] | None = None) -> "Scalar":
        from . import Scalar

        return Scalar._delete_ref(self.subject, _key(self, key))
