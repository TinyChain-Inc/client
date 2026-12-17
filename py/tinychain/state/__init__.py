from typing import TypeAlias

from .scalar import (
    Map,
    Scalar,
    Tuple,
    autobox,
    after,
    cond,
    id,
    scalar_for_hint,
    while_loop,
    for_each,
)
from .scalar.opdef import DeleteOpDef, GetOpDef, OpDef, PostOpDef, PutOpDef
from .scalar.ops import Delete, Get, Op, Post, Put
from .scalar.refs import (
    After,
    Cond,
    DeleteOpRef,
    ForEach,
    GetOpRef,
    IdRef,
    OpRef,
    PostOpRef,
    PutOpRef,
    TCRef,
    While,
)
from ._ops import subject_of
from . import collection
from .collection import Collection
from ..collection.tensor import Tensor as _Tensor
from .value import (
    _VALUE_TYPES,
    Bool,
    Bytes,
    C64,
    C128,
    Complex,
    F32,
    F64,
    Float,
    I64,
    Integer,
    Link,
    Null,
    Number,
    String,
    U64,
    Value,
)
from .base import State, form_of

Numeric: TypeAlias = Scalar | _Tensor

__all__ = [
    "Op",
    "Cond",
    "After",
    "Delete",
    "DeleteOpDef",
    "DeleteOpRef",
    "Get",
    "GetOpDef",
    "GetOpRef",
    "OpRef",
    "IdRef",
    "OpDef",
    "Post",
    "PostOpDef",
    "PostOpRef",
    "Put",
    "PutOpDef",
    "PutOpRef",
    "Scalar",
    "Numeric",
    "TCRef",
    "While",
    "ForEach",
    "State",
    *(cls.__name__ for cls in _VALUE_TYPES),
    "Map",
    "Tuple",
    "autobox",
    "after",
    "cond",
    "subject_of",
    "collection",
    "id",
    "scalar_for_hint",
    "while_loop",
    "for_each",
    "form_of",
    "Collection",
]
