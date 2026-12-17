from __future__ import annotations

from types import GenericAlias

from ..state.collection.base import Collection, _RowCollection
from ..state.scalar import Bool, Scalar, Tuple, _element_type
from ..state.value import _value_type
from ..uri import URI
from .schema import Column


def _normalize_schema(schema: object) -> tuple[list[list[object]], object]:
    if not isinstance(schema, list) or not schema:
        raise TypeError("BTree schema must be a nonempty list of column definitions")

    normalized: list[list[object]] = []
    for column in schema:
        if not isinstance(column, (list, tuple)):
            raise TypeError("BTree schema columns must be tuple/list entries")
        if len(column) != 2:
            raise TypeError("BTree schema column entries must have 2 elements")

        normalized.append(Column(*column)._form())

    # The host unwraps unary keys and yields composite keys as tuples.
    item_type = _value_type(normalized[0][1]) if len(normalized) == 1 else Tuple
    return normalized, item_type


class BTree(_RowCollection):
    """TinyChain BTree native type wrapper."""

    __uri__: URI = URI(Collection, "collection", "btree")
    _iteration_type = property(_element_type)

    def __init__(
        self,
        form: object = None,
        rows: object = None,
    ):
        if isinstance(form, list) or rows is not None:
            schema, item_type = _normalize_schema(form)
            self.__orig_class__ = GenericAlias(type(self), item_type)
            if rows is not None and not isinstance(rows, list):
                raise TypeError("BTree rows payload must be a list")
            super().__init__((schema, [] if rows is None else rows))
            return

        super().__init__(form)

    @classmethod
    def copy_from(cls, schema: list, source: Collection) -> "BTree":
        """Copy native collection rows into a fresh BTree with this schema."""
        columns, item_type = _normalize_schema(schema)
        return cls._post_ref(
            str(URI(cls)), {"schema": columns, "source": source}, rtype=GenericAlias(cls, item_type)
        )

    def __iter__(self):
        """Stream elements. Indexed results use collation order."""
        return self._rows()

    def contains(self, row: object) -> Bool:
        return self._get("contains", row, rtype=Bool)

    def insert(self, row: object) -> Scalar:
        return self._put(row, rtype=Scalar)

    def delete(self, row: object) -> Scalar:
        return self._delete(key=row, rtype=Scalar)

    def slice(
        self,
        start: object = None,
        end: object = None,
        *,
        reverse: bool | Bool = False,
    ) -> "BTree":
        return self._get(key={"start": start, "end": end, "reverse": reverse})
