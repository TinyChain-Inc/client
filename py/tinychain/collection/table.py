from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence

from ..state.collection.base import Collection, _RowCollection
from ..state.scalar import Bool, Scalar, Tuple, _scalar_form, autobox
from ..state.scalar.refs import TCRef
from ..state.value import Value
from ..uri import URI
from .schema import Column


class Schema:
    """The primary key, value columns, and auxiliary indices of a Table."""

    def __init__(
        self,
        key: Iterable[Column],
        values: Iterable[Column] = (),
        indices: Iterable[tuple[str, Iterable[str]]] = (),
    ):
        self.key = _columns(key, "key")
        if not self.key:
            raise ValueError("Table schema requires at least one key column")

        self.values = _columns(values, "value")
        self.indices: list[tuple[str, list[str]]] = []
        for name, columns in indices:
            self.create_index(name, columns)

    def columns(self) -> list[Column]:
        return [*self.key, *self.values]

    def create_index(self, name: str, columns: Iterable[str]) -> "Schema":
        if not isinstance(name, str) or not name:
            raise TypeError("Table index name must be a non-empty string")
        column_names = list(columns)
        if not column_names or not all(isinstance(column, str) for column in column_names):
            raise TypeError("Table index columns must be a non-empty sequence of names")
        self.indices.append((name, column_names))
        return self

    def _form(self) -> list[object]:
        columns = [
            [column._form() for column in self.key],
            [column._form() for column in self.values],
        ]
        indices = [[name, list(index)] for name, index in self.indices]
        return [columns, indices]


class Table(_RowCollection):
    """A native TinyChain Table literal, reference, or lazy view."""

    __uri__: URI = URI(Collection, "collection", "table")
    _iteration_type = Tuple

    def __init__(self, form: object = None, rows: object = None):
        if isinstance(form, Schema):
            schema = form._form()
            normalized_rows = _rows([] if rows is None else rows)
            super().__init__((schema, normalized_rows))
            return

        if rows is not None:
            raise TypeError("Table rows require a Table Schema")
        super().__init__(form)

    @classmethod
    def copy_from(cls, schema: Schema, source: Collection) -> "Table":
        """Copy native collection rows into a fresh Table with this schema."""
        return cls._post_ref(str(URI(cls)), {"schema": schema._form(), "source": source})

    def __getitem__(self, key: object) -> Tuple:
        return self._get(key=_key(key), rtype=Tuple)

    def __iter__(self):
        return self.keys()

    def keys(self):
        """Stream primary-key tuples in the table's scan order."""
        return (key for key, _ in self.items())

    def items(self):
        """Stream each primary key with its full row."""
        rows = self._rows()
        if isinstance(self._form, tuple):
            (key, _), _ = self._form[0]
            width = len(key)
        else:
            width = rows.key_width()

        def item(row):
            if len(row) < width:
                raise ValueError("Table row is shorter than its primary key")
            return tuple(row[:width]), row

        return (item(row) for row in rows)

    def values(self):
        """Stream full rows in the table's scan order."""
        return self._rows()

    def contains(self, key: object = None) -> Bool:
        return self._get("contains", key, rtype=Bool)

    def columns(self) -> Tuple:
        return self._get("columns", rtype=Tuple)

    def key_columns(self) -> Tuple:
        return self._get("key_columns", rtype=Tuple)

    def key_names(self) -> Tuple:
        return self._get("key_names", rtype=Tuple)

    def limit(self, limit: object) -> "Table":
        return self._get("limit", limit)

    def order_by(self, columns: object, reverse: object = False) -> "Table":
        return self._get("order", (columns, reverse))

    def select(self, columns: object) -> "Table":
        return self._get("select", columns)

    def where(self, **bounds: object) -> "Table":
        """Select rows; update/truncate address this Table with these bounds.

        The returned native view is read-only. Further selections, ordering,
        and projection do not compose another writable selector.
        """
        selector = {name: _bound(bound) for name, bound in bounds.items()}
        return self._select(autobox(selector or None))

    def insert(self, key: object, values: object = ()) -> Scalar:
        return self._put((_key(key), values), rtype=Scalar)

    def upsert(self, key: object, values: object) -> Scalar:
        return self._put(values, key=_key(key), rtype=Scalar)

    def update(self, **values: object) -> Scalar:
        table, key = getattr(self, "_selection", (self, None))
        return table._put(values, key=key, rtype=Scalar)

    def delete(self, key: object) -> Scalar:
        """Delete one row by its primary key. Use truncate() for the whole table."""
        return self._delete(key=_key(key), rtype=Scalar)

    def truncate(self) -> Scalar:
        table, key = getattr(self, "_selection", (self, None))
        return table._delete(key=key, rtype=Scalar)


def _key(key: object) -> Scalar:
    key = autobox(key)
    form = _scalar_form(key)
    if isinstance(form, TCRef):
        # A resolved null or map would otherwise select a whole table or a range.
        return Tuple._get_ref(str(URI(Tuple[Value])), key)
    if not isinstance(form, (list, tuple)) or not form:
        raise ValueError("expected a nonempty Table primary key tuple")
    return key


def _columns(columns: Iterable[Column], label: str) -> list[Column]:
    result = list(columns)
    if not all(isinstance(column, Column) for column in result):
        raise TypeError(f"Table {label} columns must be Column instances")
    return result


def _rows(rows: object) -> tuple[list[object], ...]:
    if not isinstance(rows, Sequence) or isinstance(rows, (str, bytes, bytearray)):
        raise TypeError("Table rows must be a sequence")
    result: list[list[object]] = []
    for row in rows:
        if not isinstance(row, Sequence) or isinstance(row, (str, bytes, bytearray)):
            raise TypeError("each Table row must be a sequence")
        result.append(list(row))
    return tuple(result)


def _bound(bound: object) -> object:
    if not isinstance(bound, slice):
        value = autobox(bound)
        form = _scalar_form(value)
        if isinstance(form, Mapping):
            raise TypeError("Table equality requires a Value")
        if isinstance(form, TCRef):
            return {"eq": value}
        return value

    if bound.step not in (None, 1):
        raise ValueError("collection slice bounds require a unit step")

    start = None if bound.start is None else ("in", bound.start)
    stop = None if bound.stop is None else ("ex", bound.stop)
    return {"start": start, "end": stop}
