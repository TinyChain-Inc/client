from __future__ import annotations

from typing import TYPE_CHECKING

from ...uri import URI
from ..base import State

if TYPE_CHECKING:
    from ..scalar import Bool, Number


class Collection(State):
    """A native TinyChain collection literal, reference, or lazy view."""

    def __init__(self, form: object = None):
        if isinstance(form, Collection) and URI(type(form)) == URI(type(self)):
            form = form._form
        if isinstance(form, tuple) and len(form) == 2 and isinstance(form[1], list):
            schema, rows = form
            form = (schema, tuple(rows))
        super().__init__(form)

    def _select(self, key, *, rtype=None):
        result = self._get(key=key, rtype=rtype)
        result._selection = (self, key)
        return result

    def _with_form(self, form: object):
        # A lexical binding denotes the same selection. Further operations
        # construct fresh results and cannot forward a write to its parent.
        value = super()._with_form(form)
        if hasattr(self, "_selection"):
            value._selection = self._selection
        return value

    def _direct_subject(self):
        # Only the declared member routes directly to its Chain. Binding its
        # GET result in a Context produces a read-only view without this origin.
        if hasattr(self, "_member_subject"):
            return self._member_subject
        return super()._direct_subject()

    def _lower(self, scope):
        if isinstance(self._form, tuple):
            schema, rows = self._form
            return scope.rows(str(URI(type(self))), schema, rows)
        return self._form

    @property
    def schema(self):
        """Return the logical schema of a declared or resolved collection."""
        if isinstance(self._form, tuple):
            return _schema_value(self._form[0])
        return self._form.schema

    def _declaration(self):
        from ..scalar.refs import GetOpRef

        form = self._form
        if not isinstance(form, tuple):
            raise TypeError("a persistent collection declaration requires a native schema")
        schema, rows = form
        if rows:
            raise ValueError("a persistent collection declaration must have no initial rows")
        return GetOpRef(str(URI(type(self))), schema)


class _RowCollection(Collection):
    def __eq__(self, other: object):
        raise TypeError("row collections do not support equality")

    def _rows(self):
        if isinstance(self._form, tuple):
            return iter(self._form[1])
        rows = getattr(self._form, "rows", None)
        if rows is None:
            raise TypeError("resolve the collection before iterating")
        return rows()

    def count(self, key: object = None) -> Number:
        from ..scalar import Number

        return self._get("count", key, rtype=Number)

    def is_empty(self, key: object = None) -> Bool:
        from ..scalar import Bool

        return self._get("is_empty", key, rtype=Bool)


def _schema_value(value):
    if isinstance(value, URI):
        return str(value)
    if isinstance(value, (list, tuple)):
        return [_schema_value(item) for item in value]
    return value
