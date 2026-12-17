"""Declarations of Chain-owned persistent collection members."""

from .collection.btree import BTree
from .collection.table import Table
from .collection.tensor import Tensor
from .state import GetOpRef
from .state.base import State
from .state.value import Link
from .uri import URI


class Sync:
    """Declare a SyncChain over a native collection schema."""

    __uri__ = URI(State, "chain", "sync")

    def __init__(self, collection):
        if not any(
            isinstance(collection, native) and type(collection).__uri__ == native.__uri__
            for native in (BTree, Table, Tensor)
        ):
            raise TypeError("Sync requires a native collection declaration")
        self.collection = collection
        collection._declaration()

    def declaration(self):
        return GetOpRef(str(self.__uri__), self.collection._declaration())

    def _bind(self, path):
        if not path.startswith("$"):
            return self.collection._with_form(Link(path))

        member = self.collection._with_form(GetOpRef(path))
        member._member_subject = path
        return member
