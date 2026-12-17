from __future__ import annotations

import pathlib

import pytest

import tinychain as tc

from .support import install_token, require_tinychain_local


class Indexes(tc.Service):
    publisher = "example-devco"
    resource_name = "indexes"
    version = "1.0.0"
    tree = tc.chain.Sync(tc.collection.BTree([["id", tc.URI(tc.I64)]]))
    names = tc.chain.Sync(tc.BTree([("name", tc.String)]))
    table = tc.chain.Sync(tc.collection.Table(tc.collection.table.Schema(
        [tc.collection.table.Column("id", tc.I64)],
        [tc.collection.table.Column("name", tc.String)],
    ).create_index("by_name", ["name"])))
    total = tc.chain.Sync(tc.Tensor.dense("i64", [1]))

    @tc.post
    def visit(self, radix: tc.I64):
        for digit in self.tree:
            previous = self.total[0]
            updated = digit + previous * radix
            wrote = self.total[0].write(updated)
        return self.total[0]

    @tc.post
    def visit_names(self, reverse: tc.Bool):
        names = self.names.slice(reverse=True) if reverse else self.names
        for name in names:
            rendered = name.render()
            digit = 1 if rendered == "alpha" else 2
            wrote = self.total[0].write(digit)
        return self.total[0]

    @tc.post
    def visit_table(self, radix: tc.I64):
        for key in self.table.order_by(["name"], reverse=True).limit(2):
            index = self.table[key][0]
            subtotal = self.total[0]
            updated = subtotal * radix + index
            appended = self.total[0].write(updated)
        return self.total[0]

    @tc.post
    def conflict(self, replacement: tc.I64):
        for item in self.tree.slice(reverse=True):
            wrote = self.total[0].write(replacement)
            removed = self.tree.delete(item)

    @tc.post
    def write_alias(self, digit: tc.I64):
        view = self.tree
        return view.delete(digit)

    @tc.post
    def visit_pairs(self, pairs: tc.BTree):
        for pair in pairs:
            wrote = self.total[0].write(pair[0] + pair[1])
        return self.total[0]


def test_for_each_visits_chain_views_and_rejects_source_writes(tmp_path):
    require_tinychain_local()
    service = Indexes()
    token = install_token(Indexes.class_id().path)
    with tc.kernel.with_library(service, data_dir=tmp_path, token=token) as kernel:
        with tc.backend(kernel=kernel, token=token):
            assert service.visit(radix=10) == 0
            for digit, name in [(3, "three"), (1, "one"), (2, "two")]:
                tc.execute(service.tree.insert(digit))
                tc.execute(service.table.insert([digit], [name]))

            for key in ({"strat": 1}, {"reverse": 2}, {"end": "oops"}):
                with pytest.raises(RuntimeError) as error:
                    tc.execute(service.tree._get(key=key))
                assert error.value.code == "bad_request"

            for selection in (
                service.table.where(name=slice(1, "z")),
                service.table.where(id="oops"),
                service.table.where(id=(None, None)),
                service.table._get(key={"id": {"stop": None}}),
                service.table.order_by(["id"], reverse=2),
            ):
                with pytest.raises(RuntimeError) as error:
                    tc.execute(selection)
                assert error.value.code == "bad_request"

            with pytest.raises(RuntimeError) as error:
                tc.execute(service.table.update())
            assert error.value.code == "bad_request"

            assert service.visit(radix=10) == 123
            assert service.visit_table(radix=10) == 12323
            with pytest.raises(RuntimeError) as error:
                service.conflict(replacement=7)
            assert error.value.code == "conflict"
            with pytest.raises(RuntimeError) as error:
                service.write_alias(digit=3)
            assert error.value.code == "bad_request"
            assert tc.execute(service.total[0]) == 12323
            assert tc.execute(service.tree.contains(3))
            tc.execute(service.tree.delete(3))
            pairs = tc.BTree([("left", tc.I64), ("right", tc.I64)], [[4, 5]])
            assert service.visit_pairs(pairs=pairs) == 9

            tc.execute(service.names.insert("alpha"))
            tc.execute(service.names.insert("omega"))
            assert service.visit_names(reverse=False) == 2
            assert service.visit_names(reverse=True) == 1


class TableRouteHarness(tc.Library):
    publisher = "example-devco"
    resource_name = "table_route_harness"
    version = "0.1.0"

    @tc.post
    def echo(self, table: tc.collection.Table) -> tc.collection.Table:
        return table

    @tc.post
    def copy_from_btree(self, cxt, tree: tc.collection.BTree) -> tc.collection.Table:
        schema = tc.collection.table.Schema(
            [tc.collection.table.Column("id", tc.U64)],
            [tc.collection.table.Column("name", tc.String)],
        )
        reversed_tree = cxt.bind("reversed_tree", tree.slice(reverse=True))
        return tc.collection.Table.copy_from(schema, reversed_tree)

    @tc.post
    def copy_to_btree(self, cxt, table: tc.collection.Table) -> tc.collection.BTree:
        oldest = cxt.bind("oldest", table.limit(2))
        schema = [["key", tc.URI(tc.U64)], ["value", tc.URI(tc.String)]]
        return tc.collection.BTree.copy_from(schema, oldest)

    @tc.post
    def row(self, table: tc.collection.Table) -> tc.state.scalar.Tuple:
        return table[[1]]

    @tc.post
    def range(self, table: tc.collection.Table) -> tc.collection.Table:
        return table.where(id=slice(1, 3))

    @tc.post
    def select(self, table: tc.collection.Table) -> tc.collection.Table:
        return table.select(["id", "name"])

    @tc.post
    def order(self, table: tc.collection.Table) -> tc.collection.Table:
        return table.order_by(["name"], reverse=True)

    @tc.post
    def limit(self, table: tc.collection.Table) -> tc.collection.Table:
        return table.limit(1)

    @tc.post
    def insert_then_contains(self, table: tc.collection.Table) -> tc.Bool:
        return tc.after(table.insert([4], ["four"]), table.contains([4]))

    @tc.post
    def upsert_then_read(self, table: tc.collection.Table) -> tc.state.scalar.Tuple:
        return tc.after(table.upsert([1], ["updated"]), table[[1]])

    @tc.post
    def update_then_read(self, table: tc.collection.Table) -> tc.state.scalar.Tuple:
        return tc.after(table.update(name="updated"), table[[2]])

    @tc.post
    def update_range_then_read(self, table: tc.collection.Table) -> tc.state.scalar.Tuple:
        selected = table.where(id=slice(1, 2))
        return tc.after(selected.update(name="selected"), table[[1]])

    @tc.post
    def truncate_range_then_contains(self, table: tc.collection.Table) -> tc.Bool:
        return tc.after(table.where(id=slice(1, 2)).truncate(), table.contains([1]))

    @tc.post
    def truncate_matching(self, table: tc.collection.Table, key: tc.state.scalar.Scalar) -> tc.Number:
        return tc.after(table.where(id=key).truncate(), table.count())

    @tc.post
    def update_repeated_selection(self, table: tc.collection.Table) -> tc.state.scalar.Scalar:
        return table.where(id=slice(1, 3)).where(id=1).update(name="invalid")

    @tc.post
    def update_ordered_selection(self, table: tc.collection.Table) -> tc.state.scalar.Scalar:
        return table.where(id=slice(1, 3)).order_by(["id"]).update(name="invalid")

    @tc.post
    def truncate_projection(self, table: tc.collection.Table) -> tc.state.scalar.Scalar:
        return table.select(["id", "name"]).truncate()

    @tc.post
    def delete_then_contains(self, table: tc.collection.Table) -> tc.Bool:
        return tc.after(table.delete([1]), table.contains([1]))

    @tc.post
    def truncate_then_empty(self, table: tc.collection.Table) -> tc.Bool:
        return tc.after(table.truncate(), table.is_empty())


def sample_table() -> tc.collection.Table:
    schema = tc.collection.table.Schema(
        [tc.collection.table.Column("id", tc.U64)],
        [tc.collection.table.Column("name", tc.String)],
    ).create_index("by_name", ["name"])
    return tc.collection.Table(schema, [[1, "one"], [2, "two"], [3, "three"]])


def test_table_routes_compile_in_deferred_mode():
    library = TableRouteHarness()
    with tc.backend(mode="deferred"):
        table = tc.collection.Table(tc.state.IdRef("table"))
        result = library.update_range_then_read(table=table)
        assert isinstance(result, tc.state.scalar.Tuple)
        op = tc.state.form_of(result)
        assert op.path == "/lib/example-devco/table_route_harness/0.1.0/update_range_then_read"
        assert tc.state.form_of(op.body["table"]) == tc.state.IdRef("table")


def test_table_routes_execute_natively(tmp_path: pathlib.Path):
    require_tinychain_local()

    library = TableRouteHarness()
    token = install_token(TableRouteHarness.class_id().path)
    kernel = tc.kernel.with_library(
        library,
        data_dir=tmp_path,
        workspace=tmp_path / "workspace",
        token=token,
    )
    try:
        assert tc.install(TableRouteHarness, kernel=kernel, data_dir=tmp_path, token=token) is None

        with tc.backend(kernel):
            table = sample_table()
            echoed = library.echo(table=table)
            assert echoed.schema == table.schema
            assert echoed.schema[0][0] == [["id", str(tc.URI(tc.U64))]]
            for dtype, invalid in ((tc.U64, -1), (tc.Bool, 42)):
                schema = tc.collection.table.Schema([tc.collection.table.Column("id", dtype)])
                with pytest.raises(RuntimeError) as error:
                    library.echo(table=tc.Table(schema, [[invalid]]))
                assert error.value.code == "bad_request"
            assert list(echoed.values()) == list(table.values())
            assert list(echoed) == [(1,), (2,), (3,)]
            tree = library.copy_to_btree(table=table)
            assert list(tree) == [[1, "one"], [2, "two"]]

            schema = [["key", tc.URI(tc.U64)], ["value", tc.URI(tc.String)]]
            source = tc.collection.BTree(schema, [[2, "two"], [1, "one"]])
            copied = library.copy_from_btree(tree=source)
            assert list(copied.values()) == [[1, "one"], [2, "two"]]

            duplicate = tc.collection.BTree(schema, [[1, "one"], [1, "another"]])
            with pytest.raises(RuntimeError, match="multiple source rows map to one destination key"):
                library.copy_from_btree(tree=duplicate)

            assert library.row(table=sample_table()) == [1, "one"]
            assert library.insert_then_contains(table=sample_table()) is True
            assert library.upsert_then_read(table=sample_table()) == [1, "updated"]
            assert library.update_then_read(table=sample_table()) == [2, "updated"]
            assert library.update_range_then_read(table=sample_table()) == [1, "selected"]
            assert library.truncate_range_then_contains(table=sample_table()) is False
            with pytest.raises(RuntimeError) as error:
                library.truncate_matching(table=sample_table(), key={"start": None})
            assert error.value.code == "bad_request"
            tuple_table = tc.collection.Table(
                tc.collection.table.Schema([tc.collection.table.Column("id", tc.Tuple[tc.Value])]),
                [[[None, None]], [[1, 2]]],
            )
            assert library.truncate_matching(table=tuple_table, key=[None, None]) == 1
            for operation in (
                library.update_repeated_selection,
                library.update_ordered_selection,
                library.truncate_projection,
            ):
                with pytest.raises(RuntimeError, match="read-only"):
                    operation(table=sample_table())
            assert library.delete_then_contains(table=sample_table()) is False
            assert library.truncate_then_empty(table=sample_table()) is True

            ranged = library.range(table=sample_table())
            assert isinstance(ranged, tc.collection.Table)
            assert list(ranged.values()) == [[1, "one"], [2, "two"]]

            ordered = library.order(table=sample_table())
            assert list(ordered.values()) == [
                [2, "two"],
                [3, "three"],
                [1, "one"],
            ]

            limited = library.limit(table=sample_table())
            assert list(limited.values()) == [[1, "one"]]

            selected = library.select(table=sample_table())
            assert list(selected.values()) == [
                [1, "one"],
                [2, "two"],
                [3, "three"],
            ]
    finally:
        kernel.shutdown()
