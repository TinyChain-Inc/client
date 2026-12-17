import inspect
from itertools import repeat

import pytest

import tinychain as tc

from .support import inspect_ir


def test_tensor_reflection_preserves_tensor_hint():
    class Math(tc.Library):
        publisher = "example-devco"
        resource_name = "math"
        version = "0.1.0"

        @tc.post
        def mm(self, left: tc.Tensor, right: tc.Tensor) -> tc.Tensor:
            return left @ right

    sig = inspect.signature(Math().mm)
    assert sig.parameters["left"].annotation is tc.Tensor
    assert sig.parameters["right"].annotation is tc.Tensor
    assert sig.return_annotation is tc.Tensor


def test_tensor_basic_method_shapes_are_canonical_refs():
    x = tc.Tensor(tc.state.TCRef(tc.state.IdRef("x")))
    y = tc.Tensor(tc.state.TCRef(tc.state.IdRef("y")))

    assert inspect_ir(x @ y) == ('POST', '$x/matmul', {'r': ('ID', 'y')})
    assert inspect_ir(x.as_dense()) == ('GET', '$x/as_dense', None)
    assert inspect_ir(x.exp()) == ('POST', '$x/exp', {})
    assert inspect_ir(x.reshape([2, 3])) == ('GET', '$x/reshape', [2, 3])
    assert inspect_ir(x.broadcast([4, 2, 3])) == ('GET', '$x/broadcast', [4, 2, 3])
    assert inspect_ir(x.transpose([1, 0])) == ('GET', '$x/transpose', [1, 0])
    assert isinstance(x.mean(), tc.Number)
    assert inspect_ir(x.sum(axes=1, keepdims=True)) == ('POST', '$x/sum', {'axes': [1], 'keepdims': True})


@pytest.mark.parametrize(("target", "expected"), [
    ([2, tc.state.IdRef("columns")], (2, None)),
    ([tc.state.IdRef("rows"), tc.state.IdRef("columns")], (None, None)),
    (tc.state.IdRef("shape"), None),
    ([], ()),
    ([2, 3], (2, 3)),
    ([0, tc.state.IdRef("columns")], None),
    ([True, tc.state.IdRef("columns")], None),
    ([1 << 63, tc.state.IdRef("columns"), 2], None),
])
def test_reshape_reflects_known_dimensions(target, expected):
    x = tc.Tensor(tc.state.IdRef("x"))
    metadata = x.reshape(target).type_spec.params
    if expected is None:
        assert "shape" not in metadata
    else:
        assert metadata["shape"] == expected


def test_tensor_selected_writes_address_the_original_owner():
    tensor = tc.Tensor(tc.state.IdRef("tensor"))
    selected = tensor.slice([1, (1, 3)])
    assert inspect_ir(selected) == ('GET', '$tensor', [1, [1, 3]])
    assert inspect_ir(selected.write(9)) == ('PUT', '$tensor', [[1, [1, 3]], 9])
    assert inspect_ir(tensor.slice(None).write(9)) == ('PUT', '$tensor', [None, 9])

    with tc.scoped_context() as context:
        bound = context.bind("selected", selected)
        assert inspect_ir(bound.write(9)) == ('PUT', '$tensor', [[1, [1, 3]], 9])

    for transform, target, key in (
        (lambda view: view.slice([(0, 1)]), "$_tmp0", [[0, 1]]),
        (lambda view: view.transpose([0]), "$_tmp1", None),
        (lambda view: view.reshape([2]), "$_tmp1", None),
        (lambda view: view.broadcast([2]), "$_tmp1", None),
        (lambda view: view.as_dense(), "$_tmp1", None),
        (lambda view: view + 0, "$_tmp1", None),
        (lambda view: tc.after(tc.state.id("ready"), view), "$_tmp0", None),
        (lambda view: tc.cond(tc.state.id("ready"), view, tensor), "$_tmp0", None),
        (lambda view: tc.state.while_loop(tc.state.id("more"), tc.state.id("step"), view), "$_tmp0", None),
    ):
        with tc.scoped_context():
            result = transform(selected).write(9)
        assert inspect_ir(result) == ('PUT', target, [key, 9])


def test_tensor_point_selection_uses_number_api_when_rank_is_known():
    with tc.scoped_context() as context:
        tensor = context.bind("tensor", tc.Tensor.dense("u64", [2, 3], range(6)))
        column = tc.state.scalar.Number(tc.state.IdRef("column"))
        point = tensor[-1, column]
        assert isinstance(point, tc.state.scalar.Number)
        assert inspect_ir(point) == ("GET", "$tensor", [-1, ("ID", "column")])

        bound = context.bind("point", point)
        assert inspect_ir(bound.write(9)) == ("PUT", "$tensor", [[-1, ("ID", "column")], 9])
        result = tc.cond(tc.state.id("ready"), point, bound)
        assert isinstance(result, tc.state.scalar.Number)
        assert not hasattr(result, "write")
        assert isinstance(10 - bound, tc.state.scalar.Number)
        assert isinstance(tensor[-1], tc.Tensor)
        assert isinstance(tensor[-1, :1], tc.Tensor)

        vector = tensor.reshape([6])
        assert isinstance(vector[0], tc.state.scalar.Number)

        scalar = context.bind("scalar", tc.Tensor.dense("u64", [], [7]))
        assert isinstance(scalar[()], tc.state.scalar.Number)
        assert isinstance(scalar.slice(None), tc.Tensor)


def test_tensor_geometry_retains_authoring_facts_across_bindings():
    with tc.scoped_context() as context:
        sparse = context.bind("x", tc.Tensor.sparse("u64", [2, 3], sparse_axis=0))
        copied = context.bind("copied", sparse.copy())
        assert copied.type_spec == sparse.type_spec

        dense = context.bind("dense", copied.as_dense())
        assert dense.type_spec.params == {**copied.type_spec.params, "sparse_axis": None}

        mask = tc.I64(1) < dense
        assert mask.type_spec.params == {"shape": (2, 3), "dtype": str(tc.URI(tc.Number, "uint", "8"))}
        assert (dense == dense.reshape([1, 2, 3])).type_spec.params["shape"] == (1, 2, 3)
        assert isinstance(mask.sum(axes=[0, -1]), tc.Number)
        with pytest.raises(ValueError):
            dense.sum(axes=[1, -1])
        assert dense.sum(axes=[]).type_spec.params["shape"] == (2, 3)
        assert dense.sum(axes=iter([0])).type_spec.params["shape"] == (3,)
        assert dense.mean(keepdims=True).type_spec.params["shape"] == (1, 1)

        view = dense.broadcast([4, 2, 3]).transpose([2, 0, 1])[:, 1, :1]
        assert view.type_spec.params == {"shape": (3, None), "dtype": sparse.type_spec.params["dtype"]}
        assert isinstance(view[1, 0], tc.state.scalar.Number)


def test_tensor_operators_respect_subclass_overrides():
    class Custom(tc.Tensor):
        def gt(self, other):
            return self

        def eq(self, other):
            return self

        def add(self, other):
            return self

    x = Custom(tc.state.IdRef("x"))
    assert (x > 1) is x
    assert (tc.I64(1) < x) is x
    assert (x == 1) is x
    assert (1 + x) is x


@pytest.mark.parametrize("n", [1, tc.I64(1)])
def test_tensor_scalar_arithmetic_uses_tensor_subject(n):
    x = tc.Tensor(tc.state.TCRef(tc.state.IdRef("x")))

    assert inspect_ir(n + x) == inspect_ir(x + n)
    assert inspect_ir(n * x) == inspect_ir(x * n)
    with pytest.raises(TypeError):
        _ = n - x

    with pytest.raises(TypeError):
        _ = n / x


def test_tensor_binary_ops_emit_minimal_payload_when_known():
    x = tc.Tensor(tc.state.TCRef(tc.state.IdRef("x")))
    y = tc.Tensor(tc.state.TCRef(tc.state.IdRef("y")))

    assert inspect_ir(x + y) == ('POST', '$x/add', {'r': ('ID', 'y')})


def test_tensor_matmul_emits_minimal_payload_when_known():
    lhs = tc.Tensor(tc.state.TCRef(tc.state.IdRef("lhs")))
    rhs = tc.Tensor(tc.state.TCRef(tc.state.IdRef("rhs")))

    assert inspect_ir(lhs @ rhs) == ('POST', '$lhs/matmul', {'r': ('ID', 'rhs')})


def test_tensor_logical_not_emits_minimal_payload_when_known():
    tensor = tc.Tensor(tc.state.TCRef(tc.state.IdRef("tensor")))

    assert inspect_ir(tensor.logical_not()) == ('POST', '$tensor/not', {})


def test_tensor_chained_operations_retain_each_operand():
    x = tc.Tensor(tc.state.IdRef("x"))
    with tc.scoped_context() as context:
        result = x.transpose([1, 0]).reshape([6]).broadcast([2, 6]).slice([1, (0, 6, 2)])
        bound = context.bind("result", result)
    assert inspect_ir(bound) == ('ID', 'result')
    operations = [inspect_ir(value) for _, value in context.form()]
    assert operations == [
        ("GET", "$x/transpose", [1, 0]),
        ("GET", "$_tmp0/reshape", [6]),
        ("GET", "$_tmp1/broadcast", [2, 6]),
        ("GET", "$_tmp2", [1, [0, 6, 2]]),
    ]


def test_tensor_unbound_intermediate_reports_authoring_error():
    x = tc.Tensor(tc.state.IdRef("x"))
    with pytest.raises(AttributeError):
        _ = x.schema

    with pytest.raises(TypeError, match="lexical Context"):
        x.transpose([1, 0]).slice([0, (0, 2)])


@pytest.mark.parametrize("dtype", ["i8", "i16", "i32", "i64", "u8", "u16", "u32", "u64", "f32", "f64", "c32", "c64"])
@pytest.mark.parametrize("sparse", [False, True])
def test_authored_tensor_exposes_metadata_before_execution(dtype, sparse):
    value = 2 + 3j if dtype.startswith("c") else 7
    tensor = tc.Tensor.sparse(dtype, [2, 3], [([1, 2], value)]) if sparse else tc.Tensor.dense(dtype, [2], [0, value])
    family = {"i": "int", "u": "uint", "f": "float", "c": "complex"}[dtype[0]]
    assert tensor.dtype == str(tc.URI(tc.Number, family, dtype[1:]))
    assert tensor.shape == ([2, 3] if sparse else [2])
    assert tensor.layout == ("sparse" if sparse else "dense")
    assert tensor.ndim == (2 if sparse else 1)
    assert tensor.size == (6 if sparse else 2)
    with pytest.raises(TypeError, match="resolve the Tensor"):
        tensor.iter_elements()


def test_large_sparse_tensor_boundary_retains_only_occupied_values():
    tensor = tc.Tensor.sparse("f64", [10**6, 10**6], [([999999, 1], 2.5)])
    assert tensor.shape == [10**6, 10**6]
    assert tensor.size == 10**12


@pytest.mark.parametrize("dtype", ["float64", "/state/scalar/value/number/float/64"])
def test_tensor_dtype_aliases_report_the_class_path(dtype):
    assert tc.Tensor.dense(dtype, [1], [1]).dtype == str(tc.URI(tc.state.F64))


def test_authored_tensor_binds_as_an_operation_subject():
    tensor = tc.Tensor.dense("f64", [2, 3], list(range(6)))
    with tc.scoped_context() as context:
        result = tensor.transpose([1, 0]).slice([1, (0, 2)])
    assert context.value("_tmp0") is tensor
    assert inspect_ir(context.value("_tmp1")) == ('GET', '$_tmp0/transpose', [1, 0])
    assert inspect_ir(result) == ('GET', '$_tmp1', [1, [0, 2]])


def test_authored_tensor_snapshots_one_shot_inputs():
    entries = [([0, 1], 8), ([0, 2], 7), ([2, 0], 9)]
    tensor = tc.Tensor.sparse("i64", [3, 3], iter(entries))
    original = tc.Tensor.sparse("i64", [3, 3], [([0, 1], 8), ([0, 2], 7), ([2, 0], 9)], sparse_axis=1)
    entries[0][0][0] = 1
    assert tc.state.form_of(tensor) == tc.state.form_of(original)

    with pytest.raises(ValueError, match="too many dense Tensor values"):
        tc.Tensor.dense("i64", [2], repeat(1))
