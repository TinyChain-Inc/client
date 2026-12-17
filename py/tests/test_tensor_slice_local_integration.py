from __future__ import annotations

import pathlib

import pytest

import tinychain as tc
import tinychain.testing as tc_testing

from .support import inspect_ir, install_token, require_local_tensor_backend


TIMEOUT_SECONDS = 5


class Image(tc.Tensor):
    def __init__(self, pixels, *, width):
        super().__init__(tc.Tensor.dense("u64", [width], pixels))

    def column(self):
        return self.reshape([2, 1])


class Weights(tc.Service):
    publisher = "example-devco"
    resource_name = "weights"
    version = "1.0.0"
    dense = tc.chain.Sync(Image.dense("u64", [3, 3]))
    sparse = tc.chain.Sync(tc.Tensor.sparse("u64", [3, 3], sparse_axis=0))

    @tc.post
    def update(self, row: tc.Tensor):
        before = self.dense[-1, -1]
        self.dense[-2:, :] = row
        between = self.dense[-1, -1]
        self.dense[-1, -1] = 7
        return before, between, self.dense[-1, -1].eq(7)

    @tc.post
    def update_sparse(self, row: tc.Tensor):
        self.sparse[-2:] = row

    @tc.post
    def replace_point(self, column: tc.Number):
        point = self.dense[-1, column]
        difference = 10 - point
        wrote = point.write(9)
        return difference, self.dense[-1, column]

    @tc.post
    def append_digits(self, digits: tc.Tuple):
        for digit in digits:
            previous = self.dense[0, 0]
            wrote = self.dense[0, 0].write(previous * 10 + digit)

    @tc.post
    def checked_write(self, index: tc.Number, enabled: tc.Bool):
        checked = self.dense[index, 0]
        if enabled:
            wrote = self.dense[0, 0].write(5)
        else:
            wrote = None
        return index

    @tc.post
    def append_twice_used(self, digit: tc.Number):
        applied = self.append_digits(digits=[digit])
        return applied, applied

    @tc.post
    def append_explicit(self, cxt, digit: tc.Number):
        applied = cxt.bind("applied", self.append_digits(digits=[digit]))
        return applied, applied

    @tc.post
    def count_to(self, limit: tc.Number):
        n = 0
        while n < limit:
            wrote = self.dense[0, 0].write(n)
            n = n + 1
        return n


def test_tensor_service_assignment_is_ordered_and_broadcasts(tmp_path):
    service = Weights()
    assert type(service.dense) is Image
    loop = next(
        rule for _, rule in inspect_ir(Weights.append_digits.opdef(service))[2]
        if isinstance(rule, tuple) and rule[0] == "ForEach"
    )
    assert loop[1] == ("ID", "digits")
    assert loop[3] == "digit"

    token = install_token(Weights.class_id().path)
    with tc.kernel.with_library(service, data_dir=tmp_path, token=token) as kernel:
        with tc.backend(kernel=kernel, token=token):
            row = tc.Tensor.dense("u64", [3], [2, 4, 6])
            assert service.update(row=row) == [0, 6, True]
            assert service.update_sparse(row=row) is None
            assert tc.execute(service.dense[-2, 1]) == 4
            assert tc.execute(service.sparse[-2, 1]) == 4
            assert tc.execute(service.sparse[-1, 2]) == 6
            assert tc.execute(service.sparse[0, 1]) == 0

            tc.execute(service.dense[:-2, 1:].write(5))
            assert tc.execute(service.dense[0, 0]) == 0
            assert tc.execute(service.dense[0, 1]) == 5
            for bounds, value in (
                ((-4, 0), 1),
                ((slice(None, -4), 0), 1),
                ((slice(None, None, -1), 0), 1),
                ((slice(None, None, 0), 0), 1),
                (slice(-2, None), tc.Tensor.dense("u64", [2], [8, 9])),
            ):
                with pytest.raises((ValueError, RuntimeError)):
                    tc.execute(service.dense[bounds].write(value))
            assert tc.execute(service.dense[0, 0]) == 0
            assert tc.execute(service.dense[-1, -1]) == 7
            span = tc.execute(service.dense[-1:, -1])
            assert span.shape == [1]
            assert list(span) == [7]
            tc.execute(service.dense._delete(key=(-1, -1)))
            assert tc.execute(service.dense[-1, -1]) == 0
            assert tc.execute(service.dense[-1, -2]) == 4

            assert service.checked_write(index=0, enabled=False) == 0
            assert tc.execute(service.dense[0, 0]) == 0
            assert service.checked_write(index=0, enabled=True) == 0
            assert service.append_digits(digits=tc.Tuple([1, 2])) is None
            assert service.append_twice_used(digit=3) == [None, None]
            assert service.append_explicit(digit=4) == [None, None]
            with pytest.raises(RuntimeError, match="out of range"):
                service.checked_write(index=9, enabled=True)
            assert tc.execute(service.dense[0, 0]) == 51234
            assert service.count_to(limit=2) == 2
            assert tc.execute(service.dense[0, 0]) == 1
            assert service.replace_point(column=1) == [6, 9]
            assert tc.execute(service.dense[-1, 1]) == 9


class Caption(tc.String):
    def __init__(self, *, text):
        super().__init__(text)


class Metadata(tc.Map):
    def __init__(self, *, fields):
        super().__init__(fields)


class Dimensions(tc.Tuple):
    pass


class Count(tc.Number):
    pass


class Width(tc.I64):
    pass


class Images(tc.Library):
    publisher = "example-devco"
    resource_name = "images"
    version = "0.1.0"

    @tc.post
    def column(self, image: Image) -> Image:
        return image.column()

    @tc.post
    def column_dtype(self, image: Image) -> tc.String:
        return image.column().dtype

    @tc.post
    def select(self, images: tc.Map, key: tc.String) -> tc.Tensor:
        return images[key]

    @tc.get
    def caption(self) -> Caption:
        return tc.String("https://example.test/images")

    @tc.post
    def metadata(self, fields: tc.Map) -> Metadata:
        return fields

    @tc.post
    def dimension(self, sizes: tc.Tuple, index: tc.Value):
        return sizes[index]

    @tc.post
    def dimensions(self, sizes: tc.Tuple) -> Dimensions:
        return [sizes.len(), sizes[-1], sizes[1:2]]

    @tc.post
    def records(self, items: tc.Tuple) -> Dimensions:
        return items

    @tc.post
    def matches(self, items: tc.Tuple):
        return items.eq([4, 9])

    @tc.get
    def count(self) -> Count:
        return tc.I64(42)

    @tc.get
    def width(self) -> Width:
        return tc.I64(4)


@pytest.mark.parametrize("transport", ["local", "http"])
def test_tensor_subclass_uses_an_inherited_native_type(tmp_path, monkeypatch, transport):
    image = Image.dense("u64", [2], [4, 9])

    def check_results(library):
        images = {"item._freqfs": image, "k" * 300: tc.Tensor.dense("u64", [1], [7])}
        with pytest.raises(RuntimeError):
            library.select(images={"image": 3}, key=None)
        assert list(library.select(images=images, key="item._freqfs")) == [4, 9]
        assert list(library.select(images=images, key="k" * 300)) == [7]

        class Key(str):
            __eq__ = object.__eq__
            __hash__ = object.__hash__

        fields = library.metadata(fields={Key("width"): tc.I64(4)})
        assert type(fields) is Metadata
        assert type(fields["width"]) is tc.I64
        assert inspect_ir(fields["width"]) == 4
        with pytest.raises(RuntimeError):
            library.metadata(fields={Key("width"): 4, Key("width"): 9})

        records = [{"width": 4}, {"width": 9}]
        result = library.records(items=tc.Tuple(records))
        assert type(result) is Dimensions
        assert inspect_ir(library.records(items=result)) == records

        for sizes in ([4, 9], tc.Tuple([4, 9]), tc.Tuple[tc.Value]([4, 9])):
            assert library.matches(items=sizes) is True
            with pytest.raises(RuntimeError):
                library.dimension(sizes=sizes, index=None)
            assert library.dimension(sizes=sizes, index=-1) == 9
            dimensions = library.dimensions(sizes=sizes)
            assert type(dimensions) is Dimensions
            assert type(dimensions[-1]) is tc.Tuple
            assert inspect_ir(dimensions) == [2, 9, [9]]
        assert type(library.count()) is tc.I64
        assert type(library.width()) is Width

    assert type(image) is Image
    assert tc.uri(image) == tc.uri(tc.Tensor)
    assert tc.state.form_of(Image([4, 9], width=2)) == tc.state.form_of(image)

    if transport == "local":
        require_local_tensor_backend()
        with tc.scoped_context() as ctx:
            title = ctx.bind("title", Caption(text="image"))
            assert type(title) is Caption
            assert type(tc.after(tc.state.id("ready"), title)) is Caption
            assert type(tc.cond(tc.state.id("ready"), title, title)) is Caption
            assert type(tc.state.while_loop(tc.state.id("more"), tc.state.id("step"), title)) is Caption
            assert type(tc.cond(tc.state.id("ready"), image, tc.Tensor(tc.state.id("other")))) is tc.Tensor
        token = install_token(Images.class_id().path)
        with tc.kernel.with_library(Images(), data_dir=tmp_path, token=token) as kernel:
            with tc.backend(kernel):
                check_results(Images())
                result = Images().column(image=image)
                try:
                    assert type(result) is Image
                    assert result.shape == [2, 1]
                    assert Images().column_dtype(image=image) == result.dtype
                    with pytest.raises(RuntimeError):
                        Images().column_dtype(image=Image.dense("u64", [1], [4]))
                    with pytest.raises(TypeError):
                        Images().column(image=result)
                    assert [list(column) for column in result] == [[4], [9]]
                finally:
                    del result
            with tc.backend(kernel, mode="deferred") as executor:
                caption = Images().caption()
            assert type(executor.execute(caption)) is Caption
        return

    monkeypatch.setenv("TC_DATA_DIR", str(tmp_path / "data"))
    monkeypatch.setenv("TC_WORKSPACE", str(tmp_path / "workspace"))
    actor_id = "test-installer"
    secret = tc.auth.generate_actor_secret(actor_id)
    process, address = tc_testing.start_rust_example(
        "http_rpc_native_host",
        args=("--bind=127.0.0.1:0", f"--actor-id={actor_id}", f"--secret-key-b64={secret}"),
    )
    try:
        host = f"http://{address}"
        token = tc.auth.mint_rjwt_token(
            host=host, actor_id=actor_id, libs=[Images.class_id()],
            ttl_secs=300, secret_key_b64=secret,
        )
        tc.install(Images, remote=host, token=token)
        check_results(Images(authority=tc.URI.parse(host)))
        with tc.backend(mode="deferred"):
            call = Images(authority=tc.URI.parse(host)).column(image=image)
            caption = Images().caption()
        assert type(call) is Image
        result = tc.execute(call)
        assert type(result) is Image
        assert result.shape == [2, 1]
        assert Images(authority=tc.URI.parse(host)).column_dtype(image=image) == result.dtype
        assert [list(column) for column in result] == [[4], [9]]
        assert type(tc.Host(host, token=token).execute(caption)) is Caption
    finally:
        process.kill()
        process.wait()


class TensorSlice(tc.Library):
    publisher = "example-devco"
    resource_name = "tensor_slice"
    version = "0.1.0"

    @tc.post
    def slice_tensor(self, x: tc.Tensor) -> tc.Tensor:
        return x.slice([(1, 4)])

    @tc.post
    def slice_sum(self, x: tc.Tensor) -> tc.Number:
        return x.slice([(1, 4)]).sum()


class TensorOps(tc.Library):
    publisher = "example-devco"
    resource_name = "tensor_ops"
    version = "0.1.0"

    @tc.post
    def identity(self, x: tc.Tensor) -> tc.Tensor:
        return x

    @tc.post
    def dimensions(self, x: tc.Tensor):
        rows, columns = x.shape
        return [rows, columns, x.shape[0], x.dtype, x.ndim, x.size]

    @tc.post
    def reshaped_axis(self, x: tc.Tensor, columns: tc.Number, axis: tc.Number) -> tc.Number:
        return x.reshape([2, columns]).shape[axis]

    @tc.post
    def rows_if_matrix(self, x: tc.Tensor, check: tc.Bool) -> tc.Number:
        if check:
            [rows, columns] = x.shape
        else:
            rows, columns = [0, 0]
        return rows

    @tc.post
    def dense_exp(self, x: tc.Tensor) -> tc.Tensor:
        return x.as_dense().exp()

    @tc.post
    def mean_with_implicit_zeros(self, x: tc.Tensor) -> tc.Number:
        return x.mean()

    @tc.post
    def cast_u64(self, x: tc.Tensor) -> tc.Tensor:
        return x.cast(tc.uri(tc.U64))

    @tc.post
    def sum_axis_keepdims(self, x: tc.Tensor) -> tc.Tensor:
        return x.sum(axes=[1], keepdims=True)

    @tc.post
    def reduce_axes(self, x: tc.Tensor, axes: tc.Tuple):
        return x.norm(axis=0), x.sum(axes=axes)

    @tc.post
    def compare(self, x: tc.Tensor, n: tc.Number):
        return (n < x).all(), (x > n).any(), (n == x).any(), x.sum(axes=[0]).gt(n)

    @tc.post
    def affine(self, x: tc.Tensor, n: tc.Number):
        return n.add(n * x).mean(axes=[-1])

    @tc.post
    def transpose_3d(self, x: tc.Tensor) -> tc.Tensor:
        return x.transpose((2, 0, 1))

    @tc.post
    def add_broadcast(self, x: tc.Tensor, y: tc.Tensor) -> tc.Tensor:
        return x + y


    @tc.post
    def chained_geometry(self, x: tc.Tensor) -> tc.Tensor:
        return x.reshape([1, 2, 3]).broadcast([2, 2, 3]).slice([1, (0, 2), (0, 3)]).transpose([1, 0]).slice([(0, 3), 1])

    @tc.post
    def chained_write(self, x: tc.Tensor) -> tc.Tensor:
        return tc.after(x.transpose([1, 0]).slice([(1, 3), 1]).write(9), x)

    @tc.post
    def selected_write(self, x: tc.Tensor) -> tc.Tensor:
        return tc.after(x.slice([1, (1, 3)]).write(9), x)

    @tc.post
    def write_copy(self, x: tc.Tensor):
        copied = x.copy()
        return tc.after(copied[0, 0].write(9), (x[0, 0], copied[0, 0]))

    @tc.post
    def repeated_selection_write(self, x: tc.Tensor) -> tc.Tensor:
        return tc.after(x.slice([(0, 2), (0, 3)]).slice([1, (1, 3)]).write(9), x)

    @tc.post
    def identity_reshape_write(self, x: tc.Tensor) -> tc.Tensor:
        return tc.after(x.reshape([2, 3]).write(9), x)

    @tc.post
    def transformed_selection_write(self, x: tc.Tensor) -> tc.Tensor:
        return tc.after(x.slice([(0, 2), (0, 3)]).transpose([1, 0]).write(9), x)


def test_tensor_slice_executes_via_local_python_client(tmp_path: pathlib.Path):
    dense_u64, _ = require_local_tensor_backend()

    library = TensorSlice()
    token = install_token(TensorSlice.class_id().path)
    kernel = tc.kernel.with_library(library, data_dir=tmp_path, token=token)
    try:
        install = tc.install(TensorSlice, kernel=kernel, data_dir=tmp_path, token=token)
        assert install is None

        with tc.backend(kernel):
            tensor = dense_u64([5], [10, 20, 30, 40, 50])

            sliced = tc_testing.run_with_timeout(TIMEOUT_SECONDS, lambda: library.slice_tensor(x=tensor))
            assert isinstance(sliced, tc.Tensor)
            assert sliced.shape == [3]
            assert list(sliced.iter_elements()) == [20, 30, 40]

            total = tc_testing.run_with_timeout(TIMEOUT_SECONDS, lambda: library.slice_sum(x=tensor))
            assert total == 90
    finally:
        kernel.shutdown()


def test_library_unpacks_tensor_shape_at_runtime(tmp_path: pathlib.Path):
    dense_u64, _ = require_local_tensor_backend()
    library = TensorOps()
    token = install_token(TensorOps.class_id().path)
    kernel = tc.kernel.with_library(library, data_dir=tmp_path, token=token)
    try:
        with tc.backend(kernel):
            dense = dense_u64([2, 3], [0] * 6)
            sparse = tc.Tensor.sparse("u64", [4, 5], [([1, 2], 7)])
            dtype = str(tc.URI(tc.U64))
            assert list(library.dimensions(x=dense)) == [2, 3, 2, dtype, 2, 6]
            assert list(library.dimensions(x=sparse)) == [4, 5, 4, dtype, 2, 20]
            assert library.rows_if_matrix(x=sparse, check=True) == 4
            assert library.reshaped_axis(x=dense, columns=3, axis=0) == 2
            assert library.reshaped_axis(x=dense, columns=3, axis=1) == 3
            with pytest.raises(RuntimeError) as error:
                library.reshaped_axis(x=dense, columns=2, axis=0)
            assert error.value.code == "bad_request"

            vector = dense_u64([2], [0, 0])
            volume = dense_u64([2, 1, 1], [0, 0])
            assert library.rows_if_matrix(x=volume, check=False) == 0
            with pytest.raises(RuntimeError, match=r"\b2\b.*\b1\b"):
                library.dimensions(x=vector)
            with pytest.raises(RuntimeError, match=r"\b2\b.*\b3\b"):
                library.rows_if_matrix(x=volume, check=True)
    finally:
        kernel.shutdown()


def test_tensor_ops_execute_via_local_python_client(tmp_path: pathlib.Path):
    dense_u64, dense_f64 = require_local_tensor_backend()

    library = TensorOps()
    token = install_token(TensorOps.class_id().path)
    kernel = tc.kernel.with_library(library, data_dir=tmp_path, token=token)
    try:
        install = tc.install(TensorOps, kernel=kernel, data_dir=tmp_path, token=token)
        assert install is None

        with tc.backend(kernel):
            cast_source = dense_f64([3], [1.0, 2.0, 3.0])
            casted = tc_testing.run_with_timeout(TIMEOUT_SECONDS, lambda: library.cast_u64(x=cast_source))
            assert isinstance(casted, tc.Tensor)
            assert casted.dtype == str(tc.URI(tc.U64))
            assert list(casted.iter_elements()) == [1, 2, 3]

            reduce_source = dense_f64([2, 2], [1.0, 2.0, 3.0, 4.0])
            reduced = tc_testing.run_with_timeout(TIMEOUT_SECONDS, lambda: library.sum_axis_keepdims(x=reduce_source))
            assert isinstance(reduced, tc.Tensor)
            assert reduced.shape == [2, 1]
            assert list(reduced.iter_elements()) == [3.0, 7.0]

            matrix = dense_f64([2, 2], [3.0, 0.0, 4.0, 12.0])
            norms, sums = library.reduce_axes(x=matrix, axes=tc.Tuple([-1]))
            assert list(norms) == [5.0, 12.0]
            assert list(sums) == [3.0, 16.0]

            all_above, any_above, equal, columns = library.compare(x=matrix, n=4)
            assert (all_above, any_above, equal) == (False, True, True)
            assert list(columns) == [1, 1]
            assert list(library.affine(x=matrix, n=2)) == [5.0, 18.0]

            transpose_source = dense_f64([2, 3, 2], [float(v) for v in range(12)])
            transposed = tc_testing.run_with_timeout(TIMEOUT_SECONDS, lambda: library.transpose_3d(x=transpose_source))
            assert isinstance(transposed, tc.Tensor)
            assert transposed.shape == [2, 2, 3]
            assert list(transposed.iter_elements()) == [0.0, 2.0, 4.0, 6.0, 8.0, 10.0, 1.0, 3.0, 5.0, 7.0, 9.0, 11.0]

            u64_transpose_source = dense_u64([2, 3, 2], list(range(12)))
            u64_transposed = tc_testing.run_with_timeout(
                TIMEOUT_SECONDS,
                lambda: library.transpose_3d(x=u64_transpose_source),
            )
            assert isinstance(u64_transposed, tc.Tensor)
            assert u64_transposed.shape == [2, 2, 3]
            assert list(u64_transposed.iter_elements()) == [0, 2, 4, 6, 8, 10, 1, 3, 5, 7, 9, 11]

            left = dense_f64([2, 1], [1.0, 2.0])
            right = dense_f64([1, 3], [10.0, 20.0, 30.0])
            broadcast_sum = tc_testing.run_with_timeout(TIMEOUT_SECONDS, lambda: library.add_broadcast(x=left, y=right))
            assert isinstance(broadcast_sum, tc.Tensor)
            assert broadcast_sum.shape == [2, 3]
            assert list(broadcast_sum.iter_elements()) == [11.0, 21.0, 31.0, 12.0, 22.0, 32.0]

            sparse = tc.Tensor.sparse("f64", [4], [([0], 2.0)])
            mean = tc_testing.run_with_timeout(
                TIMEOUT_SECONDS, lambda: library.mean_with_implicit_zeros(x=sparse)
            )
            assert mean == 0.5
            dense = tc_testing.run_with_timeout(
                TIMEOUT_SECONDS, lambda: library.dense_exp(x=sparse)
            )
            assert dense.layout == "dense"
            assert list(dense.iter_elements()) == pytest.approx([7.38905609893065, 1.0, 1.0, 1.0])
    finally:
        kernel.shutdown()


@pytest.mark.parametrize("dtype", ["i8", "i16", "i32", "i64", "u8", "u16", "u32", "u64", "f32", "f64"])
@pytest.mark.parametrize("sparse", [False, True])
def test_all_real_tensor_layouts_round_trip_through_native_host(tmp_path, dtype, sparse):
    library = TensorOps()
    token = install_token(TensorOps.class_id().path)
    kernel = tc.kernel.with_library(library, data_dir=tmp_path, token=token)
    try:
        with tc.backend(kernel):
            source = tc.Tensor.sparse(dtype, [2, 3], [([1, 2], 7)]) if sparse else tc.Tensor.dense(dtype, [2], [0, 7])
            result = tc_testing.run_with_timeout(TIMEOUT_SECONDS, lambda: library.identity(x=source))
            assert isinstance(result, tc.Tensor)
            assert result.dtype == source.dtype
            assert result.layout == source.layout
            assert result.shape == source.shape
            assert list(result.iter_elements()) == ([([1, 2], 7)] if sparse else [0, 7])
            assert list(result) == ([(1, 2)] if sparse else [0, 7])
            assert result.schema == source.schema == [source.dtype, source.shape]
            if not sparse and dtype == "u64":
                with pytest.raises(TypeError):
                    result.keys()
            if sparse:
                if dtype == "f64":
                    keys = iter(result)
                    assert next(keys) == (1, 2)
                    keys.close()
                    assert next(keys, None) is None
                    assert list(result.iter_elements()) == [([1, 2], 7)]
                    [(key, scalar)] = result.items()
                    assert key == (1, 2)
                    assert scalar.shape == []
                    doubled = library.add_broadcast(x=scalar, y=scalar)
                    assert doubled.shape == []
                    with pytest.raises(TypeError):
                        iter(doubled)
                    assert list(doubled.iter_elements()) == [14]

                    blocks = tc.Tensor.sparse(dtype, [2, 3], [([1, 2], 7)], sparse_axis=0)
                    resolved = library.identity(x=blocks)
                    [(key, block)] = resolved.items()
                    assert key == (1,)
                    assert list(block) == [0, 0, 7]
                    assert resolved.schema == blocks.schema == [blocks.dtype, [2, 3], 0]
                    assert block.schema == [blocks.dtype, [3]]

                    empty = tc.Tensor.sparse(dtype, [2, 3], [])
                    result = tc_testing.run_with_timeout(TIMEOUT_SECONDS, lambda: library.identity(x=empty))
                    assert result.shape == empty.shape
                    assert list(result.iter_elements()) == []

                    invalid = tc.Tensor.sparse(dtype, [2, 3], [([2, 0], 1)])
                    with pytest.raises(RuntimeError) as error:
                        library.identity(x=invalid)
                    assert error.value.code == "bad_request"
    finally:
        kernel.shutdown()


def test_chained_geometry_and_write_through_retain_operands_on_native_host(tmp_path):
    library = TensorOps()
    token = install_token(TensorOps.class_id().path)
    kernel = tc.kernel.with_library(library, data_dir=tmp_path, token=token)
    try:
        with tc.backend(kernel):
            source = tc.Tensor.dense("f64", [2, 3], list(range(6)))
            result = tc_testing.run_with_timeout(TIMEOUT_SECONDS, lambda: library.chained_geometry(x=source))
            assert result.shape == [3]
            assert list(result.iter_elements()) == [3, 4, 5]
            for operation in (
                library.chained_write,
                library.repeated_selection_write,
                library.identity_reshape_write,
                library.transformed_selection_write,
            ):
                with pytest.raises(RuntimeError, match="read-only"):
                    tc_testing.run_with_timeout(TIMEOUT_SECONDS, lambda: operation(x=source))
            unchanged = tc_testing.run_with_timeout(TIMEOUT_SECONDS, lambda: library.identity(x=source))
            assert list(unchanged.iter_elements()) == [0, 1, 2, 3, 4, 5]
            written = tc_testing.run_with_timeout(TIMEOUT_SECONDS, lambda: library.selected_write(x=source))
            assert list(written.iter_elements()) == [0, 1, 2, 3, 9, 9]
            assert library.write_copy(x=source) == [0, 9]
    finally:
        kernel.shutdown()
