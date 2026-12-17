from __future__ import annotations

import pathlib

import pytest

import tinychain as tc

from .support import install_token


def test_tensor_composition_stays_in_the_request(tmp_path):
    class Values(tc.Library):
        publisher = "example-devco"
        resource_name = "native-values"
        version = "0.1.0"

        @tc.post
        def double(self, tensor: tc.Tensor):
            return {"tensor": [tensor + tensor]}

        @tc.post
        def doubled_sum(self, tensor: tc.Tensor) -> tc.Number:
            doubled = tensor + tensor
            return doubled.sum()

        @tc.get
        def constructed(self) -> tc.Tensor:
            return tc.Tensor.dense("u64", [2], [3, 4])

        @tc.get
        def zero_sparse(self) -> tc.Tensor:
            return tc.Tensor.sparse("u64", [2, 3], sparse_axis=0)

    token = install_token(Values.class_id().path)
    with tc.kernel.with_library(Values(), data_dir=tmp_path, token=token) as kernel:
        with tc.backend(kernel):
            assert list(Values().constructed()) == [3, 4]
            zero = Values().zero_sparse()
            schema = [str(tc.URI(tc.U64)), [2, 3], 0]
            assert zero.schema == schema
            assert list(zero.iter_elements()) == []

            key = ((tc.URI(tc.U64), [2]), [1, 2])
            assert list(kernel.request("GET", tc.URI(tc.Tensor).path, body=key).value()) == [1, 2]

            reference = tc.state.GetOpRef(tc.URI(tc.Tensor), key)
            total = tc.URI(Values.class_id(), "doubled_sum")
            with pytest.raises(RuntimeError):
                kernel.request("POST", total.path, body={"tensor": reference})

            body = {"tensor": tc.Tensor.dense("u64", [2], [1, 2])}
            assert tc.execute(tc.opref.post(total, body=body)) == 6

            sparse = tc.Tensor.sparse("u64", [2, 3], sparse_axis=0)
            assert sparse.schema == schema
            assert tc.execute(tc.opref.post(total, body={"tensor": sparse})) == 0

            with pytest.raises(TypeError):
                kernel.request("POST", total.path, body={"tensor": tc.Tensor.dense("u64", [2])})
            with pytest.raises(RuntimeError) as error:
                kernel.request("POST", total.path, body={"tensor": tc.Tensor.dense("u64", [2], [])})
            assert error.value.code == "bad_request"

            response = kernel.request("POST", tc.URI(Values.class_id(), "double").path, body=body)
            with pytest.raises(TypeError):
                kernel.request("POST", total.path, body=response)
            projected = response.value()
            with pytest.raises(TypeError):
                kernel.request("POST", total.path, body=projected)
            assert list(projected["tensor"][0]) == [2, 4]


def test_install_python_library(tmp_path: pathlib.Path):
    class Example(tc.Library):
        publisher = "example-devco"
        resource_name = "example"
        version = "0.1.0"
        dependencies = ()

        @tc.get
        def hello(self):
            return "hello"

    token = install_token(Example.class_id().path)
    kernel = tc.kernel.with_library(
        Example(),
        data_dir=tmp_path,
        token=token,
    )
    try:
        resp = tc.install(
            Example,
            kernel=kernel,
            data_dir=tmp_path,
            token=token,
        )
        assert resp is None

        class Example(tc.Library):
            publisher = "example-devco"
            resource_name = "example"
            version = "0.1.0"

            @tc.get
            def hello(self) -> tc.String:
                ...

        stub = Example()
        with tc.backend(kernel, mode="deferred"):
            op = stub.hello()
            response = kernel.request("GET", op.op.path)
            assert response.value() == "hello"
    finally:
        kernel.shutdown()


class Count(tc.Number):
    pass


def test_install_python_library_string_render(tmp_path: pathlib.Path):
    class Greeter(tc.Library):
        publisher = "example-devco"
        resource_name = "greeter"
        version = "0.1.0"

        @tc.get
        def hello(self, name: str) -> tc.String:
            return tc.String("Hello, {{name}}!").render(name=name)

        @tc.post
        def describe(self, template: tc.String, count: Count, default: tc.Number):
            selected = tc.cond(count > 0, count, default)
            return template.render(total=selected + 1)

    token = install_token(Greeter.class_id().path)
    kernel = tc.kernel.with_library(
        Greeter(),
        data_dir=tmp_path,
        token=token,
    )
    try:
        resp = tc.install(
            Greeter,
            kernel=kernel,
            data_dir=tmp_path,
            token=token,
        )
        assert resp is None

        with tc.backend(kernel, token=token):
            assert Greeter().hello(name="Ada") == "Hello, Ada!"
            for count, expected in [(2, "3 items"), (0, "5 items")]:
                assert Greeter().describe(template="{{total}} items", count=count, default=4) == expected
    finally:
        kernel.shutdown()
