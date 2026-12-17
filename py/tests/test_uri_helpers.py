import pytest

import tinychain as tc
from tinychain.uri import validate_publisher, validate_resource_path, validate_version


def test_uri_library_builder():
    root = tc.URI("lib", "example-devco", "math", "1.2.3")
    assert root.path == "/lib/example-devco/math/1.2.3"

    route = tc.URI("lib", "example-devco", "math", "1.2.3", "add")
    assert route.path == "/lib/example-devco/math/1.2.3/add"


def test_uri_service_builder():
    root = tc.URI("service", "example-devco", "ml", "trainer", "0.1.0")
    assert root.path == "/service/example-devco/ml/trainer/0.1.0"


def test_uri_state_builder():
    root = tc.URI("state", "demo", "users")
    assert root.path == "/state/demo/users"

    media = tc.URI("state", "media", "images", "cats")
    assert media.path == "/state/media/images/cats"


def test_uri_construction_requires_a_concrete_class_link():
    class ClassAccessor:
        def __init__(self, reference):
            self.reference = reference

        def class_(self):
            return self.reference

    link = tc.Link("/state/scalar")
    assert tc.URI(ClassAccessor(link), "reflect").path == "/state/scalar/reflect"

    with pytest.raises(TypeError):
        tc.URI(ClassAccessor(tc.state.id("class")))


def test_uri_healthz_builder():
    assert tc.URI("healthz").path == "/healthz"


def test_authority_and_origin_helpers():
    assert tc.authority("127.0.0.1:8702") == "127.0.0.1:8702"
    assert tc.authority("http://127.0.0.1:8702/lib/example-devco/x/0.1.0") == "127.0.0.1:8702"
    assert tc.origin("127.0.0.1:8702") == "http://127.0.0.1:8702"
    assert tc.origin("https://api.example.com:443/lib/x") == "https://api.example.com:443"


def test_uri_composition_preserves_authority():
    base = tc.URI.parse("https://api.example.com:443/lib/example-devco/math/1.2.3")
    child = tc.URI(base, "add")
    assert child.path == "/lib/example-devco/math/1.2.3/add"
    assert str(child) == "https://api.example.com:443/lib/example-devco/math/1.2.3/add"

    copied = tc.URI(path=base)
    assert copied.path == base.path
    assert str(copied) == str(base)

    child_from_text = tc.URI("https://api.example.com:443/lib/example-devco/math/1.2.3", "mul")
    assert child_from_text.path == "/lib/example-devco/math/1.2.3/mul"
    assert str(child_from_text) == "https://api.example.com:443/lib/example-devco/math/1.2.3/mul"


def test_uri_composition_explicit_authority_override_wins():
    base = tc.URI.parse("https://api.example.com:443/lib/example-devco/math/1.2.3")
    overridden = tc.URI(base, "add", scheme="http", host="localhost", port=8702)
    assert overridden.path == "/lib/example-devco/math/1.2.3/add"
    assert str(overridden) == "http://localhost:8702/lib/example-devco/math/1.2.3/add"


def test_application_identity_segments_match_the_rust_contract():
    assert validate_publisher("example-devco") == "example-devco"
    assert validate_resource_path("models/llama") == ("models", "llama")
    assert validate_version("1.2.3-alpha.1+build.5") == "1.2.3-alpha.1+build.5"
    for invalid in (".txfs", "Example", "1.2.3"):
        with pytest.raises(ValueError):
            validate_resource_path(invalid)
    for invalid in ("1.2", "01.2.3", "1.2.3-01"):
        with pytest.raises(ValueError):
            validate_version(invalid)


def test_literal_segment_escaping_round_trips_once():
    for name in ("λ", "名字", "literal%name", "%2f", "release+build"):
        value = tc.URI("state", name)
        assert tc.URI.parse(str(value)) == value
        assert tc.URI(value, name).path.startswith(value.path + "/")
        if "%" in name:
            assert "%25" in value.path
    with pytest.raises(ValueError):
        tc.URI.parse("/state/%2f")
    with pytest.raises(ValueError):
        tc.URI.parse("/state/%2e%2e")
