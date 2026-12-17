"""Python-owned generic reflection primitives for consumer-owned graphs.

This module provides small metadata helpers that consumers can use to describe
value types, typed value references, operation contracts, and local output type
inference. It intentionally does not own graph topology, scheduling, or remote
execution. Topology, scheduling, and execution remain consumer-owned; in other
words, topology and execution remain consumer-owned.

The first intended client-side consumer is the existing TensorGraphBuilder /
TensorNodeRecord shape from Phase 1 autodiff. Method URIs are metadata and local
resolver lookup keys only; they do not replace concrete TensorOperator VJP
dispatch and they do not imply server-side derivative execution.

Tensor-like consumer example::

    tensor_spec = TypeSpec(
        class_uri="/state/collection/tensor",
        params={"dtype": "float32", "shape": [3, 4]},
    )
    output_ref = TypedValueRef(
        namespace="my_graph",
        value="node_0_out",
        output=None,
        value_type=tensor_spec,
    )

    def infer_tensor_identity(inputs, params):
        return [tensor_spec]

    contract = OperationContract(
        method_uri="/tensor/identity/v1",
        params_schema={},
        output_type_rule=infer_tensor_identity,
    )
    inferred_outputs = contract.infer_outputs([output_ref.value_type], {})

Non-tensor consumer example::

    cost_vector_spec = TypeSpec(
        class_uri="/planner/cost_vector",
        params={"dimension": 16},
    )
    cost_ref = TypedValueRef(
        namespace="query_planner",
        value="join_order_cost",
        output="cost",
        value_type=cost_vector_spec,
    )

    # This type class has no tensor dtype or shape fields. A query planner can
    # still attach domain-specific metadata and validate its own graph topology.

Missing-inference failure example::

    contract = OperationContract(method_uri="/unsupported/op", params_schema={})
    contract.infer_outputs([], {})
    # Raises OperationContractError("missing_output_type_rule", ...).
    # Topology validation belongs to the consumer.
"""
from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from types import MappingProxyType
from typing import Callable, Sequence, cast


class ReflectionError(Exception):
    """Raised for invalid reflection metadata.

    First positional argument is a machine-readable category string.
    """

    def __init__(self, category: str, *args: object) -> None:
        super().__init__(category, *args)
        self.category = category


class OperationContractError(Exception):
    """Raised for invalid operation contract construction.

    First positional argument is a machine-readable category string.
    """

    def __init__(self, category: str, *args: object) -> None:
        super().__init__(category, *args)
        self.category = category


def _freeze_type_params(params: Mapping[str, object]) -> Mapping[str, object]:
    active: set[int] = set()

    def freeze(value: object) -> object:
        if value is None or isinstance(value, (str, int, float)):
            return value

        identity = id(value)
        if identity in active:
            raise ReflectionError("invalid_type_spec", "cyclic TypeSpec parameters")

        active.add(identity)
        result: object
        if isinstance(value, Mapping):
            entries = {}
            for key, child in value.items():
                if not isinstance(key, str):
                    raise ReflectionError("invalid_type_spec", "TypeSpec parameter keys must be strings")
                entries[key] = freeze(child)
            result = MappingProxyType(entries)
        elif isinstance(value, (list, tuple)):
            result = tuple(freeze(child) for child in value)
        else:
            raise ReflectionError("invalid_type_spec", "unsupported TypeSpec parameter value")
        active.remove(identity)
        return result

    try:
        return cast(Mapping[str, object], freeze(params))
    except RecursionError as exc:
        raise ReflectionError("invalid_type_spec", "TypeSpec parameters are too deeply nested") from exc


@dataclass(frozen=True)
class TypeSpec:
    """A TinyChain value type with read-only construction parameters."""

    class_uri: str
    params: Mapping[str, object]

    def __post_init__(self) -> None:
        if not self.class_uri:
            raise ReflectionError("invalid_type_spec", "class_uri must be non-empty")

        params = self.params
        if not isinstance(params, Mapping):
            try:
                params = dict(params)
            except (TypeError, ValueError) as exc:
                raise ReflectionError("invalid_type_spec", "expected TypeSpec parameter entries") from exc

        object.__setattr__(self, "params", _freeze_type_params(params))

    def to_dict(self) -> dict:
        def export(value: object) -> object:
            if isinstance(value, Mapping):
                entries = {}
                for key, child in value.items():
                    entries[key] = export(child)
                return entries
            if isinstance(value, tuple):
                return [export(child) for child in value]
            return value

        return {
            "class_uri": self.class_uri,
            "params": {key: export(self.params[key]) for key in sorted(self.params)},
        }

    @classmethod
    def from_dict(cls, data: dict) -> TypeSpec:
        try:
            return cls(class_uri=data["class_uri"], params=data.get("params", {}))
        except KeyError as exc:
            raise ReflectionError("invalid_type_spec", f"missing required key: {exc}") from exc


@dataclass(frozen=True)
class TypedValueRef:
    """Reference to a named value in a computation graph with its type annotation."""

    namespace: str | None
    value: str
    output: str | None
    value_type: TypeSpec

    def __post_init__(self) -> None:
        if not self.value:
            raise ReflectionError("invalid_typed_value_ref", "value must be non-empty")

    def to_dict(self) -> dict:
        return {
            "namespace": self.namespace,
            "output": self.output,
            "value": self.value,
            "value_type": self.value_type.to_dict(),
        }

    @classmethod
    def from_dict(cls, data: dict) -> TypedValueRef:
        try:
            return cls(
                namespace=data.get("namespace"),
                value=data["value"],
                output=data.get("output"),
                value_type=TypeSpec.from_dict(data["value_type"]),
            )
        except KeyError as exc:
            raise ReflectionError("invalid_typed_value_ref", f"missing required key: {exc}") from exc


@dataclass(frozen=True)
class OperationContract:
    """Contract describing an operation's method URI, parameter schema, and output type rule."""

    method_uri: str
    params_schema: dict[str, object]
    # Equality/hashing on this field is identity-based for callables (two
    # behaviorally-identical lambdas compare unequal); nothing depends on
    # contract equality/hashing today.
    output_type_rule: Callable[[Sequence[TypeSpec], Mapping[str, object]], list[TypeSpec]] | None = None

    def __post_init__(self) -> None:
        if not self.method_uri or not self.method_uri.strip():
            raise OperationContractError("invalid_method_uri", "method_uri must be non-empty")
        object.__setattr__(self, "params_schema", dict(self.params_schema))

    def infer_outputs(
        self,
        inputs: Sequence[TypeSpec],
        params: Mapping[str, object],
    ) -> list[TypeSpec]:
        if self.output_type_rule is None:
            raise OperationContractError(
                "missing_output_type_rule",
                f"{self.method_uri!r} has no output_type_rule for inference",
            )
        return self.output_type_rule(inputs, params)
