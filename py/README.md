# TinyChain Python Client

The Python client provides symbolic TinyChain values, application authoring,
deferred graph construction, HTTP access, and an optional in-process host.
The required `tinychain_local` extension supplies the shared Rust value and IR
codecs even for HTTP-only clients. All backends use the same application definitions and native request
semantics; Python does not own transaction lifecycle or server routing.

## Install and test

From the client repository root:

```bash
python -m pip install maturin
python -m maturin develop --manifest-path rust/Cargo.toml
python -m pip install -e py
python -m pytest py/tests
```

The default extension includes the native scalar core and the shared Rust HTTP
client. Enable `--features local-host` to include the embedded host and WASM.
From the runtime workspace, build and install that configuration with:

```bash
scripts/install_tc_server_python.sh
```

Tests which require local execution must fail if that extension is unavailable;
they must not silently switch to HTTP or a mock backend.

Python retains its authoring wrappers. The client boundary lowers them into
native values and IR. Embedded execution passes those values directly, while
HTTP uses the Rust stream codecs. Inspect authoring values with
`tc.state.form_of(...)`. The former State `to_json()` and `from_json()` APIs
have been removed.

Literal `Map` values iterate over keys and expose `keys()`, `items()`, and
`values()`. Literal `Tuple` values iterate over elements in order. Resolve
symbolic references before using Python iteration. Use `tc.Map` and `tc.Tuple`
for ordinary containers of States, including nested maps and tuples. Use
`tc.Tuple[tc.Value]` for a tuple-valued storage column or an explicitly typed
tuple of literal Values. Maps and symbolic expressions cannot be literal Values.
Element annotations such as `tc.Map[tc.String]` and `tc.Tuple[tc.Number]`
preserve the type of symbolic lookups during compilation. They do not cast
the contents. Maps and tuples support equality and inequality over literal
contents. Ordering is available on ordered scalar types.

Bare valid HTTP/HTTPS or hostless Link text decodes as a Link. Constructing a
Python `String` keeps String semantics; its encoder escapes URI-shaped text with
the String type tag. Known type paths take precedence over invocation subjects;
calls targeting native `/state/...` paths use explicit operation-reference tags.
Old URI-keyed Link maps are unsupported; recreate development data using them.
Python `str` and `bytes` arguments retain their String and Bytes types on both
transports. Use a `Link` or `URI` argument for a native link.

Each native materialization has a finite byte budget and inherits the owning
Rust structural depth limit. `Host(max_materialization_bytes=...)` bounds JSON
uploads, ordinary responses, and each row of a streamed collection. Collection
responses inherit the request deadline and can be closed early.
HTTP Class responses return an installable definition mapping. HTTP does not
project Class instances or nested collections.

An explicit request header overrides a default header regardless of case.
Leave `Host`, `Content-Length`, and `Transfer-Encoding` to the transport.
The HTTP limit of 100 fields includes defaults and transport-generated fields.
A Host's default bearer token applies only to its origin. Credentials set on
a local backend stay local. For eager calls to absolute URIs, pass a configured
Host to `tc.backend(remote=host)` or supply an authorization header on the operation.

## Mental model

`tc.state.State` is the universal symbolic node. Scalars, values, collections,
references, and control flow all compile to the shared TinyChain IR. Typed
wrappers such as `tc.Number`, `tc.String`, `tc.Tuple`, `tc.Map`, and `tc.Tensor`
own their native operations.

Symbolic values do not use Python equality or truthiness as runtime semantics.
Use TinyChain operations for deferred comparisons, and use `form_of(...)` only
when tooling or tests need to inspect canonical in-memory structure.

Use `tc.Bool` for Boolean columns and `bool` or `tc.Bool` for Boolean route
parameters. A Boolean column accepts `True` and `False` and rejects integers.
A literal such as `tc.Bool(False)` has its Python truth value. Testing an
unresolved Boolean with `bool()` raises `TypeError`. Use `logical_and`,
`logical_or`, `logical_xor`, and `logical_not` in symbolic expressions, or
write an `if` statement in an Autograph route.

### Extending native types

Subclass a public type such as `tc.Tensor` or `tc.String` directly. The
subclass inherits its native type URI. You can add a constructor for Python
literals and methods that compose ordinary TinyChain operations.

```python
import tinychain as tc


class Image(tc.Tensor):
    def __init__(self, pixels, *, width):
        super().__init__(tc.Tensor.dense("u64", [width], pixels))

    def column(self):
        return self.reshape([2, 1])


class Images(tc.Library):
    publisher = "example-devco"
    resource_name = "images"
    version = "0.1.0"

    @tc.post
    def column(self, image: Image) -> Image:
        return image.column()


image = Image([4, 9], width=2)
other = Image.dense("u64", [2], [4, 9])
with tc.backend(mode="deferred"):
    call = Images().column(image=image)
```

Inherited factories, symbolic expressions, and matching host results use the
native form directly. Only the explicit `Image(...)` call runs your constructor.
Write methods in terms of the native API so they also work on symbolic inputs.
After installing `Images`, run `call` on that backend. The return annotation
projects the matching Tensor result as an `Image` on both transports.

Lexical bindings and `tc.after` preserve the subclass. A Service can also
declare `pixels = tc.chain.Sync(Image.dense("u64", [2]))`. The member keeps
the `Image` methods and routes writes through its Chain. Omit the contents
when declaring persistent storage and keep the inherited collection URI.

Use `tc.Class` when the class itself needs an installed identity and methods on
the host. A Python subclass alone adds client-side behavior.

Embedded requests exchange native values. Live collection results support
iteration without a wire conversion. Detached literals can be passed to either
transport.
Response materialization decodes explicit Value tuple tags into ordinary Python
lists and literal Link values into strings, including links naming reserved type
paths. Symbolic reference data retains its reference wrapper.

The implemented top-level namespaces are:

- `state` for native values, references, and collection types;
- `class` for immutable Class definitions;
- `lib` for JSON and WASM Libraries;
- `service` for executable Services and Sync-backed BTree, Table, and Tensor members;
- `host` for host capabilities and health.

The [Service example](examples/service.md) shows how to declare a Service and
run it locally or over HTTP.
Persistent collections belong to a Service. Use `tc.chain.Sync` with a collection
declaration. To declare a dense or sparse Tensor member, omit the contents.

Sparse Tensor values use ordinary implicit zeros, including in reductions. Operations
which change that zero background require explicit dense conversion; for example,
`x.as_dense().exp()` includes ones at coordinates omitted by sparse storage.
The conversion is lazy and retains the source.

`tree.insert(row)` and `table.insert(key, values)` emit PUT on the collection
and return a `Scalar` effect. Table insertion rejects an existing key.
Use `table.upsert(key, values)` to insert or replace one row,
`table.delete(key)` to delete one row, and `table.truncate()` to delete all rows.
Use a tuple or list of primary-key fields even for one Table column. A
single-column BTree accepts the item itself, as in `tc.after(tree.insert("key"), tree.count())`.

`BTree.copy_from(schema, source)` and `Table.copy_from(schema, source)` stream rows
from a native BTree or Table owner or view into a fresh collection. Columns map
by position. The destination schema determines key identity and iteration order,
and duplicate destination keys raise an error.

Every application mutation of a persistent mutable collection must pass through
its owning Chain, which records accepted mutations for recovery. Returned views
are read-only, including full selections and identity transforms. Tensor
`tensor.slice(bounds).write(value)` and Table
`table.where(column=bound).update(column=value)` / `.truncate()` send a mutation
to the original owner with that selector. Further selection, ordering, projection,
or transformation does not compose writable selectors; combine bounds at the
owner instead. Explicit copies have independent storage and may be mutated.

Python uses the same `Tensor` and `Table` wrappers for owner references and views.
There is no separate read-only Python type: the host rejects writes to views when
an expression executes. A selection convenience changes the mutation's target;
it does not make the returned view writable. For example, inside a decorated
method with `tensor` and `table` referring to owners:

| Expression | Target and result |
| --- | --- |
| `tensor.slice([1, (1, 3)]).write(9)` | Writes to the Tensor owner with the slice bounds. |
| `tensor.slice([1, (1, 3)]).transpose([0]).write(9)` | Targets a read-only view; execution rejects it, even though this transpose is an identity. |
| `table.where(key=slice(1, 3)).update(value=11)` | Updates the Table owner with the selected range. |
| `table.where(key=5).truncate()` | Deletes matching rows through the Table owner. |
| `table.where(key=slice(1, 3)).where(key=1).update(value=99)` | Targets the first read-only selection; execution rejects it. |

## URI construction

Use `tc.uri` and `tc.URI` rather than string concatenation. Application
identities contain a kind, publisher, one or more resource segments, and a
semantic version. Publishers, resource paths, and versions are explicit class
metadata; Python class names are not public identity.

Application classes expose their validated identity through `class_id()`, and
`tc.uri(subject)` retrieves the canonical URI of a type or instance. `tc.URI`
is the explicit constructor for boundary code. These builders reject invalid or
reserved segments before a request is sent. Authority-qualified URIs select a
remote host; path-only application URIs select the active local backend.
URI builders treat child names as literal identifier text and escape each segment
once. Parsing decodes canonical URI text once, preserving Unicode and literal
percent names. Symbolic references remain a separate IR representation.

## Author a Library

```python
import tinychain as tc

class Greeter(tc.Library):
    publisher = "example-devco"
    resource_name = "greeter"
    version = "1.0.0"

    @tc.get
    def hello(self, name: str) -> tc.String:
        return tc.String("Hello, {{name}}!").render(name=name)
```

Route names come from decorated member names. Decorators never accept public
paths. Route calls use keyword arguments, or `body=` for one explicit payload:

```python
greeter = Greeter()
result = greeter.hello(name="Ada")
```

`compile_ir(greeter)` returns a typed application definition with the canonical
Library URI as its sole top-level key. `MyClass.definition()` returns the
corresponding Class definition. These are the same authoring forms used for
installation.

Install that same definition locally or remotely through `tc.install`:

```python
host = tc.Host("https://host.example", token=token)
tc.install(greeter, remote=host)
```

For a WASM Library, pass the raw module through the same helper. The module
contains its canonical Library definition and export bindings; it is sent as an
`application/wasm` body without base64 or multipart encoding.

## Execution backends

Bound route methods are the ordinary application API. `tc.backend(...)` selects
eager local or deferred behavior for a lexical block:

```python
with tc.backend(mode="deferred"):
    plan = greeter.hello(name="Ada")
```

Use `tc.execute(plan)` on the active backend or `executor.execute(plan)` on a
specific executor. Relative paths use its embedded kernel. Absolute URLs use
HTTP. To send a relative call over HTTP, use `host.execute(plan)` on a
`tc.Host`. All three entry points require bound arguments and preserve matching
native subclasses. Use `host.request(...)` for a raw method, path, and body.

Matching `tc.Map` and `tc.Tuple` subclass annotations restore the subclass
without calling its constructor. Unannotated maps and sequences return as Python
dicts and lists. Numeric results keep their concrete dtype, so an `I64` result
can acquire the methods of an `I64` subclass while a broader `Number` subclass
annotation leaves it as `I64`.

Use keyed reads such as `mapping["len"]` or `mapping["eq"]` to read data
with the same name as a map operation. A keyed read addresses the map itself.

Use an embedded `KernelHandle` as a context manager, or call `shutdown()` before
releasing its runtime or reopening storage. See the
[Service example](examples/service.md) and [embedded lifecycle](../rust/README.md#embedded-lifecycle).

Python code never mints a transaction ID, commits, rolls back, or rewrites a
protocol claim. Those operations belong to the host and the most-specific
resource cluster.

## Classes

`tc.Class` declares an immutable, versioned Class value. A Class has one native
or user-defined parent and a prototype. Decorated instance methods compile to
ordinary prototype `OpDef`s whose `$self` is the concrete instance.
Undecorated Python methods, properties, and descriptors use ordinary Python
attribute lookup.

```python
class Message(tc.Class, tc.Map):
    publisher = "example-devco"
    resource_name = "message"
    version = "1.0.0"

    @tc.get
    def render(self, name: tc.String) -> tc.String:
        return tc.String("hello, {{name}}").render(name=name)

message = Message(prefix="hello")
```

`tc.install` submits each declared Class through the ordinary `/class` PUT path
before submitting the Library. The Library contains ordinary links to those
Classes. Each immutable install is independently idempotent, so retry is safe.

## Control flow and Autograph

`tc.cond`, `tc.after`, `tc.state.while_loop`, and `tc.state.for_each` construct
ordinary shared IR references. Graph order follows data dependencies; use
`tc.after` when side effects require an ordering edge that data flow does not
provide.

Decorated methods without an explicit `cxt`, `ctx`, or `txn` parameter use the
bounded Autograph transform. Its supported Python subset and rejection behavior
are defined in [DESIGN_AUTOGRAPH.md](DESIGN_AUTOGRAPH.md). An explicit context
parameter retains direct v1-style authoring.

Top-level operation contexts are lexical and single-assignment. `State` values
construct typed symbolic operations, but they are not namespaces or executors:

```python
with tc.scoped_context() as cxt:
    cxt.total = tc.Number(1)
    temporary = cxt.bind_auto(cxt.total + 1)
    op = cxt.result(temporary)
```

Assigning `cxt.total` again, binding the same value under another explicit name,
or shadowing `total` in a nested context raises `ValueError`. `bind_auto` is the
only API which generates a unique temporary name, and calling it again for the
same object returns its existing binding. Nested contexts may capture enclosing
bindings; leaving a context—normally, by exception, or by cancellation—restores
the previous context. `ContextResult.form` is an immutable snapshot.

The host validates emitted IR again. The normative binder, capture, `ForEach`,
`While`, and POST-input rules live in `tc-ir/IR_INTERFACE_GUIDELINES.md`; every
client must enforce that contract rather than inventing a language-specific
namespace.

Runtime `Ref` and request `OpRef` values are lowered to canonical IR only while
compiling a decorated route. Generic `tc.state.autobox` accepts semantic values
and canonical IR; it does not persist request descriptors or transport headers.

## Tensor and autodiff surface

Tensor methods use the shared State operation builders. Intermediate operations
retain their operands through lexical Context bindings: Library authoring and
TensorGraphBuilder supply those contexts, and manual composition uses
`with tc.scoped_context() as cxt:`. Chaining an unbound intermediate outside an
authoring context raises an explicit error. Materialized payloads occupy the
same State form as other client values; there is no separate Tensor view backend
or view-schema compiler.

`tc.Tensor` is the backend-neutral symbolic Tensor wrapper. Its operators and
methods compile to native collection routes; client APIs do not expose storage
engine names. `Tensor.dense(dtype, shape, values)` describes a dense Tensor.
`Tensor.sparse(dtype, shape, entries, sparse_axis=...)` accepts ordered,
unique, nonzero full-coordinate entries. The axis defaults to the final
dimension. A prefix through that axis identifies a dense sub-tensor with the
trailing dimensions. A scalar block is a dense Tensor of shape `[]`.
In a request or authored method, omitted sparse entries describe an all-zero
Tensor, as does an explicit empty sequence. Dense values require contents.

`tensor.dtype` reports the numeric class path. Constructors also accept short
names such as `"f32"`. Resolved tensors expose shape, rank, and size directly.
Declared and resolved tensors expose `tensor.schema` as `[dtype_path, shape]`,
with a third field for a nonfinal sparse axis. `tensor.sparse_axis` gives the axis
for any sparse layout.
During authoring, `tensor.type_spec` exposes advisory metadata for analysis.
Geometry operations carry forward shape and dtype facts they can infer. A reshape
or broadcast to `[2, columns]` with a symbolic `columns` has shape metadata
`(2, None)`. An absent shape field leaves the rank unknown. An active graph
builder can also supply named symbolic dimensions. Symbolic properties such as
`tensor.shape` build executable queries that depend on successful Tensor
execution. Python iteration requires a resolved value.

Indexing a known-rank Tensor with one coordinate per axis exposes numeric
operations on the selected value, such as `10 - tensor[1, 2]`. Partial indexing
and slicing use the Tensor API. Writing a selection still addresses the original
Tensor with the same bounds.

Arithmetic operators delegate to `add`, `sub`, `mul`, and `div`. For example,
`2 * x + 1` and `x.mul(2).add(1)` build the same operation. Subtraction and
division require a Tensor on the left. Comparisons produce elementwise masks.
For example, `(0 < x).all()` checks whether every element is positive.

Reduction axes count from zero or backwards from the end, so `x.mean([-1])`
reduces the last dimension. Each axis can appear only once. Omitting axes
selects all dimensions, while `[]` selects none. Reducing all axes returns a number unless
`keepdims=True`. When the rank is unknown, an expression like `x.sum(axes=[0])`
offers Tensor methods during authoring. At execution it returns a number for
a vector or a Tensor for a matrix.

The ten real dtypes are supported. Complex values require a host built with
complex Tensor support.

`tc.grad(...)` is an experimental call-site transform over canonical route IR.
Autodiff route discovery, dependency analysis, lowering, tracing, and derivative
metadata live under `tinychain.autodiff`. They do not change application install
format or add server-side artifact registries. A “derivative artifact” in this
package means Python-owned, immutable derivative-program metadata packaged as an
ordinary Library—not the removed server package/artifact architecture.

`tinychain.autodiff.compile_training_step` composes loss tracing,
differentiation, capture analysis, expansion, and lowering into one immutable
`CompiledTrainingStep`. The result contains lowered forward, derivative, and
per-parameter update programs plus their provenance. Backends supply an explicit
operation-handler registry and input bindings; the client does not install or
execute graph nodes one by one as an alternate runtime. The module contract in
`tinychain/autodiff/training_step.py` and
`py/tests/test_autodiff_training_step_*.py` are authoritative for its precise
compile sequence, supported operators, and failure categories.

The supported operation set and validation behavior are executable contracts in
`py/tests/test_autodiff_*.py`. Experimental APIs should remain labeled as such;
planned compiler or optimizer work belongs in the roadmap, not this README.

## Response and collection behavior

Use `tc.execute(...)` for ordinary calls. A direct embedded `kernel.request(...)`
returns a `StateHandle` when there is a result. Call `handle.value()` to project
it into Python. A TinyChain null is a handle whose value is `None`. Operations
with no result return `None` directly. Successful `tc.install(...)` calls return
`None` on either transport. Compose dependent Tensor operations in one Library
method. A later call can accept a detached value such as the number returned by
`handle.value()`. A projected collection remains a live result of the original call.
Embedded projection of a Class or instance, including one nested in a Map or
Tuple, raises an error with code `not_implemented`.

The native HTTP client decodes JSON as it arrives. A top-level BTree, Table, or
Tensor result exposes its `schema` before consuming the full body. Opening an
iterator transfers the body for one pass. Request collections inside a Map or
Tuple separately.
`Host(timeout=...)` sets one deadline for sending, decoding, and iteration.
`max_materialization_bytes` independently bounds the JSON bytes consumed and the
Python materialization for each response value or projected collection item.

Iteration yields BTree elements, Table primary-key tuples, dense Tensor
first-axis slices, or sparse Tensor coordinate prefixes. Table and sparse Tensor
provide `keys()`, `items()`, and `values()`. Table values are full rows. Sparse
Tensor values are dense blocks with zero-filled gaps. A rank-one dense Tensor
yields numbers. Use `iter_elements()` to read a rank-zero Tensor or stream
elements individually. `Tensor.dense` and `Tensor.sparse` describe construction
and expose the declared metadata immediately. Pass them as arguments or use
them in an authored method, then iterate the Tensor returned by the host.
An embedded result or a dense block yielded by iteration can open another iterator.

Iteration releases resources on exhaustion or drop. Embedded reads stop at
transaction expiry. The host releases idle results and partially consumed
iterators at cutoff or shutdown, even when Python still holds references.
You can leave a loop early without explicitly closing its iterator.

Collection streams stay lazy; convenience APIs must not turn an unknown-length
result into an eager list or hidden prefetch queue.

The host owns the request deadline and capacity permits. Cancellation, decoding
failure, or materialization failure releases local guards but never causes the
client to select a transaction outcome.

## Related documents

- [Autograph contract](DESIGN_AUTOGRAPH.md)
- [Python contributor rules](AGENTS.md)
