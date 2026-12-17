# Autograph Lowering Contract

Autograph is a client-side source transform for decorated Library methods. It
turns a deliberately small Python subset into the same `Scalar`, `TCRef`,
`OpRef`, and `OpDef` forms used by explicit-context authoring. It is not a new
IR or a host-side Python runtime.

## Selection

A declaration with only `self` runs once in a lexical context. Its result can
be a literal member or a symbolic route. A parameterized route whose parameters
include `cxt`, `ctx`, or `txn` uses explicit context authoring. Other
parameterized routes use Autograph. Both authoring modes emit canonical IR.
Decorated calls remain symbolic in either authoring mode, including calls
with literal arguments inside an eager backend scope.

A runtime `Ref` or request `OpRef` returned by either path is lowered to the
canonical IR reference inside the route's `OpDef`; request metadata is never an
installed Library member. Return annotations type the bound Python call only.
A returned mapping is one map value, while explicit `Context` bindings define
the operation's lexical providers.

Autograph obtains the function source, creates a fresh local `Context`, and
rewrites supported local bindings into that context. It does not inspect or
mutate process-global state.

## Supported statements

The implemented subset includes:

- simple name assignment, flat tuple and list unpacking, and augmented assignment;
- single-target Tensor subscript assignment in straight-line routes;
- `return`;
- expression-oriented `if`/`elif` forms;
- bounded `while` lowering to `tc.state.while_loop`;
- `for` lowering to `tc.state.for_each`; and
- `pass` where it does not introduce an ambiguous value.

Autograph lowers control flow to ordinary `TCRef` variants. Each branch must
define the names used after the conditional or inherit them from its enclosing
scope. Conditional expressions (`x if flag else y`) use the same lazy branches.
Python truth testing of symbolic values is invalid. Autograph rejects `and`,
`or`, `not`, chained comparisons, identity tests, and membership tests.

Assignments are local to the transformed route. `global`, `nonlocal`, async
control flow, exception handling, arbitrary expression statements, unsupported
mutation targets, and access to undeclared globals are rejected with a typed
Autograph error.

The destination determines how many elements to unpack. In a Library method
with a parameter annotated `matrix: tc.Tensor`, `rows, cols = matrix.shape`
reads the input shape at runtime and requires exactly two dimensions. Use
`matrix.shape[0]` to read one dimension independently of the remaining shape.
Unpacking targets contain distinct names. Starred and nested targets are
unsupported.

In a parameterized Autograph route, `tensor[bounds] = value` emits the same
keyed PUT as `tensor[bounds].write(value)`. The Tensor may be a Service member
or a Tensor expression. The host decides whether the receiver is writable.
Indexed stores in control flow, augmented indexed assignment, and multiple
mutation targets are unsupported. Explicit-context routes use `.write(value)`.

## Names and expressions

Parameters, reserved compiler names, and generated bindings occupy one checked
namespace. Collisions and reads before binding fail deterministically. Calls and
attribute access are accepted only when they resolve through the supported
TinyChain symbolic vocabulary; arbitrary Python modules or runtime side effects
are not captured.

Python local reassignment is lowered to deterministic, unique SSA-style
providers before IR emission. It never rebinds or repoints a `Context` name.
Nested graph callbacks may capture enclosing providers but may not shadow them;
the emitted `OpDef` is validated against the canonical lexical-scope contract.

Tuple indexing and iteration use the declared element type. Map iteration
binds string keys. A BTree with a known schema binds its single column's
value or a tuple of columns. An unknown schema leaves the key symbolic.
Table keys are always tuples. Compatible type hints survive assignment,
concatenation, and conditional branches. Type hints do not coerce an input
at runtime.

Control result typing retains the control reference inside its result wrapper;
inferred shapes never replace execution with a literal. Chained operations bind
the control's result in the lexical Context. Generated Context names share one
counter across the authoring tree, including bindings added after nested
operations are built.

The transform preserves annotations, defaults, documentation, and source
location where practical. Error messages identify the unsupported construct but
must not depend on runtime-global state.

## Ordering

Autograph emits statement dependencies in source order. Each executed statement
finishes before the next statement in its block, even when its result is unused.
This applies to implicit returns, the selected branch, and each loop callback.
Repeated references to a bound result share its provider. A collection read
still returns a view. The host executor schedules the resulting graph.
Explicit-context authors express ordering directly with `tc.after`.

A `while` loop carries state between graph closures. A `for` loop emits
`TCRef::ForEach` with its item name and body `OpDef`. The host executes the body
sequentially over Tuple elements, Map keys, BTree elements, or Table primary
key tuples. BTree and Table views preserve their order and limits. The body can
read the source and write other collections. A conflicting source write fails
even through another reference to the same collection. Both loop forms share
the request deadline and execution budget. Iterate a resolved Tensor in
Python. Tensor iteration inside a graph is unsupported.

## Extension rule

Extend Autograph only when a Python construct has one deterministic lowering to
existing shared IR. Add the lowering and its accept/reject tests together. A
construct requiring SSA variants, a new graph language, host-side Python, or
implicit side-effect policy remains unsupported until the shared IR contract
defines it.

The implementation in `tinychain/_autograph.py` and focused
`py/tests/test_autograph_*.py` tests are authoritative for the precise accepted
syntax. Proposed compiler architectures and unimplemented nested-control-flow
schemes belong in the roadmap, not this contract.
