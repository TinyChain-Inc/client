## Native Python core and optional local host

This crate builds `tinychain_local` (distributed as `tinychain-local`), required
by the Python client. The default feature set includes native Python conversion
and the outbound HTTP transport from `tc-server`. A build with
`--no-default-features` provides native authoring support, including scalar
operations and detached Tensor literals.

Build with `--features local-host` to include `KernelHandle` and native State
execution. `KernelHandle.request` lowers Python arguments and returns a native
result handle or `None` for an operation with no result.
Collection constructors use the admitted allocation context and depth allowance.
The synchronous PyO3 boundary uses one shared wait bridge, releases the GIL,
and rejects active Tokio re-entry.
The HTTP adapter uses that bridge to drive upload encoding and row decoding.
Hyper pulls encoded chunks from a bounded channel. Both request adapters lower
Python literals to native values under the admitted byte budget. Ordinary
Python bytes represent TinyChain Bytes. The HTTP adapter sends a byte body
verbatim for `application/wasm`. Response decoding delegates
State structure to `tc-state` and collection payloads to `tc-collection`.

Native lowering has a per-operation budget and enforces the owning Rust depth
limits. Python wrappers provide their underlying forms and typed operands.
HTTP uses the shared Rust codecs for wire encoding and decoding. Both adapters
lower application installations into the same native definition and apply the
scalar depth limit to the definition body.

Today, `tinychain-local` depends on the TinyChain runtime crate via a workspace-relative
path, so building the extension assumes this repo is vendored into a runtime checkout.

See [`ROADMAP.md`](ROADMAP.md) for planned
Rust client milestones.

If you are developing without that parent checkout, you will need to either:

- check out the TinyChain runtime repository so the relative dependency paths in
  `Cargo.toml` resolve, or
- temporarily adjust the dependency paths in `Cargo.toml` to match your local
  layout.

## Embedded lifecycle

Use `KernelHandle` as a context manager, or call its idempotent `shutdown()` before
releasing the runtime or reopening storage. Cloned handles share shutdown state.
Shutdown revokes idle handles and cursors, drains active work, then joins active
finalization.

HTTP and Python share the kernel's execution path for admission, input
construction, execution, and the transaction decision. Python accepts ordinary
inputs with an absent or JSON content type. Only a Library installation can
upload raw WASM. Ordinary map keys must be valid identifiers in both transports.
A missing body and an explicit null are distinct. The Python HTTP client
checks that the requested response would negotiate JSON before sending a request.

For owning PUT/POST/DELETE requests the host commits successful execution and
rolls back execution errors, timeouts, and cancellation. Rollback has its own
bounded deadline. Failure to roll back terminates the host. Input conversion
and response projection never select a decision. Application mutations of
persistent collections go through the owning Chain. Returned collection views
are read-only, including full reads and identity transforms.

Python projects native State directly. Shared policy errors become structured
Python exceptions. HTTP uses the State codec, including the canonical collection
encoders for detached uploads. Native inputs and `StateHandle.value()` obey
finite byte limits. The adapter checks the deadline around synchronous conversion
because Tokio cannot preempt it.

Idle result handles release request capacity at handoff. Each conversion or
cursor acquires capacity with the GIL released. Aliases share the first
projection outcome and the original request deadline. A rejected iteration mode
can be retried under that same deadline. The host releases a payload at that
deadline if its first projection has failed or has yet to succeed. After a
successful projection, later reads are bounded by fixed transaction expiry.
A cursor holds one snapshot and its admission through consumption, drop, or
revocation. The host revokes parked
cursors at their projection deadline, even when transaction cleanup is delayed.
Shutdown revokes idle results and cursors.
Active conversions and polls retain their capabilities until they return.
Revoked iterators report a structured error once, then end.

Synchronous adapter calls release the GIL and drive the existing Tokio runtime
directly. Calls from an active Tokio runtime are rejected. Only the kernel owns
the execution task that finishes cancellation rollback.

### Application panic policy

Ordinary I/O and execution errors reject an operation; their context determines
whether recovery is required. Poisoned cache bookkeeping is an invariant failure,
not permission to continue using the cache. Supported server and Python application
builds use `panic = "abort"` in development and release. A Rust panic, including one
in a detached task, aborts the process without graceful shutdown, rollback, or
running destructors. Chain recovery handles restart. Structured Python exceptions
and WASM guest errors remain ordinary errors.

Rust embedders must set this policy at their application/workspace root: dependency
profiles do not control the final application. The server executable and Python
module reject unwinding builds before creating host resources. Cargo's ordinary
test harness uses unwinding, so unit tests cannot certify the application policy;
see [Cargo's panic profile documentation](https://doc.rust-lang.org/cargo/reference/profiles.html#panic).
