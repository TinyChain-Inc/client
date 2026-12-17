# TinyChain JavaScript client

`@tinychain/js` provides a fetch client for Node.js and browser bundles.
The [web example](../web/README.md) installs it from this directory and bundles
its TypeScript entrypoint. Keep the package version aligned with the host.

```js
import { createTinyChainClient } from "@tinychain/js";

const client = createTinyChainClient({ endpoint: "http://localhost:8702" });
const health = await client.get("/healthz");
```

Use `client.request({ method, path, headers, body, signal })` for other requests.
Supply ordinary JavaScript values as JSON bodies. Omit the body when no input
is required. A JSON `null` result remains `null`. A 204 response or an empty
201 response returns `undefined`.

Top-level collections retain their class key and `[schema, rows]` structure.
Consume `rows` once with `for await`. Breaking out of the loop or calling
`rows.return()` cancels the response. Request nested collections separately.

`maxMaterializationBytes` defaults to 64 MiB. It bounds an ordinary response,
a collection header, or each streamed row including its separator. It does
not cap the total size of a streamed collection.
