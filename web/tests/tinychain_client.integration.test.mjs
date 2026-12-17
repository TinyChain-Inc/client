import assert from "node:assert/strict";
import http from "node:http";
import path from "node:path";
import test from "node:test";
import { fileURLToPath, pathToFileURL } from "node:url";

import { close, createMockTinyChainServer, listen } from "./helpers/mockTinyChainServer.mjs";

const testFile = fileURLToPath(import.meta.url);
const testsDir = path.dirname(testFile);
const webRoot = path.resolve(testsDir, "..");

async function importAdapterModule(distPath) {
  const moduleUrl = pathToFileURL(distPath).href;
  return import(moduleUrl);
}

test("TinyChain JS client calls succeed for server and browser runtime adapters", async () => {
  const serverAdapterPath = path.join(webRoot, "dist", "server", "index.js");
  const browserAdapterPath = path.join(webRoot, "dist", "client", "hydrate.mjs");

  const [serverAdapterModule, browserAdapterModule] = await Promise.all([
    importAdapterModule(serverAdapterPath),
    importAdapterModule(browserAdapterPath)
  ]);

  const createServerAdapter = serverAdapterModule.createTinyChainClientAdapter;
  const createBrowserAdapter = browserAdapterModule.createTinyChainClientAdapter;

  const mockServer = createMockTinyChainServer();
  const port = await listen(mockServer);
  const endpoint = `http://127.0.0.1:${port}`;

  try {
    const serverClient = createServerAdapter({ runtime: "server", endpoint });
    const browserClient = createBrowserAdapter({ runtime: "browser", endpoint });

    const [serverPayload, browserPayload] = await Promise.all([
      serverClient.fetchDemoData({ scope: "server-test" }),
      browserClient.fetchDemoData({ scope: "browser-test" })
    ]);

    assert.equal(serverPayload.source, "real");
    assert.equal(serverPayload.runtime, "server");
    assert.equal(serverPayload.ok, true);
    assert.equal(serverPayload.service, "mock-tinychain");

    assert.equal(browserPayload.source, "real");
    assert.equal(browserPayload.runtime, "browser");
    assert.equal(browserPayload.ok, true);
    assert.equal(browserPayload.service, "mock-tinychain");
  } finally {
    await close(mockServer);
  }
});

test("the client returns a collection before its response finishes", async () => {
  const { createTinyChainClientAdapter } = await importAdapterModule(
    path.join(webRoot, "dist", "server", "index.js")
  );

  const tag = "/state/collection/btree";
  let finished = false;
  let closed;
  const disconnected = new Promise(resolve => { closed = resolve; });
  const server = http.createServer((_request, response) => {
    response.writeHead(200, { "content-type": "application/json" });
    response.write(JSON.stringify({ [tag]: [[["key", "/state/scalar/value/string"]], []] }).slice(0, -3));
    response.write('["first"],');
    const timer = setTimeout(() => {
      finished = true;
      response.end('["last"]]]}');
    }, 1500);
    response.on("close", () => {
      clearTimeout(timer);
      closed();
    });
  });

  const port = await listen(server);
  try {
    const client = createTinyChainClientAdapter({
      runtime: "server",
      endpoint: `http://127.0.0.1:${port}`
    });

    const result = await client.fetchDemoData();
    const [schema, rows] = result[tag];
    try {
      assert.equal(schema[0][0], "key");
      assert.deepEqual(await rows.next(), { done: false, value: ["first"] });
      assert.equal(finished, false);
    } finally {
      await rows.return();
    }
    await disconnected;
    assert.equal(finished, false);
  } finally {
    await close(server);
  }
});

test("prefetched bytes count toward each collection row limit", async t => {
  const { createTinyChainClientAdapter } = await importAdapterModule(
    path.join(webRoot, "dist", "server", "index.js")
  );
  const client = createTinyChainClientAdapter({
    endpoint: "http://localhost",
    maxMaterializationBytes: 64
  });
  const tag = "/state/collection/btree";
  const rows = [["ok"], ["x".repeat(72)]];
  t.mock.method(globalThis, "fetch", async () => Response.json({ [tag]: [[], rows] }));
  const [, stream] = (await client.fetchDemoData())[tag];
  assert.deepEqual((await stream.next()).value, rows[0]);
  await assert.rejects(stream.next(), { code: "payload_too_large" });
});

test("the JSON client distinguishes an absent result from a malformed response", async t => {
  const { createTinyChainClientAdapter } = await importAdapterModule(
    path.join(webRoot, "dist", "server", "index.js")
  );
  const client = createTinyChainClientAdapter({ endpoint: "http://localhost" });
  let response = Response.json(null);
  t.mock.method(globalThis, "fetch", async () => response);
  assert.equal((await client.fetchDemoData()).value, null);

  for (const status of [201, 204]) {
    response = new Response(null, { status });
    assert.equal((await client.fetchDemoData()).value, undefined);
  }

  for (response of [
    new Response(null),
    new Response("{}", { headers: { "content-type": "text/plain" } }),
    new Response("1e309", { headers: { "content-type": "application/json" } })
  ]) {
    await assert.rejects(client.fetchDemoData(), { code: "invalid_response" });
  }
});
