import assert from "node:assert/strict";
import fs from "node:fs";
import path from "node:path";
import test from "node:test";
import { fileURLToPath, pathToFileURL } from "node:url";
import { load } from "cheerio";

import { close, createMockTinyChainServer, listen } from "./helpers/mockTinyChainServer.mjs";

// Exercises `createServer` (built bundle) against the mock TinyChain host and
// checks which fields reach the page's initial state. See issue #180.

const testsDir = path.dirname(fileURLToPath(import.meta.url));
const serverEntry = path.resolve(testsDir, "..", "dist", "server", "index.js");

const DEFAULT_CONFIG = {
  publisher: "example-devco",
  service: "hello-web",
  version: "0.17.0",
};

// The page renders exactly these eight rows (see getRows in src/shared/App.mts).
const ROW_FIELDS = {
  source: (s) => s.source,
  runtime: (s) => s.runtime,
  package: (s) => s.packageName,
  endpoint: (s) => s.endpoint,
  scope: (s) => s.scope,
  requests: (s) => String(s.requestCount),
  message: (s) => s.message,
  fetched: (s) => s.fetchedAt,
};

const STATE_KEYS = [
  "endpoint",
  "fetchedAt",
  "message",
  "packageName",
  "publisher",
  "requestCount",
  "runtime",
  "scope",
  "service",
  "source",
  "version",
];

const ENV_NAMES = [
  "TC_TINYCHAIN_HTTP_URL",
  "TC_PUBLIC_TINYCHAIN_HTTP_URL",
  "TC_PUBLIC_TINYCHAIN_PUBLISHER",
  "TC_PUBLIC_TINYCHAIN_SERVICE",
  "TC_PUBLIC_TINYCHAIN_SERVICE_VERSION",
];

let createServer;

// The built server loads `.env` (dotenv) when it is imported, so it is imported
// first and the environment is set afterwards, per request. `createServer`
// reads `process.env` when it is called.
test.before(async () => {
  assert.ok(fs.existsSync(serverEntry), `missing ${serverEntry}; run "npm run build" before this test`);
  ({ createServer } = await import(pathToFileURL(serverEntry).href));
  assert.equal(typeof createServer, "function");
});

// Serves one page from `createServer` with `env` applied (undefined deletes a
// variable) and the mock host returning `healthzPayload`. The environment is
// restored afterwards.
async function fetchPage({ healthzPayload, env = {} }) {
  const mock = createMockTinyChainServer({ healthzPayload });
  const hostPort = await listen(mock);
  const hostUrl = `http://127.0.0.1:${hostPort}`;
  const saved = Object.fromEntries(ENV_NAMES.map((name) => [name, process.env[name]]));
  const settings = { TC_TINYCHAIN_HTTP_URL: hostUrl, ...env };

  let appServer;
  try {
    for (const name of ENV_NAMES) {
      const value = name in settings ? settings[name] : undefined;
      if (value === undefined) {
        delete process.env[name];
      } else {
        process.env[name] = value;
      }
    }

    appServer = createServer().listen(0, "127.0.0.1");
    await new Promise((resolve, reject) => {
      appServer.once("listening", resolve);
      appServer.once("error", reject);
    });

    const response = await fetch(`http://127.0.0.1:${appServer.address().port}/`);
    assert.equal(response.status, 200);
    const html = await response.text();
    const $ = load(html);
    const state = JSON.parse($("#tc-web-initial-state").text());

    return { html, $, state, hostUrl };
  } finally {
    if (appServer) {
      await new Promise((resolve) => appServer.close(resolve));
    }
    await close(mock);
    for (const name of ENV_NAMES) {
      if (saved[name] === undefined) {
        delete process.env[name];
      } else {
        process.env[name] = saved[name];
      }
    }
  }
}

const SECRET = "SECRET-TOKEN-123";

test("TC_PUBLIC_TINYCHAIN_HTTP_URL is used for the page endpoint when set", async () => {
  const publicUrl = "https://public.example.test";
  const { $, state, hostUrl } = await fetchPage({ env: { TC_PUBLIC_TINYCHAIN_HTTP_URL: publicUrl } });

  assert.notEqual(publicUrl, hostUrl);
  assert.equal(state.tinychain.endpoint, publicUrl);
  assert.equal($('[data-testid="row-value-endpoint"]').text(), publicUrl);
  // The fetch still went to the internal host: the page shows its data.
  assert.equal(state.tinychain.source, "real");
  assert.equal(state.tinychain.requestCount, 1);
});

test("without a public URL the page endpoint falls back to the internal one", async () => {
  for (const publicValue of [undefined, ""]) {
    const { state, hostUrl } = await fetchPage({
      env: { TC_PUBLIC_TINYCHAIN_HTTP_URL: publicValue },
    });
    assert.equal(state.tinychain.endpoint, hostUrl, `public=${JSON.stringify(publicValue)}`);
  }
});

test("unknown host fields and a fake token never reach the HTML", async () => {
  const { html, state } = await fetchPage({
    healthzPayload: {
      ok: true,
      service: "mock-tinychain",
      server_token: SECRET,
      internal_note: "internal-note-value",
      nested: { deeper: ["deep-value-marker"] },
    },
  });

  for (const marker of [SECRET, "internal_note", "internal-note-value", "nested", "deep-value-marker"]) {
    assert.equal(html.includes(marker), false, `${marker} reached the HTML`);
  }
  assert.deepEqual(Object.keys(state.tinychain).sort(), STATE_KEYS);
});

test("host values cannot replace publisher, service, version or endpoint", async () => {
  const hostile = {
    ok: true,
    publisher: "host-publisher",
    service: "host-service",
    version: "9.9.9",
    endpoint: "http://host.example",
  };

  const defaults = await fetchPage({ healthzPayload: hostile });
  assert.equal(defaults.state.tinychain.publisher, DEFAULT_CONFIG.publisher);
  assert.equal(defaults.state.tinychain.service, DEFAULT_CONFIG.service);
  assert.equal(defaults.state.tinychain.version, DEFAULT_CONFIG.version);
  assert.equal(defaults.state.tinychain.endpoint, defaults.hostUrl);

  const configured = await fetchPage({
    healthzPayload: hostile,
    env: {
      TC_PUBLIC_TINYCHAIN_PUBLISHER: "env-publisher",
      TC_PUBLIC_TINYCHAIN_SERVICE: "env-service",
      TC_PUBLIC_TINYCHAIN_SERVICE_VERSION: "1.2.3",
    },
  });
  assert.equal(configured.state.tinychain.publisher, "env-publisher");
  assert.equal(configured.state.tinychain.service, "env-service");
  assert.equal(configured.state.tinychain.version, "1.2.3");
});

test("hostile strings from the host or the config cause no script breakout", async () => {
  const breakout = '</script><script>globalThis.__pwned = 1</script><img src=x onerror="alert(1)">';
  const benign = await fetchPage({});
  const hostile = await fetchPage({
    healthzPayload: { ok: true, service: breakout, message: breakout, note: breakout, [breakout]: breakout },
    env: {
      TC_PUBLIC_TINYCHAIN_HTTP_URL: `https://public.example.test/${breakout}`,
      TC_PUBLIC_TINYCHAIN_PUBLISHER: breakout,
      TC_PUBLIC_TINYCHAIN_SERVICE: breakout,
      TC_PUBLIC_TINYCHAIN_SERVICE_VERSION: breakout,
    },
  });

  // Same script elements as a benign page, and no injected element or handler.
  assert.equal(hostile.$("script").length, benign.$("script").length);
  assert.equal(hostile.$("img").length, 0);
  assert.equal(hostile.$("[onerror]").length, 0);

  // The inline JSON holds no raw "<" and round-trips to exactly the expected state.
  const inlineJson = hostile.$("#tc-web-initial-state").text();
  assert.equal(inlineJson.includes("<"), false);
  const { fetchedAt, ...rest } = hostile.state.tinychain;
  assert.ok(!Number.isNaN(Date.parse(fetchedAt)));
  assert.deepEqual(rest, {
    endpoint: `https://public.example.test/${breakout}`,
    publisher: breakout,
    service: breakout,
    version: breakout,
    source: "real",
    packageName: "@tinychain/js",
    runtime: "server",
    scope: "server-ssr",
    requestCount: 1,
    message: "Loaded real TinyChain package and executed request(GET /healthz).",
  });
  assert.equal(hostile.html.includes(breakout), false, "raw breakout string reached the HTML");
});

test("server HTML rows come from the same state the browser hydrates with", async () => {
  const { $, state } = await fetchPage({
    healthzPayload: { ok: true, server_token: SECRET },
    env: { TC_PUBLIC_TINYCHAIN_HTTP_URL: "https://public.example.test" },
  });

  for (const [label, read] of Object.entries(ROW_FIELDS)) {
    assert.equal($(`[data-testid="row-value-${label}"]`).text(), read(state.tinychain), label);
  }
});
