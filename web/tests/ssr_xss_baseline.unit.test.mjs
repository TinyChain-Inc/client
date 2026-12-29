import assert from "node:assert/strict";
import fs from "node:fs";
import path from "node:path";
import test from "node:test";
import { isDeepStrictEqual } from "node:util";
import { fileURLToPath, pathToFileURL } from "node:url";
import { load } from "cheerio";

import {
  close,
  createMockTinyChainServer,
  listen,
} from "./helpers/mockTinyChainServer.mjs";

// XSS baseline for the server-rendered document (issue #177, part of #168).
//
// Hostile values go through the live `renderDocument` from the built server
// bundle, and the resulting HTML is parsed with a real HTML parser. Every case
// is also rendered through an unescaped copy of the template: the same checks
// must fail there (or the case is declared "not distinguishing" with a reason),
// which shows the checks can fail and are not trivially true.
//
// `appHtml` and `appStyleHtml` are inserted raw by design (they are React
// output), so only benign markup is passed for them here.

const testsDir = path.dirname(fileURLToPath(import.meta.url));
const webRoot = path.resolve(testsDir, "..");
const testExportsPath = path.join(webRoot, "dist", "server", "testExports.js");

// Values of the constants in src/shared/constants.mts. They are never derived
// from input, so the test pins their values instead of injecting into them.
const ROOT_ID = "app";
const STATE_SCRIPT_ID = "tc-web-initial-state";
const WINDOW_STATE_KEY = "__TC_INITIAL_STATE__";
const MODULE_SCRIPT_SRC = "/public/client-entry.mjs";

const APP_HTML = "<main><h1>TinyChain Web Example</h1></main>";
const BASE_TITLE = "TinyChain Web Example";
// No `<`, `>`, `/`, U+2028 or U+2029 here, so escaped and unescaped JSON agree.
const BASE_STATE = {
  tinychain: {
    endpoint: "localhost:8702",
    publisher: "example-devco",
    service: "hello-web",
    version: "0.17.0",
  },
  view: { title: "Benign title", message: "hello" },
};

async function loadRenderDocument() {
  assert.ok(
    fs.existsSync(testExportsPath),
    `missing ${testExportsPath}; run "npm run build" before this test`
  );
  const { renderDocument } = await import(pathToFileURL(testExportsPath).href);
  assert.equal(typeof renderDocument, "function");
  return renderDocument;
}

// The template of `renderDocument` with escaping removed: raw title and plain
// JSON.stringify state. Kept identical otherwise (checked below), so any
// difference in the checks comes from escaping alone.
function renderUnescaped({ appHtml, appStyleHtml, initialState, title }) {
  return `<!doctype html>
<html lang="en">
  <head>
    <meta charset="utf-8" />
    <meta name="viewport" content="width=device-width, initial-scale=1" />
    <title>${title}</title>
    <style>
      :root { color-scheme: light; }
      html, body { margin: 0; padding: 0; }
      body { font-family: "Segoe UI", -apple-system, BlinkMacSystemFont, "Helvetica Neue", sans-serif; }
    </style>
    ${appStyleHtml}
  </head>
  <body>
    <div id="${ROOT_ID}">${appHtml}</div>
    <script id="${STATE_SCRIPT_ID}" type="application/json">${JSON.stringify(initialState)}</script>
    <script>
      (function () {
        const script = document.getElementById("${STATE_SCRIPT_ID}");
        window.${WINDOW_STATE_KEY} = script ? JSON.parse(script.textContent || "{}") : {};
      })();
    </script>
    <script type="module" src="${MODULE_SCRIPT_SRC}"></script>
  </body>
</html>`;
}

const EXPECTED_BOOTSTRAP =
  `(function () { const script = document.getElementById("${STATE_SCRIPT_ID}"); ` +
  `window.${WINDOW_STATE_KEY} = script ? JSON.parse(script.textContent || "{}") : {}; })();`;

const URL_ATTRIBUTES = new Set([
  "href",
  "src",
  "srcset",
  "action",
  "formaction",
  "data",
  "poster",
  "background",
  "xlink:href",
]);

// Returns a list of { check, detail } violations; an empty list means the
// document keeps `title` and `state` as data.
function inspect(html, { title, state }) {
  const violations = [];
  const fail = (check, detail) => violations.push({ check, detail });
  const $ = load(html);

  for (const tag of ["html", "head", "body", "title"]) {
    if ($(tag).length !== 1) {
      fail("document-structure", `expected one <${tag}>, found ${$(tag).length}`);
    }
  }
  if ($("div").filter((_, el) => el.attribs.id === ROOT_ID).length !== 1) {
    fail("document-structure", `expected one div#${ROOT_ID}`);
  }

  const scripts = $("script").toArray();
  if (scripts.length !== 3) {
    fail("script-elements", `expected 3 script elements, found ${scripts.length}`);
  } else {
    const [stateScript, bootstrap, moduleScript] = scripts.map((el) => $(el));
    if (
      stateScript.attr("id") !== STATE_SCRIPT_ID ||
      stateScript.attr("type") !== "application/json" ||
      stateScript.attr("src") !== undefined
    ) {
      fail("script-elements", "first script is not the application/json state script");
    }
    if (
      bootstrap.attr("src") !== undefined ||
      bootstrap.attr("type") !== undefined ||
      bootstrap.attr("id") !== undefined
    ) {
      fail("script-elements", "second script is not the plain inline bootstrap script");
    }
    if (
      moduleScript.attr("type") !== "module" ||
      moduleScript.attr("src") !== MODULE_SCRIPT_SRC ||
      moduleScript.text().trim() !== ""
    ) {
      fail("script-elements", "third script is not the empty module script");
    }
    const bootstrapText = bootstrap.text().replace(/\s+/g, " ").trim();
    if (bootstrapText !== EXPECTED_BOOTSTRAP) {
      fail("bootstrap-script", `unexpected bootstrap script text: ${bootstrapText}`);
    }
  }

  for (const el of $("*").toArray()) {
    for (const [name, value] of Object.entries(el.attribs ?? {})) {
      if (/^on/i.test(name)) {
        fail("event-handler-attribute", `<${el.name}> has ${name}="${value}"`);
      }
      const isModuleSrc =
        el.name === "script" && name === "src" && value === MODULE_SCRIPT_SRC;
      if (URL_ATTRIBUTES.has(name.toLowerCase()) && !isModuleSrc) {
        fail("url-attribute", `<${el.name}> has ${name}="${value}"`);
      }
    }
  }

  const stateScript = $("script")
    .filter((_, el) => el.attribs.id === STATE_SCRIPT_ID)
    .first();
  const stateText = stateScript.text();
  if (stateText.includes("<")) {
    fail("json-contains-lt", "state script text contains a raw '<'");
  }
  try {
    if (!isDeepStrictEqual(JSON.parse(stateText), state)) {
      fail("state-roundtrip", "state parsed from the inline JSON differs from the input");
    }
  } catch (error) {
    fail("state-roundtrip", `inline JSON does not parse: ${error.message}`);
  }

  if ($("title").text() !== title) {
    fail("title-text", `title text is ${JSON.stringify($("title").text())}`);
  }

  return violations;
}

const SCRIPT_BREAKOUT = "</script><script>window.__injected = 1</script>";

// `distinguishing: false` means the unescaped template passes the same checks
// for this input, so the case only verifies that escaping keeps the value
// intact (round-trip), not that escaping blocks an attack. `why` says why.
const CASES = [
  {
    name: "title: closing tag and script breakout",
    title: "</title><script>window.__injected = 1</script>",
    distinguishing: true,
  },
  {
    name: "title: quotes, ampersands and entity-like text",
    title: `He said "hi" & 'bye' &lt;b&gt; &amp; done`,
    distinguishing: true,
  },
  {
    name: "title: unclosed tags",
    title: "<b><i unclosed",
    distinguishing: false,
    why: "title is RCDATA, so an unescaped tag is still plain text",
  },
  {
    name: "title: attribute quote breakout text",
    title: `" onload="alert(1)`,
    distinguishing: false,
    why: "title content is text, not an attribute context",
  },
  {
    name: "title: javascript: URL text",
    title: "javascript:alert(1)",
    distinguishing: false,
    why: "title content is text, not a URL context",
  },
  {
    name: "title: lone surrogates",
    title: "high \ud800 low \udc00 end",
    distinguishing: false,
    why: "escapeHtml does not touch surrogates, so escaped and unescaped agree",
  },
  {
    name: "state: script breakout",
    state: { view: { message: SCRIPT_BREAKOUT } },
    distinguishing: true,
  },
  {
    name: "state: comment opener and script start",
    state: { view: { message: "<!--<script>" } },
    distinguishing: true,
  },
  {
    name: "state: CDATA-like text and svg handler",
    state: { view: { message: "<![CDATA[ x ]]><svg onload=alert(1)>" } },
    distinguishing: true,
  },
  {
    name: "state: nested maps and arrays with hostile keys and values",
    state: {
      "</script>": [
        "<img src=x onerror=alert(1)>",
        { "k</script><script>": ["v", { deep: SCRIPT_BREAKOUT }] },
      ],
    },
    distinguishing: true,
  },
  {
    name: "state: img tag with onerror",
    state: { view: { message: "<img src=x onerror=alert(1)>" } },
    distinguishing: true,
  },
  {
    name: "state: attribute quote breakouts",
    state: { view: { message: `" onerror="alert(1)`, other: `' onload='alert(1)` } },
    distinguishing: false,
    why: "state is inside a script element, where quotes cannot break an attribute",
  },
  {
    name: "state: javascript: URL as endpoint",
    state: { tinychain: { ...BASE_STATE.tinychain, endpoint: "javascript:alert(1)" } },
    distinguishing: false,
    why: "state is JSON text inside a script element; it is never a URL attribute",
  },
  {
    name: "state: data: URL",
    state: { view: { message: "data:text/html;base64,PHNjcmlwdD5hbGVydCgxKTwvc2NyaXB0Pg==" } },
    distinguishing: false,
    why: "state is JSON text inside a script element; it is never a URL attribute",
  },
  {
    name: "state: U+2028 and U+2029",
    state: { view: { message: "a\u2028b\u2029c" } },
    distinguishing: false,
    why: "JSON.stringify leaves them raw and JSON.parse accepts them; escaping only matters for JavaScript-literal contexts, which this document does not use",
  },
  {
    name: "state: NUL",
    state: { view: { message: "a\u0000b" } },
    distinguishing: false,
    why: "JSON.stringify already escapes NUL as \\u0000",
  },
  {
    name: "state: lone surrogates",
    state: { view: { message: "high \ud800 low \udc00 end" } },
    distinguishing: false,
    why: "JSON.stringify already escapes lone surrogates",
  },
  {
    name: "state: unclosed script tag and attribute",
    state: { view: { message: `<script`, other: `<a href="x` } },
    distinguishing: true,
  },
].map((entry) => ({
  ...entry,
  title: entry.title ?? BASE_TITLE,
  state: entry.state
    ? { ...BASE_STATE, ...entry.state, view: { ...BASE_STATE.view, ...entry.state.view } }
    : BASE_STATE,
}));

function documentInput({ title, state }) {
  return { appHtml: APP_HTML, appStyleHtml: "", initialState: state, title };
}

function describeViolations(violations) {
  return violations.map(({ check, detail }) => `${check}: ${detail}`);
}

test("the unescaped template matches renderDocument for benign input", async () => {
  const renderDocument = await loadRenderDocument();
  const input = documentInput({ title: BASE_TITLE, state: BASE_STATE });

  assert.equal(renderUnescaped(input), renderDocument(input));
});

test("positive control: benign title and state pass every check", async () => {
  const renderDocument = await loadRenderDocument();
  const input = documentInput({ title: BASE_TITLE, state: BASE_STATE });

  assert.deepEqual(
    describeViolations(inspect(renderDocument(input), { title: BASE_TITLE, state: BASE_STATE })),
    []
  );
});

test("element ids and the window key are constants, not input", async () => {
  const renderDocument = await loadRenderDocument();
  const html = renderDocument(documentInput({ title: BASE_TITLE, state: BASE_STATE }));
  const $ = load(html);

  const safeId = /^[A-Za-z][A-Za-z0-9_-]*$/;
  const safeKey = /^[A-Za-z_$][A-Za-z0-9_$]*$/;
  const rootId = $("body > div").first().attr("id");
  const stateId = $("script[type='application/json']").attr("id");
  const windowKey = /window\.([^\s=]+)\s*=/.exec($("script:not([id]):not([src])").text())?.[1];

  assert.equal(rootId, ROOT_ID);
  assert.equal(stateId, STATE_SCRIPT_ID);
  assert.equal(windowKey, WINDOW_STATE_KEY);
  assert.match(rootId, safeId);
  assert.match(stateId, safeId);
  assert.match(windowKey, safeKey);
});

for (const hostile of CASES) {
  test(`live renderDocument keeps data as data: ${hostile.name}`, async () => {
    const renderDocument = await loadRenderDocument();
    const html = renderDocument(documentInput(hostile));

    assert.deepEqual(describeViolations(inspect(html, hostile)), []);
  });

  test(`unescaped template: ${hostile.name}`, async (t) => {
    const violations = inspect(renderUnescaped(documentInput(hostile)), hostile);

    if (hostile.distinguishing) {
      assert.ok(violations.length > 0, "the same checks must fail on the unescaped template");
    } else {
      assert.deepEqual(
        describeViolations(violations),
        [],
        "case is declared not distinguishing but the unescaped template fails"
      );
      t.diagnostic(`NOT DISTINGUISHING: ${hostile.name}: ${hostile.why}`);
    }
  });
}

test("negative control: the unescaped template trips each kind of check", () => {
  const checksSeen = new Set();

  for (const hostile of CASES.filter((entry) => entry.distinguishing)) {
    for (const { check } of inspect(renderUnescaped(documentInput(hostile)), hostile)) {
      checksSeen.add(check);
    }
  }

  for (const check of ["script-elements", "json-contains-lt", "state-roundtrip", "title-text"]) {
    assert.ok(checksSeen.has(check), `no unescaped case tripped "${check}"`);
  }
});

test("mock host returns the default healthz payload unchanged", async () => {
  const server = createMockTinyChainServer();
  const port = await listen(server);

  try {
    const response = await fetch(`http://127.0.0.1:${port}/healthz`);
    assert.equal(response.status, 200);
    assert.deepEqual(await response.json(), { ok: true, service: "mock-tinychain" });
  } finally {
    await close(server);
  }
});

test("mock host returns a caller-supplied hostile healthz payload", async () => {
  const healthzPayload = {
    message: SCRIPT_BREAKOUT,
    nested: { "</script>": ["\u2028", "caf\u00e9 \ud83d\ude00"] },
  };
  const server = createMockTinyChainServer({ healthzPayload });
  const port = await listen(server);

  try {
    const response = await fetch(`http://127.0.0.1:${port}/healthz`);
    assert.equal(response.status, 200);
    assert.deepEqual(await response.json(), healthzPayload);
  } finally {
    await close(server);
  }
});
