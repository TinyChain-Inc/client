import assert from "node:assert/strict";
import path from "node:path";
import test from "node:test";
import { fileURLToPath } from "node:url";
import { build } from "esbuild";

const testsDir = path.dirname(fileURLToPath(import.meta.url));
const tokensEntry = path.resolve(testsDir, "..", "src", "ui", "tokens", "index.mts");

// Text pairs must meet WCAG 2.x AA (4.5:1); the focus ring is a non-text
// indicator and must meet 3:1 against every surface it can appear on.
const AA_TEXT = 4.5;
const AA_NON_TEXT = 3;

// `text.muted` is for page and raised surfaces only; on sunken surfaces the
// contract is to use `text.secondary` (see the `Theme` type).
const MUTED_SURFACES = ["page", "raised"];

const SURFACES = ["page", "raised", "sunken", "inverse"];

async function loadTokens() {
  const result = await build({
    entryPoints: [tokensEntry],
    bundle: true,
    format: "esm",
    platform: "node",
    write: false,
    logLevel: "silent",
  });
  const source = result.outputFiles[0].text;
  return import(`data:text/javascript;base64,${Buffer.from(source).toString("base64")}`);
}

function channel(value) {
  const c = value / 255;
  return c <= 0.03928 ? c / 12.92 : ((c + 0.055) / 1.055) ** 2.4;
}

function luminance(hex) {
  assert.match(hex, /^#[0-9a-f]{6}$/i, `expected a 6-digit hex colour, got ${hex}`);
  const n = Number.parseInt(hex.slice(1), 16);
  return 0.2126 * channel(n >> 16) + 0.7152 * channel((n >> 8) & 255) + 0.0722 * channel(n & 255);
}

function contrast(a, b) {
  const [lighter, darker] = [luminance(a), luminance(b)].sort((x, y) => y - x);
  return (lighter + 0.05) / (darker + 0.05);
}

function checksFor(theme) {
  const { color, focusRing } = theme;
  const checks = [];
  const text = (label, fg, bg) => checks.push({ label, fg, bg, min: AA_TEXT });

  for (const surface of ["page", "raised", "sunken"]) {
    for (const role of ["primary", "secondary", "muted", "link", "linkHover"]) {
      if (role === "muted" && !MUTED_SURFACES.includes(surface)) {
        continue;
      }
      text(`text.${role} on background.${surface}`, color.text[role], color.background[surface]);
    }
  }
  text("text.inverse on background.inverse", color.text.inverse, color.background.inverse);

  for (const state of ["background", "hover", "pressed"]) {
    text(`action.text on action.${state}`, color.action.text, color.action[state]);
  }
  for (const [name, role] of Object.entries(color.accent)) {
    text(`accent.${name}.text on accent.${name}.background`, role.text, role.background);
  }
  for (const surface of SURFACES) {
    checks.push({
      label: `focusRing on background.${surface}`,
      fg: focusRing.color,
      bg: color.background[surface],
      min: AA_NON_TEXT,
    });
  }

  return checks;
}

test("contrast helper matches known WCAG reference values", () => {
  assert.equal(contrast("#000000", "#ffffff").toFixed(2), "21.00");
  assert.equal(contrast("#ffffff", "#ffffff").toFixed(2), "1.00");
});

test("negative control: white text on the brand teal fails AA", async () => {
  const { themes } = await loadTokens();
  const brandTeal = themes.light.focusRing.color;

  assert.equal(brandTeal, "#00928e");
  assert.ok(contrast("#ffffff", brandTeal) < AA_TEXT, "white on brand teal should fail 4.5:1");
});

for (const themeName of ["light", "dark", "high-contrast"]) {
  test(`${themeName} theme meets WCAG AA contrast`, async () => {
    const { themes } = await loadTokens();
    const checks = checksFor(themes[themeName]);
    assert.ok(checks.length > 0);

    const failures = checks
      .map((check) => ({ ...check, ratio: contrast(check.fg, check.bg) }))
      .filter((check) => check.ratio < check.min)
      .map(
        (check) =>
          `${check.label}: ${check.fg} on ${check.bg} is ${check.ratio.toFixed(2)}:1 (needs ${check.min}:1)`
      );

    assert.deepEqual(failures, []);
  });
}

test("filled actions use white text on a darker teal, not on the brand teal", async () => {
  const { themes } = await loadTokens();
  const brandTeal = themes.light.focusRing.color;

  for (const themeName of ["light", "dark"]) {
    const { action } = themes[themeName].color;
    assert.equal(action.text, "#ffffff");
    assert.notEqual(action.background, brandTeal);
    assert.ok(contrast(action.text, action.background) >= AA_TEXT);
  }
});

test("every theme keeps the teal focus ring", async () => {
  const { themes, focusRingStyle } = await loadTokens();

  for (const theme of Object.values(themes)) {
    assert.equal(theme.focusRing.color, "#00928e");
    assert.ok(theme.focusRing.width >= 2);
    assert.equal(focusRingStyle(theme).outlineColor, "#00928e");
  }
});

test("the public token index does not expose the raw palette", async () => {
  const tokens = await loadTokens();

  for (const name of ["brand", "neutral", "derived"]) {
    assert.equal(name in tokens, false, `${name} must not be exported from the index`);
  }
});
