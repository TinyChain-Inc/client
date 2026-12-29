import assert from "node:assert/strict";
import { readFile } from "node:fs/promises";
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

const exampleEntry = path.resolve(
  testsDir,
  "..",
  "examples",
  "express-rn-ssr",
  "src",
  "ui",
  "brand.mts"
);
// Golden values for the example brand: its themes and text styles as recorded in
// the fixture. They started as the output of the first tokens commit and were
// then corrected on purpose (link colours and display font, to match the live
// homepage). Change the fixture only together with the example brand.
const goldenPath = path.join(testsDir, "fixtures", "ui-tokens-example.golden.json");

async function bundle(entry) {
  const result = await build({
    entryPoints: [entry],
    bundle: true,
    format: "esm",
    platform: "node",
    write: false,
    logLevel: "silent",
  });
  const source = result.outputFiles[0].text;
  return import(`data:text/javascript;base64,${Buffer.from(source).toString("base64")}`);
}

const loadTokens = () => bundle(tokensEntry);
const loadExampleBrand = async () => (await bundle(exampleEntry)).exampleBrand;

// Every brand is checked with the same rules; brand-specific facts are tested
// separately below, for the example brand only.
async function loadBrands() {
  const tokens = await loadTokens();
  return {
    tokens,
    brands: { default: tokens.defaultBrand, example: await loadExampleBrand() },
  };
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

const THEME_NAMES = ["light", "dark", "high-contrast"];

function failuresFor(theme) {
  return checksFor(theme)
    .map((check) => ({ ...check, ratio: contrast(check.fg, check.bg) }))
    .filter((check) => check.ratio < check.min)
    .map(
      (check) =>
        `${check.label}: ${check.fg} on ${check.bg} is ${check.ratio.toFixed(2)}:1 (needs ${check.min}:1)`
    );
}

for (const brandName of ["default", "example"]) {
  for (const themeName of THEME_NAMES) {
    test(`${brandName} brand, ${themeName} theme meets WCAG AA contrast`, async () => {
      const { tokens, brands } = await loadBrands();
      const theme = tokens.createThemes(brands[brandName])[themeName];
      assert.ok(checksFor(theme).length > 0);
      assert.deepEqual(failuresFor(theme), []);
    });
  }
}

test("negative control: a brand with low-contrast colours fails the same checks", async () => {
  const { tokens, brands } = await loadBrands();
  const poor = {
    ...brands.default,
    colors: {
      ...brands.default.colors,
      primary: "#f0f0f0",
      action: { base: "#7aa2f7", hover: "#7aa2f7", pressed: "#7aa2f7" },
      link: { onLight: "#aaaaaa", onLightHover: "#aaaaaa", onDark: "#555555" },
    },
  };
  const themes = tokens.createThemes(poor);

  for (const themeName of THEME_NAMES) {
    assert.ok(failuresFor(themes[themeName]).length > 0, `${themeName} should fail`);
  }
});

test("every theme of every brand has a focus ring of at least 2px in the brand primary", async () => {
  const { tokens, brands } = await loadBrands();

  for (const brand of Object.values(brands)) {
    for (const theme of Object.values(tokens.createThemes(brand))) {
      assert.equal(theme.focusRing.color, brand.colors.primary);
      assert.ok(theme.focusRing.width >= 2);
      assert.equal(tokens.focusRingStyle(theme).outlineColor, brand.colors.primary);
    }
  }
});

test("text styles take their font families from the brand", async () => {
  const { tokens, brands } = await loadBrands();

  for (const brand of Object.values(brands)) {
    const styles = tokens.createTextStyles(brand.fonts);
    assert.equal(styles.display.fontFamily, brand.fonts.display);
    for (const role of ["heading", "subheading", "bodyLarge", "body", "label"]) {
      assert.equal(styles[role].fontFamily, brand.fonts.body, role);
    }
  }
});

test("the default brand has no example-brand colours, names or fonts", async () => {
  const { brands } = await loadBrands();
  const defaultText = JSON.stringify(brands.default).toLowerCase();
  const exampleHexes = JSON.stringify(brands.example).match(/#[0-9a-f]{6}/gi);

  assert.ok(exampleHexes.length > 0);
  for (const hex of exampleHexes) {
    assert.equal(defaultText.includes(hex.toLowerCase()), false, `default brand reuses ${hex}`);
  }
  for (const word of ["tinychain", "fira", "alfa"]) {
    assert.equal(defaultText.includes(word), false, `default brand mentions ${word}`);
  }
});

test("the public token index does not expose a raw palette", async () => {
  const tokens = await loadTokens();

  for (const name of ["brand", "neutral", "derived"]) {
    assert.equal(name in tokens, false, `${name} must not be exported from the index`);
  }
  assert.equal(typeof tokens.createThemes, "function");
  assert.ok(tokens.defaultBrand);
});

// --- Example brand only: facts that belong to this brand, not to every brand. ---

test("example brand: white text on the brand teal fails AA (negative control)", async () => {
  const exampleBrand = await loadExampleBrand();

  assert.equal(exampleBrand.colors.primary, "#00928e");
  assert.ok(contrast("#ffffff", exampleBrand.colors.primary) < AA_TEXT);
});

test("example brand: filled actions use white text on a darker teal, not on the brand teal", async () => {
  const { tokens, brands } = await loadBrands();
  const themes = tokens.createThemes(brands.example);

  for (const themeName of ["light", "dark"]) {
    const { action } = themes[themeName].color;
    assert.equal(action.text, "#ffffff");
    assert.notEqual(action.background, brands.example.colors.primary);
    assert.ok(contrast(action.text, action.background) >= AA_TEXT);
  }
});

test("example brand: themes and text styles match the recorded golden values", async () => {
  const { tokens, brands } = await loadBrands();
  const golden = JSON.parse(await readFile(goldenPath, "utf8"));
  const themes = tokens.createThemes(brands.example);
  const textStyle = tokens.createTextStyles(brands.example.fonts);

  assert.deepEqual(Object.keys(golden.themes).sort(), [...THEME_NAMES].sort());
  assert.deepEqual(JSON.parse(JSON.stringify(themes)), golden.themes);
  assert.deepEqual(JSON.parse(JSON.stringify(textStyle)), golden.textStyle);
});
