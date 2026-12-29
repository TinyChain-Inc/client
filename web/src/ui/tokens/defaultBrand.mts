import type { Brand } from "./brand.mts";

const systemSans =
  'system-ui, -apple-system, "Segoe UI", Roboto, "Helvetica Neue", Arial, sans-serif';

/**
 * Neutral default brand: blue accents on a grey ramp, with system fonts only (no
 * font files to load). Applications pass their own `Brand` to `createThemes` and
 * `createTextStyles` instead of using this one.
 *
 * Whether these values meet WCAG AA in each theme is checked by
 * `tests/ui_tokens_contrast.unit.test.mjs`.
 */
export const defaultBrand = {
  colors: {
    primary: "#3470ea",
    action: { base: "#1d4ed8", hover: "#1e40af", pressed: "#1e3a8a" },
    link: { onLight: "#1d4ed8", onLightHover: "#1e3a8a", onDark: "#93c5fd" },
    accent: { strong: "#b42318", highlight: "#fbbf24", deep: "#312e81" },
    neutral: {
      grey050: "#f8f9fa",
      grey100: "#e5e7eb",
      grey400: "#b0b5bd",
      grey600: "#5f6670",
      grey900: "#1f2430",
      slate: "#232932",
    },
  },
  fonts: { body: systemSans, display: systemSans },
} as const satisfies Brand;
