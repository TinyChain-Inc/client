import type { Brand } from "../../../../src/ui/tokens/brand.mts";

/**
 * One representative example of a `Brand`: the colours and fonts of the
 * tinychain.net homepage. An application passes its own brand to
 * `createThemes` and `createTextStyles`; nothing under `web/src/ui` imports this.
 *
 * `link.*` are shades of the logo blue `#2191e6` that meet WCAG AA; the
 * homepage's own link blue (`#007bff`) does not on most surfaces. The display
 * face is the body face, as on the homepage.
 *
 * `action.*` are PROPOSED darker teals: white text on the brand teal
 * (`primary`) is only 3.82:1, so filled actions use these instead.
 */
export const exampleBrand = {
  colors: {
    primary: "#00928e",
    action: { base: "#007572", hover: "#006663", pressed: "#005855" },
    link: { onLight: "#1766a1", onLightHover: "#104873", onDark: "#4da7eb" },
    accent: { strong: "#a72145", highlight: "#ffc832", deep: "#2e2459" },
    neutral: {
      grey050: "#f7f7f7",
      grey100: "#e6e6e6",
      grey400: "#b4b5b6",
      grey600: "#6a6b6d",
      grey900: "#2b2b2b",
      slate: "#2a3439",
    },
  },
  fonts: {
    body: '"Fira Sans", sans-serif',
    display: '"Fira Sans", sans-serif',
  },
} as const satisfies Brand;
