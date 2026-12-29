import type { Brand } from "../../../../src/ui/tokens/brand.mts";

/**
 * One representative example of a `Brand`: the colours and fonts of the
 * tinychain.net homepage. An application passes its own brand to
 * `createThemes` and `createTextStyles`; nothing under `web/src/ui` imports this.
 *
 * `action.*` are PROPOSED darker teals: white text on the brand teal
 * (`primary`) is only 3.82:1, so filled actions use these instead.
 */
export const exampleBrand = {
  colors: {
    primary: "#00928e",
    action: { base: "#007572", hover: "#006663", pressed: "#005855" },
    link: { onLight: "#a72145", onLightHover: "#2e2459", onDark: "#ffc832" },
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
  fonts: { body: '"Fira Sans", sans-serif', display: '"Alfa Slab One", serif' },
} as const satisfies Brand;
