import { brand, derived, neutral } from "./color.mts";

/**
 * Semantic colour themes.
 *
 * Components read roles from a `Theme` (for example `theme.color.text.primary`),
 * never raw palette values. The `light` theme follows the live tinychain.net
 * brand. The `dark` and `high-contrast` themes are PROPOSALS derived from that
 * brand and need design review before they ship.
 */

export type ThemeName = "light" | "dark" | "high-contrast";

interface SurfaceRole {
  readonly background: string;
  readonly text: string;
}

export interface FocusRing {
  readonly color: string;
  readonly width: number;
  readonly offset: number;
  readonly style: "solid";
}

export interface Theme {
  readonly name: ThemeName;
  readonly colorScheme: "light" | "dark";
  readonly color: {
    readonly background: {
      readonly page: string;
      readonly raised: string;
      readonly sunken: string;
      /** Surface that flips against the theme (dark band on light, light on dark). */
      readonly inverse: string;
    };
    readonly text: {
      readonly primary: string;
      readonly secondary: string;
      /**
       * De-emphasised text. Use on `page` and `raised` surfaces only; on `sunken`
       * surfaces use `secondary` (muted text on light `sunken` is below 4.5:1).
       */
      readonly muted: string;
      /** Text on `background.inverse`. */
      readonly inverse: string;
      readonly link: string;
      readonly linkHover: string;
    };
    readonly border: {
      readonly subtle: string;
      readonly strong: string;
    };
    /** Primary call-to-action (the teal button). */
    readonly action: SurfaceRole & {
      readonly hover: string;
      readonly pressed: string;
    };
    readonly accent: {
      readonly strong: SurfaceRole;
      readonly highlight: SurfaceRole;
      readonly deep: SurfaceRole;
    };
  };
  readonly focusRing: FocusRing;
}

/**
 * Live site brand. `brand.teal` stays the brand colour (focus ring, accents), but
 * filled actions use the PROPOSED darker `derived.tealAction`, because white text
 * on `brand.teal` is only 3.82:1.
 */
export const light = {
  name: "light",
  colorScheme: "light",
  color: {
    background: {
      page: neutral.white,
      raised: neutral.grey050,
      sunken: neutral.grey100,
      inverse: neutral.grey900,
    },
    text: {
      primary: neutral.black,
      secondary: neutral.slate,
      muted: neutral.grey600,
      inverse: neutral.white,
      link: brand.maroon,
      linkHover: brand.indigo,
    },
    border: {
      subtle: neutral.grey100,
      strong: neutral.grey600,
    },
    action: {
      background: derived.tealAction,
      text: neutral.white,
      hover: derived.tealActionHover,
      pressed: derived.tealActionPressed,
    },
    accent: {
      strong: { background: brand.maroon, text: neutral.white },
      highlight: { background: brand.yellow, text: neutral.black },
      deep: { background: brand.indigo, text: neutral.white },
    },
  },
  focusRing: { color: brand.teal, width: 2, offset: 2, style: "solid" },
} as const satisfies Theme;

/** PROPOSAL: dark theme built from the live site's dark section colours. */
export const dark = {
  name: "dark",
  colorScheme: "dark",
  color: {
    background: {
      page: neutral.grey900,
      raised: neutral.slate,
      sunken: neutral.black,
      inverse: neutral.grey050,
    },
    text: {
      primary: neutral.white,
      secondary: neutral.grey100,
      muted: derived.grey400,
      inverse: neutral.black,
      link: brand.yellow,
      linkHover: neutral.white,
    },
    border: {
      subtle: neutral.grey600,
      strong: neutral.grey100,
    },
    action: {
      background: derived.tealAction,
      text: neutral.white,
      hover: derived.tealActionHover,
      pressed: derived.tealActionPressed,
    },
    accent: {
      strong: { background: brand.maroon, text: neutral.white },
      highlight: { background: brand.yellow, text: neutral.black },
      deep: { background: brand.indigo, text: neutral.white },
    },
  },
  focusRing: { color: brand.teal, width: 2, offset: 2, style: "solid" },
} as const satisfies Theme;

/**
 * PROPOSAL: high-contrast theme. Pure black and white surfaces, strong white
 * borders instead of tonal separation, and a thicker focus ring. The primary
 * action uses brand yellow with black text for the highest contrast.
 */
export const highContrast = {
  name: "high-contrast",
  colorScheme: "dark",
  color: {
    background: {
      page: neutral.black,
      raised: neutral.black,
      sunken: neutral.black,
      inverse: neutral.white,
    },
    text: {
      primary: neutral.white,
      secondary: neutral.white,
      muted: neutral.grey100,
      inverse: neutral.black,
      link: brand.yellow,
      linkHover: neutral.white,
    },
    border: {
      subtle: neutral.white,
      strong: neutral.white,
    },
    action: {
      background: brand.yellow,
      text: neutral.black,
      hover: neutral.white,
      pressed: neutral.grey100,
    },
    accent: {
      strong: { background: brand.maroon, text: neutral.white },
      highlight: { background: brand.yellow, text: neutral.black },
      deep: { background: brand.indigo, text: neutral.white },
    },
  },
  focusRing: { color: brand.teal, width: 3, offset: 2, style: "solid" },
} as const satisfies Theme;

export const themes = {
  light,
  dark,
  "high-contrast": highContrast,
} as const satisfies Record<ThemeName, Theme>;

/** Outline style props for a visible focus ring, for `:focus-visible` styling. */
export interface FocusRingStyle {
  readonly outlineColor: string;
  readonly outlineStyle: "solid";
  readonly outlineWidth: number;
  readonly outlineOffset: number;
}

export function focusRingStyle(theme: Theme): FocusRingStyle {
  const { color, style, width, offset } = theme.focusRing;
  return {
    outlineColor: color,
    outlineStyle: style,
    outlineWidth: width,
    outlineOffset: offset,
  };
}
