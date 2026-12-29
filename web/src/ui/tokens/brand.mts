import type { FocusRing, Theme, ThemeName } from "./themes.mts";

type Hex = `#${string}`;

/**
 * Everything an application supplies to get a full set of themes.
 *
 * The web client is not tied to one application: each app passes its own `Brand`
 * to `createThemes` and `createTextStyles`. `defaultBrand` is a neutral starting
 * point, and an application's own brand is one example of a `Brand`.
 */
export interface Brand {
  readonly colors: {
    /** Identity colour, used for the focus ring. Needs 3:1 on every surface. */
    readonly primary: Hex;
    /**
     * Filled-action backgrounds. White text is placed on all three in the light
     * and dark themes, so each needs 4.5:1 against white. The high-contrast theme
     * uses `accent.highlight` for actions instead.
     */
    readonly action: {
      readonly base: Hex;
      readonly hover: Hex;
      readonly pressed: Hex;
    };
    /** Link text colours. */
    readonly link: {
      /** Link on the light theme's surfaces. */
      readonly onLight: Hex;
      readonly onLightHover: Hex;
      /** Link on the dark and high-contrast themes. Hover there is white. */
      readonly onDark: Hex;
    };
    /**
     * Accent surfaces. `strong` and `deep` carry white text, `highlight` carries
     * black text. `highlight` is also the high-contrast action background.
     */
    readonly accent: {
      readonly strong: Hex;
      readonly highlight: Hex;
      readonly deep: Hex;
    };
    /** Light-to-dark neutral ramp. Black and white are constants of the builder. */
    readonly neutral: {
      /** Raised surface (light); inverse surface (dark). */
      readonly grey050: Hex;
      /** Sunken surface and subtle border (light); secondary text (dark). */
      readonly grey100: Hex;
      /** Muted text (dark). */
      readonly grey400: Hex;
      /** Muted text and strong border (light); subtle border (dark). */
      readonly grey600: Hex;
      /** Inverse surface (light); page surface (dark). */
      readonly grey900: Hex;
      /** Secondary text (light); raised surface (dark). */
      readonly slate: Hex;
    };
  };
  readonly fonts: {
    /** CSS `font-family` value for body and UI text. */
    readonly body: string;
    /** CSS `font-family` value for display headings. */
    readonly display: string;
  };
}

const BLACK: Hex = "#000000";
const WHITE: Hex = "#ffffff";

function focusRing(brand: Brand, width: number): FocusRing {
  return { color: brand.colors.primary, width, offset: 2, style: "solid" };
}

/**
 * Builds the light, dark and high-contrast themes from a brand.
 *
 * Roles are assigned here, once, so every brand gets the same semantic structure.
 * The dark and high-contrast themes are PROPOSALS that derive from the brand and
 * need design review. Whether a brand's colours meet WCAG AA in each theme is
 * checked by `tests/ui_tokens_contrast.unit.test.mjs`.
 */
export function createThemes(brand: Brand): Record<ThemeName, Theme> {
  const { action, accent, link, neutral } = brand.colors;
  const accents = {
    strong: { background: accent.strong, text: WHITE },
    highlight: { background: accent.highlight, text: BLACK },
    deep: { background: accent.deep, text: WHITE },
  } as const;
  const filledAction = {
    background: action.base,
    text: WHITE,
    hover: action.hover,
    pressed: action.pressed,
  } as const;

  const light = {
    name: "light",
    colorScheme: "light",
    color: {
      background: {
        page: WHITE,
        raised: neutral.grey050,
        sunken: neutral.grey100,
        inverse: neutral.grey900,
      },
      text: {
        primary: BLACK,
        secondary: neutral.slate,
        muted: neutral.grey600,
        inverse: WHITE,
        link: link.onLight,
        linkHover: link.onLightHover,
      },
      border: { subtle: neutral.grey100, strong: neutral.grey600 },
      action: filledAction,
      accent: accents,
    },
    focusRing: focusRing(brand, 2),
  } as const satisfies Theme;

  const dark = {
    name: "dark",
    colorScheme: "dark",
    color: {
      background: {
        page: neutral.grey900,
        raised: neutral.slate,
        sunken: BLACK,
        inverse: neutral.grey050,
      },
      text: {
        primary: WHITE,
        secondary: neutral.grey100,
        muted: neutral.grey400,
        inverse: BLACK,
        link: link.onDark,
        linkHover: WHITE,
      },
      border: { subtle: neutral.grey600, strong: neutral.grey100 },
      action: filledAction,
      accent: accents,
    },
    focusRing: focusRing(brand, 2),
  } as const satisfies Theme;

  // Pure black and white surfaces, white borders instead of tonal separation, a
  // thicker focus ring, and the highlight accent as the primary action.
  const highContrast = {
    name: "high-contrast",
    colorScheme: "dark",
    color: {
      background: { page: BLACK, raised: BLACK, sunken: BLACK, inverse: WHITE },
      text: {
        primary: WHITE,
        secondary: WHITE,
        muted: neutral.grey100,
        inverse: BLACK,
        link: link.onDark,
        linkHover: WHITE,
      },
      border: { subtle: WHITE, strong: WHITE },
      action: {
        background: accent.highlight,
        text: BLACK,
        hover: WHITE,
        pressed: neutral.grey100,
      },
      accent: accents,
    },
    focusRing: focusRing(brand, 3),
  } as const satisfies Theme;

  return { light, dark, "high-contrast": highContrast };
}
