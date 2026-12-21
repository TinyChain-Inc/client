/**
 * Typography tokens.
 *
 * Fira Sans is the body and UI face. Alfa Slab One is a display face only: it
 * has a single 400 weight, so display text never requests a bolder weight (which
 * would be synthesised). Font files are not loaded by tokens; the application
 * declares `@font-face` or a `<link>` for both families.
 */

export const fontFamily = {
  body: '"Fira Sans", sans-serif',
  display: '"Alfa Slab One", serif',
} as const;

/** Font sizes in px. Normalised from the live site (25 -> 24, 46 -> 48). */
export const fontSize = {
  sm: 14,
  base: 16,
  lg: 20,
  xl: 24,
  "2xl": 32,
  "3xl": 36,
  "4xl": 48,
} as const;

export const fontWeight = {
  regular: "400",
  medium: "500",
  semibold: "600",
  extrabold: "800",
} as const;

/** Unitless line-height multipliers. Live body is 26/16 and section text 34/20. */
export const lineHeight = {
  tight: 1.2,
  body: 1.6,
  relaxed: 1.7,
} as const;

export type FontSizeToken = keyof typeof fontSize;
export type FontWeightToken = keyof typeof fontWeight;
export type LineHeightToken = keyof typeof lineHeight;

export interface TextStyle {
  readonly fontFamily: (typeof fontFamily)[keyof typeof fontFamily];
  readonly fontSize: (typeof fontSize)[FontSizeToken];
  readonly fontWeight: (typeof fontWeight)[FontWeightToken];
  readonly lineHeight: (typeof lineHeight)[LineHeightToken];
}

/** Named text roles; components pick a role instead of combining raw values. */
export const textStyle = {
  display: {
    fontFamily: fontFamily.display,
    fontSize: fontSize["4xl"],
    fontWeight: fontWeight.regular,
    lineHeight: lineHeight.tight,
  },
  heading: {
    fontFamily: fontFamily.body,
    fontSize: fontSize["3xl"],
    fontWeight: fontWeight.extrabold,
    lineHeight: lineHeight.tight,
  },
  subheading: {
    fontFamily: fontFamily.body,
    fontSize: fontSize.xl,
    fontWeight: fontWeight.semibold,
    lineHeight: lineHeight.tight,
  },
  bodyLarge: {
    fontFamily: fontFamily.body,
    fontSize: fontSize.lg,
    fontWeight: fontWeight.regular,
    lineHeight: lineHeight.relaxed,
  },
  body: {
    fontFamily: fontFamily.body,
    fontSize: fontSize.base,
    fontWeight: fontWeight.regular,
    lineHeight: lineHeight.body,
  },
  label: {
    fontFamily: fontFamily.body,
    fontSize: fontSize.sm,
    fontWeight: fontWeight.medium,
    lineHeight: lineHeight.body,
  },
} as const satisfies Record<string, TextStyle>;

export type TextStyleToken = keyof typeof textStyle;
