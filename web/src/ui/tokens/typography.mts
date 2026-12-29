/**
 * Typography tokens.
 *
 * Font families come from the application's `Brand`; sizes, weights and line
 * heights are shared. Tokens do not load font files: an application that uses
 * web fonts declares `@font-face` or a `<link>` for them. The display face is
 * for headings only; a display family with a single weight should not be
 * requested in a bolder weight (it would be synthesised).
 */

import type { Brand } from "./brand.mts";

/** Font sizes in px. */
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

/** Unitless line-height multipliers. */
export const lineHeight = {
  tight: 1.2,
  body: 1.6,
  relaxed: 1.7,
} as const;

export type FontSizeToken = keyof typeof fontSize;
export type FontWeightToken = keyof typeof fontWeight;
export type LineHeightToken = keyof typeof lineHeight;

export interface TextStyle {
  readonly fontFamily: string;
  readonly fontSize: (typeof fontSize)[FontSizeToken];
  readonly fontWeight: (typeof fontWeight)[FontWeightToken];
  readonly lineHeight: (typeof lineHeight)[LineHeightToken];
}

/** Named text roles; components pick a role instead of combining raw values. */
export function createTextStyles(fonts: Brand["fonts"]) {
  return {
    display: {
      fontFamily: fonts.display,
      fontSize: fontSize["4xl"],
      fontWeight: fontWeight.regular,
      lineHeight: lineHeight.tight,
    },
    heading: {
      fontFamily: fonts.body,
      fontSize: fontSize["3xl"],
      fontWeight: fontWeight.extrabold,
      lineHeight: lineHeight.tight,
    },
    subheading: {
      fontFamily: fonts.body,
      fontSize: fontSize.xl,
      fontWeight: fontWeight.semibold,
      lineHeight: lineHeight.tight,
    },
    bodyLarge: {
      fontFamily: fonts.body,
      fontSize: fontSize.lg,
      fontWeight: fontWeight.regular,
      lineHeight: lineHeight.relaxed,
    },
    body: {
      fontFamily: fonts.body,
      fontSize: fontSize.base,
      fontWeight: fontWeight.regular,
      lineHeight: lineHeight.body,
    },
    label: {
      fontFamily: fonts.body,
      fontSize: fontSize.sm,
      fontWeight: fontWeight.medium,
      lineHeight: lineHeight.body,
    },
  } as const satisfies Record<string, TextStyle>;
}

export type TextStyleToken = keyof ReturnType<typeof createTextStyles>;
