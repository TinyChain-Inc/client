/**
 * Web client UI design tokens.
 *
 * Components import from this module only. Colours reach components as semantic
 * roles on a `Theme`, built from a `Brand` by `createThemes`. `themes` and
 * `textStyle` below are built from `defaultBrand`; an application with its own
 * brand calls `createThemes(brand)` and `createTextStyles(brand.fonts)` itself.
 */

import { createThemes } from "./brand.mts";
import { defaultBrand } from "./defaultBrand.mts";
import { createTextStyles } from "./typography.mts";

/** Bump when a token name or value changes in a way consumers can observe. */
export const tokensVersion = "0.2.0";

export const themes = createThemes(defaultBrand);
export const textStyle = createTextStyles(defaultBrand.fonts);

export { createThemes } from "./brand.mts";
export type { Brand } from "./brand.mts";
export { defaultBrand } from "./defaultBrand.mts";
export { breakpoints } from "./breakpoints.mts";
export type { BreakpointToken } from "./breakpoints.mts";
export { motion, reducedMotion } from "./motion.mts";
export type { MotionDurationToken } from "./motion.mts";
export { elevation, radius } from "./shape.mts";
export type { ElevationToken, RadiusToken } from "./shape.mts";
export { spacing } from "./spacing.mts";
export type { SpacingToken } from "./spacing.mts";
export { focusRingStyle } from "./themes.mts";
export type { FocusRing, FocusRingStyle, Theme, ThemeName } from "./themes.mts";
export { createTextStyles, fontSize, fontWeight, lineHeight } from "./typography.mts";
export type {
  FontSizeToken,
  FontWeightToken,
  LineHeightToken,
  TextStyle,
  TextStyleToken,
} from "./typography.mts";
