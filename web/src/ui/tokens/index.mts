/**
 * TinyChain UI design tokens.
 *
 * Components import from this module only. The raw palette in `color.mts` is
 * intentionally not re-exported: use the semantic roles on a `Theme`.
 */

/** Bump when a token name or value changes in a way consumers can observe. */
export const tokensVersion = "0.1.0";

export { breakpoints } from "./breakpoints.mts";
export type { BreakpointToken } from "./breakpoints.mts";
export { motion, reducedMotion } from "./motion.mts";
export type { MotionDurationToken } from "./motion.mts";
export { elevation, radius } from "./shape.mts";
export type { ElevationToken, RadiusToken } from "./shape.mts";
export { spacing } from "./spacing.mts";
export type { SpacingToken } from "./spacing.mts";
export { focusRingStyle, themes } from "./themes.mts";
export type { FocusRing, FocusRingStyle, Theme, ThemeName } from "./themes.mts";
export { fontFamily, fontSize, fontWeight, lineHeight, textStyle } from "./typography.mts";
export type {
  FontSizeToken,
  FontWeightToken,
  LineHeightToken,
  TextStyle,
  TextStyleToken,
} from "./typography.mts";
