/** Minimum viewport widths in px (Bootstrap grid breakpoints, as on the live site). */
export const breakpoints = {
  xs: 0,
  sm: 576,
  md: 768,
  lg: 992,
  xl: 1200,
} as const;

export type BreakpointToken = keyof typeof breakpoints;
