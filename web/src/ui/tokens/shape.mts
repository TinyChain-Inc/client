/** Corner radii in px. */
export const radius = {
  none: 0,
  sm: 5,
  lg: 20,
  pill: 9999,
} as const;

/** Elevation as a CSS box-shadow. */
export const elevation = {
  none: "none",
  raised: "0 0 10px 3px rgba(0, 0, 0, 0.08)",
} as const;

export type RadiusToken = keyof typeof radius;
export type ElevationToken = keyof typeof elevation;
