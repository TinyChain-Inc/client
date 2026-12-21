/** Spacing scale in px: 4 / 8 / 16 / 24 / 32 / 48 / 80. */
export const spacing = {
  1: 4,
  2: 8,
  3: 16,
  4: 24,
  5: 32,
  6: 48,
  /** Vertical padding of a page section on the live site. */
  7: 80,
} as const;

export type SpacingToken = keyof typeof spacing;
