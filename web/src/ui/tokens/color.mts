/**
 * Internal brand palette.
 *
 * Only `themes.mts` should import this module. Components consume the semantic
 * theme tokens (`Theme["color"]`), never these raw values, so a theme can change
 * a role without touching components.
 *
 * Source: the brand colours of the live tinychain.net stylesheet, normalised
 * (one teal, no Bootstrap defaults, no legacy template colours).
 */

type Hex = `#${string}`;

/** Brand colours taken from the live site. */
export const brand = {
  teal: "#00928e",
  maroon: "#a72145",
  yellow: "#ffc832",
  indigo: "#2e2459",
} as const satisfies Record<string, Hex>;

/** Neutrals taken from the live site's section backgrounds and footer. */
export const neutral = {
  black: "#000000",
  white: "#ffffff",
  /** FAQ section background. */
  grey050: "#f7f7f7",
  /** Contact section background. */
  grey100: "#e6e6e6",
  /** "Build with TinyChain" section background. */
  grey600: "#6a6b6d",
  /** "Get involved" section background. */
  grey900: "#2b2b2b",
  /** Footer background. */
  slate: "#2a3439",
} as const satisfies Record<string, Hex>;

/**
 * PROPOSAL: shades derived from the brand colours (muted text on dark surfaces,
 * and a darker teal for filled actions in every theme that uses teal). They do
 * not exist on the live site and need design review before they are treated as
 * brand colours.
 */
export const derived = {
  /** `neutral.grey600` mixed 50% with white; muted text on dark surfaces. */
  grey400: "#b4b5b6",
  /**
   * `brand.teal` mixed 20% with black: a darker teal for filled actions, so white
   * text on it meets WCAG AA (5.54:1). White on `brand.teal` itself is 3.82:1.
   */
  tealAction: "#007572",
  /** `brand.teal` mixed 30% with black; hover on teal actions (6.82:1 with white). */
  tealActionHover: "#006663",
  /** `brand.teal` mixed 40% with black; pressed teal actions (8.31:1 with white). */
  tealActionPressed: "#005855",
} as const satisfies Record<string, Hex>;
