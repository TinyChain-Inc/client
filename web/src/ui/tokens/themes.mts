/**
 * Semantic colour themes: the types and helpers. `createThemes` in `brand.mts`
 * builds the themes from a `Brand`.
 *
 * Components read roles from a `Theme` (for example `theme.color.text.primary`),
 * never raw palette values.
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
    /** Primary call-to-action. */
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
