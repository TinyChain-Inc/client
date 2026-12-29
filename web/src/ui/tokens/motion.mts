/**
 * Motion tokens. Durations are in ms.
 */
export const motion = {
  duration: {
    instant: 0,
    base: 400,
    slow: 600,
  },
  easing: "ease-in-out",
} as const;

/**
 * Applied when the user prefers reduced motion: nothing animates, but state
 * changes still happen. Consumers pick this object instead of `motion`.
 */
export const reducedMotion = {
  duration: {
    instant: 0,
    base: 0,
    slow: 0,
  },
  easing: "linear",
} as const;

export type MotionDurationToken = keyof typeof motion.duration;
