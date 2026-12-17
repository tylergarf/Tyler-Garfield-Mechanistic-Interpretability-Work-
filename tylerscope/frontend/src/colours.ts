// Colour helpers for the heatmap cards. These only turn numbers Python already computed into colours;
// the colour RANGES (the maximum of each scale) come from Python too.

// An RGB colour as three numbers from 0 to 255.
export type Rgb = [number, number, number];

// The darkest end of every ramp: the page's background, so "zero" fades into the card.
const RAMP_LOW: Rgb = [27, 30, 36];

// Main ramp for attention and baseline values (non-sink cells): dark to bright blue.
export const BLUE_HIGH: Rgb = [106, 169, 255];
// The sink's own ramp: dark to orange, clearly different from blue (also for common colour blindness).
export const ORANGE_HIGH: Rgb = [255, 155, 74];
// The surprise card's ramp: dark to teal, a different quantity so a different colour.
export const TEAL_HIGH: Rgb = [61, 220, 151];
// Masked future cells (k > q): a flat grey.
export const MASK_GREY: Rgb = [43, 46, 53];
// The second grey of the "excluded" hatch used for the sink column on the surprise card.
export const HATCH_GREY: Rgb = [70, 74, 84];

/**
 * Pick a colour along a ramp from RAMP_LOW to `high`.
 * Takes in a fraction t (0 = low end, 1 = high end; clipped into 0..1) and the ramp's high colour.
 * Returns the RGB colour at that fraction (straight-line blend of each channel).
 */
export function rampColour(t: number, high: Rgb): Rgb {
  // Clip t into 0..1 so out-of-range values just use the end colours.
  const clipped = Math.min(Math.max(t, 0), 1);
  // Blend each channel: low + (high - low) * t.
  const red = Math.round(RAMP_LOW[0] + (high[0] - RAMP_LOW[0]) * clipped);
  // Same for green.
  const green = Math.round(RAMP_LOW[1] + (high[1] - RAMP_LOW[1]) * clipped);
  // Same for blue.
  const blue = Math.round(RAMP_LOW[2] + (high[2] - RAMP_LOW[2]) * clipped);
  // Return the blended colour.
  return [red, green, blue];
}

/**
 * Turn an RGB colour into CSS text like "rgb(27, 30, 36)", for legends drawn with CSS.
 */
export function cssColour(colour: Rgb): string {
  // Join the three channels into CSS's rgb(...) syntax.
  return `rgb(${colour[0]}, ${colour[1]}, ${colour[2]})`;
}

/**
 * CSS gradient from the ramp's low end to its high end, for a legend bar.
 */
export function cssRamp(high: Rgb): string {
  // A left-to-right gradient between the two ends.
  return `linear-gradient(to right, ${cssColour(RAMP_LOW)}, ${cssColour(high)})`;
}
