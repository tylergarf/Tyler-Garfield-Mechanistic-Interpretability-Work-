// A bar chart of the lag profile p[lag]: the head's average attention at each distance, as computed
// in Python. Trusted lags are blue; lags that used the pooled tail are grey, so you can see where the
// habit stops being estimated per-lag.

// First we'll import the hooks we need: useEffect (draw after rendering) and useRef (canvas handle).
import { useEffect, useRef } from "react";
// The Tensor type for the inputs.
import type { Tensor } from "../api";
// Colours shared with the heatmaps.
import { BLUE_HIGH, HATCH_GREY, cssColour } from "../colours";

// Canvas width in CSS pixels (CSS scales it to the card's width).
const CHART_WIDTH = 480;
// Canvas height in CSS pixels.
const CHART_HEIGHT = 90;

// The inputs this component expects.
type Props = {
  // p[lag] for every lag.
  lagProfile: Tensor;
  // Rows behind each lag (lags with 0 rows are never used, so they aren't drawn).
  rowsPerLag: Tensor;
  // 1 = trusted, 0 = pooled tail.
  trustedLags: Tensor;
};

/**
 * Draw the lag profile as bars. Takes in Props; returns a <canvas>.
 */
export default function LagProfileChart({ lagProfile, rowsPerLag, trustedLags }: Props) {
  // Handle to the canvas element.
  const canvasRef = useRef<HTMLCanvasElement>(null);

  // Redraw whenever the data changes.
  useEffect(() => {
    // The canvas (null before it's on the page).
    const canvas = canvasRef.current;
    // Nothing to draw on yet.
    if (canvas === null) return;
    // Device pixels per CSS pixel, for sharp drawing.
    const pixelRatio = window.devicePixelRatio || 1;
    // Real pixel width.
    canvas.width = CHART_WIDTH * pixelRatio;
    // Real pixel height.
    canvas.height = CHART_HEIGHT * pixelRatio;
    // The drawing interface.
    const context = canvas.getContext("2d")!;
    // Draw in CSS pixels.
    context.setTransform(pixelRatio, 0, 0, pixelRatio, 0, 0);
    // Start from a clean canvas.
    context.clearRect(0, 0, CHART_WIDTH, CHART_HEIGHT);

    // Count the lags that actually have rows behind them (the rest are never used by the baseline).
    let numLags = 0;
    // Walk every lag.
    for (let lag = 0; lag < rowsPerLag.data.length; lag++) {
      // A lag with at least one row is drawable.
      if (rowsPerLag.data[lag] > 0) numLags = lag + 1;
    }
    // Nothing to draw for an empty profile.
    if (numLags === 0) return;

    // Find the tallest bar so the chart fills its height.
    let maxValue = 0;
    // Check every drawable lag.
    for (let lag = 0; lag < numLags; lag++) {
      // Keep the largest value.
      maxValue = Math.max(maxValue, lagProfile.data[lag]);
    }
    // Guard against an all-zero profile.
    if (maxValue === 0) maxValue = 1;

    // Leave room at the bottom for axis labels.
    const plotHeight = CHART_HEIGHT - 16;
    // Width of one bar.
    const barWidth = CHART_WIDTH / numLags;
    // Draw one bar per lag.
    for (let lag = 0; lag < numLags; lag++) {
      // Bar height in pixels.
      const barHeight = (lagProfile.data[lag] / maxValue) * plotHeight;
      // Blue for trusted lags, grey for the pooled tail.
      context.fillStyle = trustedLags.data[lag] > 0.5 ? cssColour(BLUE_HIGH) : cssColour(HATCH_GREY);
      // Bars grow up from the baseline; a minimum width of 1 pixel keeps long profiles visible.
      context.fillRect(lag * barWidth, plotHeight - barHeight, Math.max(barWidth - 0.5, 1), barHeight);
    }
    // Axis label colour.
    context.fillStyle = "#9c9c9c";
    // Small text.
    context.font = "11px sans-serif";
    // Left end label.
    context.fillText("lag 0", 0, CHART_HEIGHT - 2);
    // Right end label, right-aligned.
    context.textAlign = "right";
    // The largest drawn lag.
    context.fillText(`lag ${numLags - 1}`, CHART_WIDTH, CHART_HEIGHT - 2);
    // Reset alignment for any future drawing.
    context.textAlign = "left";
  }, [lagProfile, rowsPerLag, trustedLags]);

  // The canvas; CSS makes it fill the card's width.
  return <canvas ref={canvasRef} className="lag-chart" />;
}
