// An interactive heatmap of one (S x S) map: A, B' or S. It only DRAWS numbers Python computed:
// the values, the colour-scale maximum, and the camera boxes all arrive from the backend.
//
// How it draws, in two layers:
//   1. The map itself is painted once into a hidden S x S pixel image (one pixel per cell). That's the
//      slow part, so it's only redone when the values change (useMemo).
//   2. The visible canvas scales that image up and draws the overlays on top: the selected step's row,
//      the camera boxes, and the hovered cell. Overlays redraw instantly on every mouse move.
// Plus a magnifying lens: while the mouse is over the map, a round lens follows the cursor and shows the
// area under it enlarged (LENS_ZOOM times), drawn straight from the S x S image so every cell stays crisp.

// First we'll import the React hooks we use: useEffect (draw after rendering), useMemo (cache the slow image), useRef (a handle to the canvas).
import { useEffect, useMemo, useRef, useState } from "react";
// The type of a mouse event on an element (used by the hover handler).
import type { MouseEvent } from "react";
// Next the types for the data we draw.
import type { CameraPick, Tensor } from "../api";
// Finally the colour helpers and ramps.
import { BLUE_HIGH, HATCH_GREY, MASK_GREY, ORANGE_HIGH, TEAL_HIGH, rampColour, type Rgb } from "../colours";

// Which map this heatmap shows; it decides the colour rules.
export type HeatmapKind = "attention" | "baseline" | "surprise";

// One cell of the map: query row q and key column k.
export type Cell = { q: number; k: number };

// Size of the visible canvas in CSS pixels before the browser scales it to the card's width.
const CANVAS_PX = 480;
// Colour of the camera boxes: a bright pink that stands out against blue, teal and orange.
const BOX_COLOUR = "#ff5c8a";
// Diameter of the magnifying lens in CSS pixels.
const LENS_PX = 200;
// How many times the lens enlarges the map, compared with how big the map is drawn on the page.
const LENS_ZOOM = 8;
// Gap between the cursor and the lens, so the lens never covers the spot you're pointing at.
const LENS_OFFSET_PX = 18;

// Where the mouse is over the map, in CSS pixels from the map's top-left corner, plus the map's drawn width.
type LensState = { mouseX: number; mouseY: number; mapWidth: number };

// The inputs this component expects.
type Props = {
  // The map's values: S*S numbers, row-major (value at [q, k] is data[q * S + k]).
  values: Tensor;
  // Which map it is (decides the colour rules).
  kind: HeatmapKind;
  // Python-computed maximum of the main colour scale (the sink column is excluded from it).
  colourMax: number;
  // Camera boxes to draw (an empty list draws none).
  picks: CameraPick[];
  // The row for the selected step, outlined so you can see where the step slider points.
  selectedRow: number;
  // The cell under the mouse in ANY of this prompt's cards (so all three cards highlight the same cell).
  hoverCell: Cell | null;
  // Called with the cell under the mouse, or null when the mouse leaves.
  onHover: (cell: Cell | null) => void;
};

/**
 * Paint the map into a hidden S x S canvas, one pixel per cell.
 * Takes in the values, the map kind and the colour maximum; returns the hidden canvas.
 *
 * Colour rules (from the design doc):
 *   - masked future cells (k > q): flat grey
 *   - sink column (k = 0) on the attention/baseline cards: its own orange ramp, scaled 0 to 1
 *   - sink column on the surprise card: grey hatch ("excluded"), since its surprise is 0 by construction
 *   - every other visible cell: the main ramp (blue, or teal for surprise), scaled 0 to colourMax
 */
function paintMap(values: Tensor, kind: HeatmapKind, colourMax: number): HTMLCanvasElement {
  // Number of tokens: the map is seqLen x seqLen.
  const seqLen = values.shape[0];
  // Create a canvas that never goes on the page; it just holds the pixel image.
  const hidden = document.createElement("canvas");
  // One pixel per column...
  hidden.width = seqLen;
  // ...and one per row.
  hidden.height = seqLen;
  // The 2D drawing interface. "!" tells TypeScript it can't be null (a 2D context always exists).
  const context = hidden.getContext("2d")!;
  // A blank pixel buffer: 4 numbers (red, green, blue, alpha) per pixel.
  const image = context.createImageData(seqLen, seqLen);
  // The main ramp's bright end for this card.
  const mainHigh = kind === "surprise" ? TEAL_HIGH : BLUE_HIGH;

  // Visit every cell, row by row.
  for (let q = 0; q < seqLen; q++) {
    // Visit every column in this row.
    for (let k = 0; k < seqLen; k++) {
      // The colour we'll choose for this cell.
      let colour: Rgb;
      // Future cells the model can't see.
      if (k > q) {
        // Flat grey.
        colour = MASK_GREY;
      // The sink column on the surprise card.
      } else if (k === 0 && kind === "surprise") {
        // Alternate two greys every 2 rows to make a hatch that reads as "excluded".
        colour = q % 4 < 2 ? MASK_GREY : HATCH_GREY;
      // The sink column on the attention and baseline cards.
      } else if (k === 0) {
        // Its own orange ramp; sink values are already fractions of the row, so 0..1 maps directly.
        colour = rampColour(values.data[q * seqLen], ORANGE_HIGH);
      // Every other visible cell.
      } else {
        // The main ramp, scaled by Python's maximum.
        colour = rampColour(values.data[q * seqLen + k] / colourMax, mainHigh);
      }
      // Where this pixel's 4 numbers start in the buffer.
      const pixelStart = (q * seqLen + k) * 4;
      // Red.
      image.data[pixelStart] = colour[0];
      // Green.
      image.data[pixelStart + 1] = colour[1];
      // Blue.
      image.data[pixelStart + 2] = colour[2];
      // Fully opaque.
      image.data[pixelStart + 3] = 255;
    }
  }
  // Copy the buffer into the hidden canvas.
  context.putImageData(image, 0, 0);
  // Hand back the hidden canvas.
  return hidden;
}

/**
 * The heatmap component. Takes in Props; returns a <canvas> the user can hover.
 */
export default function Heatmap({ values, kind, colourMax, picks, selectedRow, hoverCell, onHover }: Props) {
  // A handle to the visible canvas element, so the drawing code can reach it after React renders it.
  const canvasRef = useRef<HTMLCanvasElement>(null);
  // Number of tokens.
  const seqLen = values.shape[0];
  // Paint the slow pixel image only when the values, kind or colour maximum change (useMemo caches it).
  const mapImage = useMemo(() => paintMap(values, kind, colourMax), [values, kind, colourMax]);
  // A handle to the lens canvas.
  const lensRef = useRef<HTMLCanvasElement>(null);
  // Where the mouse is (null = not over the map, so no lens).
  const [lens, setLens] = useState<LensState | null>(null);

  // Redraw the visible canvas (fast) whenever anything it shows changes.
  useEffect(() => {
    // The canvas element (null before React has put it on the page).
    const canvas = canvasRef.current;
    // Nothing to draw on yet.
    if (canvas === null) return;
    // Retina screens have 2+ device pixels per CSS pixel; draw at that resolution so lines stay sharp.
    const pixelRatio = window.devicePixelRatio || 1;
    // Set the canvas's real pixel size.
    canvas.width = CANVAS_PX * pixelRatio;
    // Square.
    canvas.height = CANVAS_PX * pixelRatio;
    // The drawing interface.
    const context = canvas.getContext("2d")!;
    // Let us draw in CSS pixels; the context scales everything up by pixelRatio.
    context.setTransform(pixelRatio, 0, 0, pixelRatio, 0, 0);
    // Scale the map image up with hard edges ("nearest neighbour"), so each cell stays a crisp square.
    context.imageSmoothingEnabled = false;
    // Draw the map to fill the canvas.
    context.drawImage(mapImage, 0, 0, CANVAS_PX, CANVAS_PX);
    // Size of one cell on screen.
    const cellPx = CANVAS_PX / seqLen;

    // Outline the selected step's row, if it's on the map.
    if (selectedRow >= 0 && selectedRow < seqLen) {
      // A soft white line.
      context.strokeStyle = "rgba(255, 255, 255, 0.55)";
      // One CSS pixel wide.
      context.lineWidth = 1;
      // Outline the row's full width.
      context.strokeRect(0, selectedRow * cellPx, CANVAS_PX, Math.max(cellPx, 1));
    }

    // Draw each camera box.
    for (const pick of picks) {
      // Unpack the box: rows q_min..q_max, columns k_min..k_max (inclusive).
      const [qMin, qMax, kMin, kMax] = pick.box;
      // Box colour.
      context.strokeStyle = BOX_COLOUR;
      // Thick enough to see on a 600-token map.
      context.lineWidth = 2;
      // Outline the box, padded by one cell so it doesn't hide the cells it frames.
      context.strokeRect((kMin - 1) * cellPx, (qMin - 1) * cellPx, (kMax - kMin + 3) * cellPx, (qMax - qMin + 3) * cellPx);
      // Label it with its rank.
      context.fillStyle = BOX_COLOUR;
      // Small bold text.
      context.font = "bold 12px sans-serif";
      // Put "#1" just above the box's top-left corner (or inside if it would go off the top).
      context.fillText(`#${pick.rank}`, Math.max((kMin - 1) * cellPx, 2), Math.max((qMin - 1) * cellPx - 3, 12));
    }

    // Highlight the hovered cell with a crosshair, so you can see its row and column.
    if (hoverCell !== null) {
      // A faint white for the crosshair lines.
      context.strokeStyle = "rgba(255, 255, 255, 0.35)";
      // Thin lines.
      context.lineWidth = 1;
      // Start a new shape.
      context.beginPath();
      // Horizontal line through the hovered row.
      context.moveTo(0, (hoverCell.q + 0.5) * cellPx);
      // Across the whole width.
      context.lineTo(CANVAS_PX, (hoverCell.q + 0.5) * cellPx);
      // Vertical line through the hovered column.
      context.moveTo((hoverCell.k + 0.5) * cellPx, 0);
      // Down the whole height.
      context.lineTo((hoverCell.k + 0.5) * cellPx, CANVAS_PX);
      // Draw both lines.
      context.stroke();
    }
    // Redraw when any of these change.
  }, [mapImage, seqLen, selectedRow, picks, hoverCell]);

  // Draw the magnifying lens whenever the mouse moves (or the map underneath changes).
  useEffect(() => {
    // The lens canvas (null when there's no lens on the page).
    const lensCanvas = lensRef.current;
    // No lens to draw.
    if (lens === null || lensCanvas === null) return;
    // Device pixels per CSS pixel, for sharp drawing on retina screens.
    const pixelRatio = window.devicePixelRatio || 1;
    // Real pixel size of the lens canvas.
    lensCanvas.width = LENS_PX * pixelRatio;
    // Square (CSS rounds it into a circle).
    lensCanvas.height = LENS_PX * pixelRatio;
    // The drawing interface.
    const context = lensCanvas.getContext("2d")!;
    // Draw in CSS pixels.
    context.setTransform(pixelRatio, 0, 0, pixelRatio, 0, 0);
    // Keep cells as hard-edged squares when enlarged.
    context.imageSmoothingEnabled = false;

    // How many CSS pixels one cell takes on the page right now (the card may have scaled the map).
    const cellPxOnPage = lens.mapWidth / seqLen;
    // How many CSS pixels one cell takes inside the lens.
    const cellPxInLens = cellPxOnPage * LENS_ZOOM;
    // How many cells fit across the lens.
    const cellsAcross = LENS_PX / cellPxInLens;
    // The cell (fractional) under the cursor, which sits at the lens's centre.
    const centreCol = lens.mouseX / cellPxOnPage;
    // Same for rows.
    const centreRow = lens.mouseY / cellPxOnPage;
    // Left edge of the lens's view, in cells.
    const viewLeft = centreCol - cellsAcross / 2;
    // Top edge of the lens's view, in cells.
    const viewTop = centreRow - cellsAcross / 2;

    // Start with the page background, which shows where the view runs off the edge of the map.
    context.fillStyle = "#111317";
    // Fill the whole lens.
    context.fillRect(0, 0, LENS_PX, LENS_PX);
    // Copy that window of the S x S image (1 pixel per cell) into the lens, enlarged.
    context.drawImage(mapImage, viewLeft, viewTop, cellsAcross, cellsAcross, 0, 0, LENS_PX, LENS_PX);

    /**
     * Turn a cell position into a position inside the lens, in CSS pixels.
     */
    function toLens(cellCoord: number, viewEdge: number): number {
      // Distance from the view's edge, in cells, times the size of a cell in the lens.
      return (cellCoord - viewEdge) * cellPxInLens;
    }

    // Draw the camera boxes inside the lens, so you can see exactly what each box frames.
    for (const pick of picks) {
      // Unpack the box: rows q_min..q_max, columns k_min..k_max (inclusive).
      const [qMin, qMax, kMin, kMax] = pick.box;
      // Box colour.
      context.strokeStyle = BOX_COLOUR;
      // A firm line.
      context.lineWidth = 2;
      // Outline exactly the box's cells (no padding needed at this size).
      context.strokeRect(toLens(kMin, viewLeft), toLens(qMin, viewTop), (kMax - kMin + 1) * cellPxInLens, (qMax - qMin + 1) * cellPxInLens);
    }

    // Outline the cell under the cursor (the one whose numbers the hover readout shows).
    if (hoverCell !== null) {
      // White outline.
      context.strokeStyle = "#ffffff";
      // Thin but visible.
      context.lineWidth = 1.5;
      // Around the hovered cell.
      context.strokeRect(toLens(hoverCell.k, viewLeft), toLens(hoverCell.q, viewTop), cellPxInLens, cellPxInLens);
    }
  }, [lens, mapImage, seqLen, picks, hoverCell]);

  /**
   * Turn a mouse position into the cell under it and report it to the parent.
   * Takes in the browser's mouse event.
   */
  function handleMouseMove(event: MouseEvent<HTMLCanvasElement>) {
    // Where the canvas is on screen, and how big it's drawn (CSS may have scaled it).
    const rect = event.currentTarget.getBoundingClientRect();
    // Fraction of the way across the canvas, times the number of columns, rounded down = column.
    const k = Math.floor(((event.clientX - rect.left) / rect.width) * seqLen);
    // Same for rows, using the vertical position.
    const q = Math.floor(((event.clientY - rect.top) / rect.height) * seqLen);
    // Clamp both into the map (the very edge can round to seqLen).
    onHover({ q: Math.min(Math.max(q, 0), seqLen - 1), k: Math.min(Math.max(k, 0), seqLen - 1) });
    // Move the lens to the cursor (positions in CSS pixels from the map's top-left corner).
    setLens({ mouseX: event.clientX - rect.left, mouseY: event.clientY - rect.top, mapWidth: rect.width });
  }

  /**
   * Runs when the mouse leaves the map: clear the highlight and hide the lens.
   */
  function handleMouseLeave() {
    // No hovered cell any more.
    onHover(null);
    // No lens.
    setLens(null);
  }

  // Where the lens sits: to the upper right of the cursor, or to the upper left if it would run off the map's right side.
  let lensLeft = 0;
  // Its top edge.
  let lensTop = 0;
  // Only needed while the lens is showing.
  if (lens !== null) {
    // Prefer the right of the cursor.
    lensLeft = lens.mouseX + LENS_OFFSET_PX;
    // If that would stick out past the map's right edge, flip to the left of the cursor.
    if (lensLeft + LENS_PX > lens.mapWidth) {
      // Left of the cursor.
      lensLeft = lens.mouseX - LENS_OFFSET_PX - LENS_PX;
    }
    // Prefer above the cursor.
    lensTop = lens.mouseY - LENS_OFFSET_PX - LENS_PX;
    // Near the top of the map there isn't room above, so put it below the cursor instead (never on top of it).
    if (lensTop < 0) {
      // Below the cursor.
      lensTop = lens.mouseY + LENS_OFFSET_PX;
    }
  }

  // A wrapper that lets the lens float over the map; CSS (.heatmap) makes the map fill the card's width as a square.
  return (
    <div className="heatmap-wrap">
      <canvas
        // Connect the ref so the drawing code above can find this element.
        ref={canvasRef}
        // Styling hook in styles.css.
        className="heatmap"
        // Report the cell under the mouse (and move the lens) as it moves.
        onMouseMove={handleMouseMove}
        // Clear the highlight and hide the lens when the mouse leaves.
        onMouseLeave={handleMouseLeave}
      />
      {/* The lens, only while the mouse is over the map. */}
      {lens !== null && (
        <canvas
          // Connect the ref so the lens effect can draw on it.
          ref={lensRef}
          // Round, bordered, and ignores the mouse (styles.css).
          className="heatmap-lens"
          // Position it next to the cursor; size it in CSS pixels.
          style={{ left: lensLeft, top: lensTop, width: LENS_PX, height: LENS_PX }}
        />
      )}
    </div>
  );
}
