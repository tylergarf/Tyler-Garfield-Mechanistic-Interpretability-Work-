// The three attention-camera cards for one prompt, in pipeline order:
//   AttentionCard  A, the real attention map, with the camera boxes and a list of what they found
//   BaselineCard   B', what position alone predicts, with the lag profile underneath
//   SurpriseCard   S, attention the habits don't explain (what the camera searches), with the boxes
// plus HoverReadout, which shows the exact numbers for the cell under the mouse in any of the three.
// Every number shown here was computed in Python (backend/tylerscope/camera.py).

// First we'll import the heatmap and its types.
import Heatmap, { type Cell } from "./Heatmap";
// The lag profile bar chart.
import LagProfileChart from "./LagProfileChart";
// The decoded camera data type.
import type { DecodedCamera } from "../useLayerData";
// The camera pick type.
import type { CameraPick } from "../api";
// Colours for the legends.
import { BLUE_HIGH, HATCH_GREY, MASK_GREY, ORANGE_HIGH, TEAL_HIGH, cssColour, cssRamp, type Rgb } from "../colours";

// Inputs every card shares.
type CardProps = {
  // This prompt's camera results.
  camera: DecodedCamera;
  // One label per position.
  tokens: string[];
  // True while newer results are loading (the old image stays visible meanwhile).
  updating: boolean;
  // The cell under the mouse in any of this prompt's cards.
  hoverCell: Cell | null;
  // Report the cell under the mouse.
  onHover: (cell: Cell | null) => void;
};

// Plain-English name for each kernel kind, shown in the pick list.
const KIND_LABELS: Record<CameraPick["kind"], string> = {
  // Many queries reaching back to the same key.
  column: "lookup (column)",
  // Consecutive queries looking the same unusual distance back.
  diagonal: "stripe (diagonal)",
  // One query spreading attention over neighbouring keys.
  row_span: "phrase (row span)",
};

/**
 * Show a token with quotes so spaces and newlines are visible. Returns "" for out-of-range positions.
 */
function showToken(tokens: string[], position: number): string {
  // JSON.stringify wraps the token in quotes and escapes newlines as \n.
  return JSON.stringify(tokens[position] ?? "");
}

/**
 * A small legend entry: a colour bar (or swatch) with a label.
 */
function LegendItem({ background, label }: { background: string; label: string }) {
  // A swatch followed by its label.
  return (
    <span className="legend-item">
      {/* The colour bar; its background is a CSS gradient or a flat colour. */}
      <span className="legend-swatch" style={{ background }} />
      {/* What the colour means. */}
      {label}
    </span>
  );
}

/**
 * The legend shared by the attention and baseline cards. Says "share" instead of "attention" in value-weighted mode.
 */
function MainLegend({ mainMax, valueWeighted }: { mainMax: number; valueWeighted: boolean }) {
  // Three entries: main ramp, sink ramp, masked future.
  return (
    <div className="legend">
      {/* Blue ramp: non-sink values, from 0 to the Python-computed maximum. */}
      <LegendItem background={cssRamp(BLUE_HIGH)} label={`${valueWeighted ? "contribution share" : "attention"} 0 → ${mainMax.toFixed(3)}`} />
      {/* Orange ramp: the sink's own scale, 0 to 1. */}
      <LegendItem background={cssRamp(ORANGE_HIGH)} label="sink (token 0) 0 → 1" />
      {/* Grey: the masked future. */}
      <LegendItem background={cssColour(MASK_GREY)} label="masked future" />
    </div>
  );
}

/**
 * Add " (value-weighted)" to a card title in that mode, so a screenshot can never be misread.
 */
function modeTitle(title: string, valueWeighted: boolean): string {
  // Raw mode keeps the plain title.
  return valueWeighted ? `${title} (value-weighted)` : title;
}

/**
 * The header line of a card: a title, plus "updating…" while new results load.
 */
function CardHeader({ title, updating }: { title: string; updating: boolean }) {
  // Title on the left, status on the right.
  return (
    <div className="card-header">
      {/* The card's name. */}
      <h4>{title}</h4>
      {/* Only shown while a request is in flight. */}
      {updating && <span className="card-status">updating…</span>}
    </div>
  );
}

/**
 * The exact numbers for the cell under the mouse, shown once above this prompt's three cards.
 */
export function HoverReadout({ camera, tokens, hoverCell }: { camera: DecodedCamera; tokens: string[]; hoverCell: Cell | null }) {
  // Nothing hovered: show a hint instead.
  if (hoverCell === null) {
    // A muted hint line.
    return <div className="hover-readout muted">Hover any map to read its numbers.</div>;
  }
  // Unpack the hovered cell.
  const { q, k } = hoverCell;
  // Future cells have no values.
  if (k > q) {
    // Explain why there's nothing to show.
    return <div className="hover-readout">query {q} → key {k}: masked (future token)</div>;
  }
  // Number of tokens, for indexing the flat arrays.
  const seqLen = camera.attention.shape[0];
  // Position of this cell in the flat arrays.
  const flatIdx = q * seqLen + k;
  // Value-weighted mode: show the pieces that make up the share, so you can see why the cell went up or down.
  if (camera.valueWeighted && camera.rawAttention && camera.contributionSizes && camera.rowTotals) {
    // Raw weight, contribution size, weighted share, then B′, S, and the row's total.
    return (
      <div className="hover-readout">
        query {q} <code>{showToken(tokens, q)}</code> → key {k} <code>{showToken(tokens, k)}</code>
        {" · "}raw A = {camera.rawAttention.data[flatIdx].toFixed(4)}
        {" · "}contribution size = {camera.contributionSizes.data[k].toFixed(4)}
        {" · "}
        <strong>weighted share = {camera.attention.data[flatIdx].toFixed(4)}</strong>
        {" · "}B′ = {camera.baseline.data[flatIdx].toFixed(4)}
        {" · "}S = {camera.surprise.data[flatIdx].toFixed(4)}
        {" · "}
        <span className="muted">row's pieces total {camera.rowTotals.data[q].toFixed(3)} in size</span>
      </div>
    );
  }
  // Raw mode: show query and key tokens, then the three values at this cell.
  return (
    <div className="hover-readout">
      query {q} <code>{showToken(tokens, q)}</code> → key {k} <code>{showToken(tokens, k)}</code>
      {" · "}A = {camera.attention.data[flatIdx].toFixed(4)}
      {" · "}B′ = {camera.baseline.data[flatIdx].toFixed(4)}
      {" · "}S = {camera.surprise.data[flatIdx].toFixed(4)}
    </div>
  );
}

/**
 * Card 1: the real attention map with the camera boxes, and a list describing each pick.
 */
export function AttentionCard({ camera, tokens, updating, hoverCell, onHover }: CardProps) {
  // The card.
  return (
    <div className="card">
      {/* Title. */}
      <CardHeader title={modeTitle("Attention A", camera.valueWeighted)} updating={updating} />
      {/* The heatmap with camera boxes, on the colour scale it shares with the baseline card. */}
      <Heatmap
        values={camera.attention}
        kind="attention"
        colourMax={camera.mainMax}
        picks={camera.picks}
        selectedRow={camera.selectedRow}
        hoverCell={hoverCell}
        onHover={onHover}
      />
      {/* Colour legend. */}
      <MainLegend mainMax={camera.mainMax} valueWeighted={camera.valueWeighted} />
      {/* What the camera found. */}
      <div className="pick-list">
        {/* If nothing surprising was found in the searched rows, say so plainly. */}
        {camera.picks.length === 0 && <p className="muted">No surprising pattern in the searched rows.</p>}
        {/* One line per pick, strongest first. */}
        {camera.picks.map((pick) => (
          <p key={pick.rank}>
            <strong>#{pick.rank}</strong> {KIND_LABELS[pick.kind]} centred on query {pick.q} → key {pick.k}{" "}
            <code>{showToken(tokens, pick.k)}</code>; score {pick.score.toFixed(3)}; {pick.valid_taps}/{camera.kernelLength} taps;
            {/* The whole pattern's extent: rows for column/diagonal patterns, keys for row spans. */}
            {pick.kind === "row_span"
              ? ` pattern spans keys ${pick.extent[2]}–${pick.extent[3]}`
              : ` pattern spans queries ${pick.extent[0]}–${pick.extent[1]}`}
          </p>
        ))}
      </div>
    </div>
  );
}

/**
 * Card 2: the baseline B' with the lag profile underneath.
 */
export function BaselineCard({ camera, tokens: _tokens, updating, hoverCell, onHover }: CardProps) {
  // The card.
  return (
    <div className="card">
      {/* Title. */}
      <CardHeader title={modeTitle("Baseline B′ (position only)", camera.valueWeighted)} updating={updating} />
      {/* The baseline on the same colour scale as A; no camera boxes, since B′ is by definition not surprising. */}
      <Heatmap
        values={camera.baseline}
        kind="baseline"
        colourMax={camera.mainMax}
        picks={[]}
        selectedRow={camera.selectedRow}
        hoverCell={hoverCell}
        onHover={onHover}
      />
      {/* Same legend as the attention card, because the scales are shared. */}
      <MainLegend mainMax={camera.mainMax} valueWeighted={camera.valueWeighted} />
      {/* The head's distance habits that B′ is built from. */}
      <div className="sub-heading">Lag profile p[lag]: the head's average attention at each distance</div>
      {/* The bar chart. */}
      <LagProfileChart lagProfile={camera.lagProfile} rowsPerLag={camera.rowsPerLag} trustedLags={camera.trustedLags} />
      {/* Legend for the bar colours, plus the pooled value if there is one. */}
      <div className="legend">
        {/* Blue bars. */}
        <LegendItem background={cssColour(BLUE_HIGH)} label="own average (enough rows)" />
        {/* Grey bars, with the shared value when pooling happened. */}
        <LegendItem
          background={cssColour(HATCH_GREY)}
          label={camera.pooledValue === null ? "pooled tail (none needed)" : `pooled tail = ${camera.pooledValue.toFixed(4)}`}
        />
      </div>
    </div>
  );
}

/**
 * Card 3: the surprise map with the camera boxes and what the camera searched.
 */
export function SurpriseCard({ camera, tokens: _tokens, updating, hoverCell, onHover }: CardProps) {
  // The sink column's hatch, drawn as a CSS stripe pattern for the legend swatch.
  const hatch: Rgb[] = [MASK_GREY, HATCH_GREY];
  // The card.
  return (
    <div className="card">
      {/* Title. */}
      <CardHeader title={modeTitle("Surprise S (what the camera searches)", camera.valueWeighted)} updating={updating} />
      {/* The surprise map on its own scale, with the camera boxes. */}
      <Heatmap
        values={camera.surprise}
        kind="surprise"
        colourMax={camera.surpriseMax}
        picks={camera.picks}
        selectedRow={camera.selectedRow}
        hoverCell={hoverCell}
        onHover={onHover}
      />
      {/* Legend: teal ramp, the excluded sink hatch, and the masked future. */}
      <div className="legend">
        {/* Teal ramp from 0 to Python's maximum. */}
        <LegendItem background={cssRamp(TEAL_HIGH)} label={`surprise 0 → ${camera.surpriseMax.toFixed(3)}`} />
        {/* The hatch: repeating stripes of the two greys. */}
        <LegendItem
          background={`repeating-linear-gradient(45deg, ${cssColour(hatch[0])} 0 3px, ${cssColour(hatch[1])} 3px 6px)`}
          label="excluded (sink, 0 by construction)"
        />
        {/* Masked future. */}
        <LegendItem background={cssColour(MASK_GREY)} label="masked future" />
      </div>
      {/* Where the camera looked and how much evidence it required. */}
      <p className="muted small">
        Searched rows {camera.searchRows[0]}–{camera.searchRows[1]}; kernel length {camera.kernelLength}, minimum{" "}
        {camera.minTaps} valid taps.
      </p>
    </div>
  );
}
