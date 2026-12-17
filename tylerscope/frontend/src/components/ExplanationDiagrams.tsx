// Visual companions to the equations in the explanations section: one small diagram per method, drawn as
// inline SVG so it scales with the page and follows the app's colours. Every number in these diagrams is
// a toy example for illustration; the real values are computed in Python and shown on the cards.

// The type for "anything React can draw", used for the diagram wrapper's children.
import type { ReactNode } from "react";

// The colours used by the cards, so the diagrams match what you see above them.
const BLUE = "#6aa9ff";
// The sink's own colour.
const ORANGE = "#ff9b4a";
// The surprise card's colour.
const TEAL = "#3ddc97";
// The camera boxes' colour.
const PINK = "#ff5c8a";
// Masked (future) cells.
const MASK = "#2b2e35";
// Light text and lines on the dark background.
const INK = "#c9ced8";

/**
 * Shared wrapper: a figure with the drawing and a one-line caption.
 * Takes in the SVG's width/height (for its viewBox), an accessible label, the caption, and the drawing itself.
 */
function Diagram({ width, height, label, caption, children }: { width: number; height: number; label: string; caption: string; children: ReactNode }) {
  // A <figure> keeps the drawing and its caption together.
  return (
    <figure className="explain-figure">
      {/* The viewBox lets CSS scale the drawing to the section's width. */}
      <svg viewBox={`0 0 ${width} ${height}`} role="img" aria-label={label}>
        {/* The drawing itself. */}
        {children}
      </svg>
      {/* What the picture shows, in one line. */}
      <figcaption>{caption}</figcaption>
    </figure>
  );
}

/**
 * A triangle grid like the cards draw: n x n cells, future cells grey, optional colour per visible cell.
 * Takes in the top-left corner, the cell size, n, and a function giving each visible cell's colour.
 */
function Grid({ x, y, cell, n, colour }: { x: number; y: number; cell: number; n: number; colour: (q: number, k: number) => string }) {
  // Build one <rect> per cell.
  const cells = [];
  // Every row.
  for (let q = 0; q < n; q++) {
    // Every column.
    for (let k = 0; k < n; k++) {
      // Future cells are grey; visible ones get the caller's colour.
      const fill = k > q ? MASK : colour(q, k);
      // One square, with a hairline gap so cells stay distinct.
      cells.push(<rect key={`${q}-${k}`} x={x + k * cell} y={y + q * cell} width={cell - 1} height={cell - 1} fill={fill} />);
    }
  }
  // Group them.
  return <g>{cells}</g>;
}

/**
 * A horizontal row of bars with labels (used for attention rows and contributions).
 * Takes in the left edge, the baseline y, bar width, the gap between bars, the values, the scale, a colour, and labels.
 */
function Bars({ x, y, width, gap, values, scale, colour, labels }: { x: number; y: number; width: number; gap: number; values: number[]; scale: number; colour: string; labels?: string[] }) {
  // One bar (plus optional label) per value.
  return (
    <g>
      {values.map((value, idx) => (
        <g key={idx}>
          {/* The bar grows upward from the baseline. */}
          <rect x={x + idx * (width + gap)} y={y - value * scale} width={width} height={value * scale} fill={colour} rx={2} />
          {/* Its label under the baseline. */}
          {labels && (
            <text x={x + idx * (width + gap) + width / 2} y={y + 16} fontSize={11} fill={INK} textAnchor="middle">
              {labels[idx]}
            </text>
          )}
        </g>
      ))}
    </g>
  );
}

/**
 * Attention source: raw attention vs value-weighted shares for one row (the worked example from the design).
 */
export function SourceDiagram() {
  // Keys in the example row.
  const keys = ["sink", "prev", "lookup"];
  // Raw attention weights.
  const raw = [0.62, 0.3, 0.08];
  // Contribution sizes ||v_k W_O||.
  const sizes = [0.05, 1.2, 2.0];
  // Weighted shares (raw x size, rescaled to sum to 1).
  const shares = [0.056, 0.653, 0.29];
  // The diagram.
  return (
    <Diagram
      width={640}
      height={190}
      label="The sink gets most raw attention but almost no contribution, so its value-weighted share shrinks while the lookup's grows"
      caption="Raw weight × how much each token writes, rescaled: the sink falls from 62% to 6%, the lookup rises from 8% to 29%. Toy numbers."
    >
      {/* Panel titles. */}
      <text x={20} y={22} fontSize={13} fill={INK}>raw attention A</text>
      <text x={235} y={22} fontSize={13} fill={INK}>× contribution size ‖v·W_O‖</text>
      <text x={470} y={22} fontSize={13} fill={INK}>= weighted share</text>
      {/* Raw attention bars. */}
      <Bars x={20} y={150} width={44} gap={14} values={raw} scale={180} colour={BLUE} labels={keys} />
      {/* Contribution-size bars (scaled down so they fit). */}
      <Bars x={240} y={150} width={44} gap={14} values={sizes} scale={55} colour={INK} labels={keys} />
      {/* Weighted share bars, in the camera's accent to mark the result. */}
      <Bars x={470} y={150} width={44} gap={14} values={shares} scale={180} colour={PINK} labels={keys} />
      {/* The operators between panels. */}
      <text x={210} y={100} fontSize={22} fill={INK}>×</text>
      <text x={440} y={100} fontSize={22} fill={INK}>=</text>
    </Diagram>
  );
}

/**
 * Attention card: what the map's rows, columns and colours mean.
 */
export function AttentionDiagram() {
  // Size of one cell.
  const cell = 18;
  // Number of tokens in the toy map.
  const n = 9;
  // The row the step slider would outline.
  const selectedRow = 6;
  // The diagram.
  return (
    <Diagram
      width={640}
      height={210}
      label="An attention map: rows are queries, columns keys, the future is masked, the sink column is orange, and the selected step's row is outlined"
      caption="Each row is one query's attention over the keys it can see (it sums to 1). The step slider outlines the row that predicted the selected token."
    >
      {/* The map: sink column orange, a previous-token stripe blue, everything else dim. */}
      <Grid x={30} y={20} cell={cell} n={n} colour={(q, k) => (k === 0 ? ORANGE : k === q - 1 ? BLUE : "#1d2735")} />
      {/* The selected step's row. */}
      <rect x={30} y={20 + selectedRow * cell} width={n * cell} height={cell} fill="none" stroke="#ffffff" strokeWidth={1.5} />
      {/* Axis labels. */}
      <text x={30} y={12} fontSize={12} fill={INK}>key k (looked at) →</text>
      <text x={14} y={100} fontSize={12} fill={INK} transform="rotate(-90 14 100)" textAnchor="middle">query q</text>
      {/* A plain downward arrow under the rotated label (rotating an arrow character would point it sideways). */}
      <text x={14} y={150} fontSize={12} fill={INK} textAnchor="middle">↓</text>
      {/* Callouts. */}
      <text x={220} y={40} fontSize={13} fill={ORANGE}>sink (token 0): its own orange scale</text>
      <text x={220} y={70} fontSize={13} fill={BLUE}>previous-token stripe (lag 1)</text>
      <text x={220} y={100} fontSize={13} fill={INK}>grey triangle: future tokens, masked</text>
      <text x={220} y={20 + selectedRow * cell + 13} fontSize={13} fill="#ffffff">outlined row = n_prompt − 1 + step</text>
    </Diagram>
  );
}

/**
 * Baseline card: the lag view turns stripes into columns, its column averages give the lag profile, and B' is built from it.
 */
export function BaselineDiagram() {
  // Cell size for the two small maps.
  const cell = 16;
  // Tokens in the toy maps.
  const n = 8;
  // Toy lag profile (lag 0..6): a big lag-1 habit and a smaller lag-3 habit, then a pooled tail.
  const profile = [0.05, 0.4, 0.08, 0.15, 0.06, 0.06, 0.06];
  // Which lags count as trusted (the last three are pooled).
  const trusted = [true, true, true, true, false, false, false];
  // The diagram.
  return (
    <Diagram
      width={680}
      height={200}
      label="The previous-token stripe is a diagonal in A but a column in the lag view; averaging columns gives the lag profile, with a pooled grey tail"
      caption="Flip each row so column 0 is 'myself' and column 1 is 'one back': stripes become columns, the sink becomes the diagonal. Column averages = the head's distance habits."
    >
      {/* Panel 1: A with the stripe as a diagonal and the sink as a column. */}
      <text x={20} y={14} fontSize={12} fill={INK}>A[q, k]</text>
      <Grid x={20} y={22} cell={cell} n={n} colour={(q, k) => (k === 0 ? ORANGE : k === q - 1 ? BLUE : "#1d2735")} />
      {/* Arrow to the lag view. */}
      <text x={160} y={95} fontSize={20} fill={INK}>→</text>
      {/* Panel 2: L with the stripe as column 1 and the sink as the diagonal (lag = q). */}
      <text x={190} y={14} fontSize={12} fill={INK}>L[q, lag], lag = q − k</text>
      <Grid x={190} y={22} cell={cell} n={n} colour={(q, lag) => (lag === q ? ORANGE : lag === 1 ? BLUE : "#1d2735")} />
      {/* Arrow to the profile. */}
      <text x={330} y={95} fontSize={20} fill={INK}>→</text>
      {/* Panel 3: the lag profile, trusted lags blue, pooled tail grey. */}
      <text x={360} y={14} fontSize={12} fill={INK}>lag profile p[lag] (column averages)</text>
      {profile.map((value, lag) => (
        <g key={lag}>
          {/* One bar per lag. */}
          <rect x={360 + lag * 34} y={150 - value * 260} width={26} height={value * 260} fill={trusted[lag] ? BLUE : "#5a6070"} rx={2} />
          {/* Its lag number. */}
          <text x={373 + lag * 34} y={166} fontSize={11} fill={INK} textAnchor="middle">{lag}</text>
        </g>
      ))}
      {/* Label the pooled tail. */}
      <text x={430} y={186} fontSize={12} fill="#9aa0ad">grey = pooled tail (too few rows)</text>
    </Diagram>
  );
}

/**
 * Surprise card: A vs B' for one row, and the surprise left where A beats B'.
 */
export function SurpriseDiagram() {
  // Keys 0..4 of the worked row.
  const labels = ["0 sink", "1", "2", "3", "4"];
  // Actual attention.
  const actual = [0.3, 0.05, 0.4, 0.2, 0.05];
  // Expected (baseline).
  const expected = [0.3, 0.154, 0.082, 0.412, 0.051];
  // Surprise = max(0, A log(A/B')).
  const surpriseValues = [0, 0, 0.63, 0, 0];
  // The diagram.
  return (
    <Diagram
      width={660}
      height={200}
      label="For one row, actual and expected attention side by side; only key 2, which got far more than expected, has surprise"
      caption="Blue = actual A, outline = expected B′. Only key 2 got much more than position predicts, so only it scores surprise. The sink matches exactly (B′ copies it), so its surprise is 0."
    >
      {/* Panel titles. */}
      <text x={20} y={18} fontSize={13} fill={INK}>actual A vs expected B′</text>
      <text x={400} y={18} fontSize={13} fill={INK}>surprise S = max(0, A·log(A/B′))</text>
      {/* A and B' side by side for each key. */}
      {actual.map((value, idx) => (
        <g key={idx}>
          {/* Actual. */}
          <rect x={20 + idx * 68} y={160 - value * 300} width={24} height={value * 300} fill={idx === 0 ? ORANGE : BLUE} rx={2} />
          {/* Expected, as an outline next to it. */}
          <rect x={46 + idx * 68} y={160 - expected[idx] * 300} width={24} height={expected[idx] * 300} fill="none" stroke={INK} strokeWidth={1.5} rx={2} />
          {/* Key label. */}
          <text x={45 + idx * 68} y={178} fontSize={11} fill={INK} textAnchor="middle">{labels[idx]}</text>
        </g>
      ))}
      {/* Surprise bars. */}
      <Bars x={400} y={160} width={36} gap={14} values={surpriseValues} scale={190} colour={TEAL} labels={labels} />
    </Diagram>
  );
}

/**
 * Camera: the three kernel shapes, the masking rule, and one box per pattern.
 */
export function CameraDiagram() {
  // Cell size for the kernel sketches.
  const cell = 14;
  // Kernel sketches: each is a list of (row, col) taps on a 7 x 7 patch around the centre (3, 3).
  const kernels: { name: string; taps: [number, number][] }[] = [
    // Column: same key, consecutive queries.
    { name: "column (lookup)", taps: [[1, 3], [2, 3], [3, 3], [4, 3], [5, 3]] },
    // Diagonal: same distance back.
    { name: "diagonal (stripe)", taps: [[1, 1], [2, 2], [3, 3], [4, 4], [5, 5]] },
    // Row span: one query, neighbouring keys.
    { name: "row span (phrase)", taps: [[3, 1], [3, 2], [3, 3], [3, 4], [3, 5]] },
  ];
  // Cells of the planted pattern on the right-hand map (a long lookup at key 3, rows 5..12).
  const patternRows = [5, 6, 7, 8, 9, 10, 11, 12];
  // The diagram.
  return (
    <Diagram
      width={700}
      height={250}
      label="Three kernel shapes slide over the surprise map; a box is placed on the best response, the whole pattern behind it is blocked, and the next box must be a different pattern"
      caption="Kernels average surprise along a short line (taps in the future are skipped, not counted as 0). The best response gets box #1; the camera follows that pattern along its line and blocks the whole strip, so box #2 is a different pattern."
    >
      {/* The three kernel sketches. */}
      {kernels.map((kernel, idx) => (
        <g key={kernel.name}>
          {/* A dim 7 x 7 patch. */}
          <rect x={20 + idx * 120} y={40} width={7 * cell} height={7 * cell} fill="#1d2735" />
          {/* The taps. */}
          {kernel.taps.map(([row, col]) => (
            <rect key={`${row}-${col}`} x={20 + idx * 120 + col * cell} y={40 + row * cell} width={cell - 1} height={cell - 1} fill={row === 3 && col === 3 ? "#ffffff" : PINK} />
          ))}
          {/* Its name. */}
          <text x={20 + idx * 120 + 3.5 * cell} y={30} fontSize={12} fill={INK} textAnchor="middle">{kernel.name}</text>
        </g>
      ))}
      {/* Note on the white centre tap. */}
      <text x={20} y={170} fontSize={12} fill={INK}>white = centre; a box is never centred on key 0 (the sink)</text>
      {/* Right-hand surprise map with one long pattern and a second, separate one. */}
      <text x={420} y={30} fontSize={12} fill={INK}>surprise map: one box per pattern</text>
      <Grid
        x={420}
        y={40}
        cell={11}
        n={16}
        colour={(q, k) => (k === 3 && patternRows.includes(q) ? TEAL : k === 9 && q >= 12 && q <= 14 ? TEAL : "#1a2330")}
      />
      {/* The blocked strip around the whole first pattern. */}
      <rect x={420 + 1 * 11} y={40 + 3 * 11} width={5 * 11} height={12 * 11} fill="none" stroke={PINK} strokeWidth={1.5} strokeDasharray="5 3" />
      {/* Box #1 on its best centre. */}
      <rect x={420 + 2 * 11} y={40 + 6 * 11} width={3 * 11} height={5 * 11} fill="none" stroke={PINK} strokeWidth={2.5} />
      <text x={420 + 6 * 11} y={40 + 2 * 11} fontSize={12} fill={PINK}>#1</text>
      {/* Box #2 on the separate pattern. */}
      <rect x={420 + 8 * 11} y={40 + 11 * 11} width={3 * 11} height={5 * 11} fill="none" stroke={PINK} strokeWidth={2.5} />
      <text x={420 + 12 * 11} y={40 + 13 * 11} fontSize={12} fill={PINK}>#2</text>
      {/* What the dashed outline means, under the map. */}
      <text x={420} y={40 + 16 * 11 + 18} fontSize={12} fill={INK}>dashed = whole pattern #1, blocked</text>
    </Diagram>
  );
}

/**
 * Token ranking: every layer x head contributes its boxes, and the key tokens they land on are tallied.
 */
export function RankingDiagram() {
  // Toy key tokens that boxes land on, in a 4-layer x 6-head grid.
  const landings = [
    ["\\n\\n", "the", "\\n\\n", "1955", "\\n\\n", "."],
    ["\\n\\n", "1955", "the", "\\n\\n", "1955", "\\n\\n"],
    [".", "\\n\\n", "1955", "the", "\\n\\n", "1955"],
    ["\\n\\n", "the", "\\n\\n", ".", "1955", "\\n\\n"],
  ];
  // Colour per token, so the tally matches the grid.
  const tokenColours: Record<string, string> = { "\\n\\n": PINK, "1955": TEAL, the: BLUE, ".": ORANGE };
  // The tally, highest first.
  const tally: [string, number][] = [["\\n\\n", 10], ["1955", 7], ["the", 4], [".", 3]];
  // The diagram.
  return (
    <Diagram
      width={660}
      height={210}
      label="Each layer and head's camera box lands on a key token; the scan tallies them into a ranking"
      caption="The scan runs the camera on every layer × head with the current settings and counts which key token each box is centred on. Toy grid of 4 layers × 6 heads."
    >
      {/* Column header. */}
      <text x={60} y={20} fontSize={12} fill={INK}>heads →</text>
      {/* One row per layer. */}
      {landings.map((row, layerIdx) => (
        <g key={layerIdx}>
          {/* Layer label. */}
          <text x={20} y={52 + layerIdx * 36} fontSize={12} fill={INK}>L{layerIdx}</text>
          {/* One cell per head, showing the token its box landed on. */}
          {row.map((token, headIdx) => (
            <g key={headIdx}>
              <rect x={50 + headIdx * 46} y={34 + layerIdx * 36} width={42} height={28} rx={4} fill="#1d2735" stroke={tokenColours[token]} />
              <text x={71 + headIdx * 46} y={53 + layerIdx * 36} fontSize={11} fill={tokenColours[token]} textAnchor="middle">{token}</text>
            </g>
          ))}
        </g>
      ))}
      {/* Arrow to the tally. */}
      <text x={340} y={105} fontSize={22} fill={INK}>→</text>
      {/* The tally as bars. */}
      <text x={380} y={20} fontSize={12} fill={INK}>ranking (boxes per key token)</text>
      {tally.map(([token, count], idx) => (
        <g key={token}>
          {/* Token label. */}
          <text x={380} y={54 + idx * 36} fontSize={12} fill={tokenColours[token]}>{token}</text>
          {/* Bar. */}
          <rect x={430} y={40 + idx * 36} width={count * 20} height={20} rx={3} fill={tokenColours[token]} />
          {/* Count. */}
          <text x={436 + count * 20} y={55 + idx * 36} fontSize={12} fill={INK}>{count}</text>
        </g>
      ))}
    </Diagram>
  );
}
