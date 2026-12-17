// The token-ranking card for one prompt: which KEY tokens the camera keeps landing on, counted over every
// layer x head with the settings the scan used. One scan covers every prompt; this card shows its prompt's
// part. Every box counts once, so the ranking follows the top-N setting. All counting happens in Python.

// First we'll import useState for the card's two display toggles.
import { useState } from "react";
// The types it shows.
import type { CameraSettings, ScanPositionEntry, ScanPromptResult, ScanStatus, ScanTextEntry } from "../api";

// How many rows to show before "Show all".
const SHORT_LIST = 20;

// The inputs this component expects.
type Props = {
  // This prompt's result, once the scan is done.
  result?: ScanPromptResult;
  // The scan's overall status (shared by every prompt's card).
  status: ScanStatus | null;
  // The settings the scan used (to describe what the ranking is based on).
  scannedSettings: CameraSettings | null;
  // True when the current settings differ from the ones the scan used.
  outOfDate: boolean;
  // Start a scan with the current settings.
  onScan: () => void;
};

/**
 * Show a token with quotes so spaces and newlines are visible.
 */
function quoted(token: string): string {
  // JSON.stringify adds quotes and escapes newlines as \n.
  return JSON.stringify(token);
}

/**
 * Describe the settings a scan used, in one short line.
 */
function describeSettings(settings: CameraSettings): string {
  // Which map the cards were built from.
  const source = settings.value_weighted ? "value-weighted" : "raw attention";
  // Where the camera searched.
  const searched = settings.search_mode === "row" ? "selected step's row" : settings.generated_rows_only ? "generation rows" : "all rows";
  // Put the main ones together.
  return `${source}, top ${settings.top_n} box${settings.top_n > 1 ? "es" : ""} per head, ${settings.kernel_type} shape, ${searched}`;
}

/**
 * Show a list of positions compactly: up to 5, then "…".
 */
function positionsText(positions: number[]): string {
  // The first five.
  const shown = positions.slice(0, 5).join(", ");
  // Add "…" if there are more.
  return positions.length > 5 ? `${shown}, … (${positions.length})` : shown;
}

/**
 * Draw the card. Takes in Props; returns the JSX.
 */
export default function TokenRankingCard({ result, status, scannedSettings, outOfDate, onScan }: Props) {
  // Merge positions with the same token text? (Python already computed both rankings; this just picks one.)
  const [mergeByText, setMergeByText] = useState(false);
  // Show every row instead of the first SHORT_LIST.
  const [showAll, setShowAll] = useState(false);
  // True while a scan is running.
  const running = status?.status === "running";
  // Which ranking to show.
  const rows: (ScanPositionEntry | ScanTextEntry)[] = result ? (mergeByText ? result.by_text : result.by_position) : [];
  // The rows actually drawn.
  const visibleRows = showAll ? rows : rows.slice(0, SHORT_LIST);

  // The card.
  return (
    <div className="card">
      {/* Title. */}
      <div className="card-header">
        <h4>Camera-centre ranking (key tokens, every layer × head)</h4>
      </div>

      {/* The scan button and its state. */}
      <div className="scan-controls">
        {/* Starts a scan of every prompt with the current settings. */}
        <button onClick={onScan} disabled={running}>
          {running ? "Scanning…" : "Scan all layers and heads (all prompts)"}
        </button>
        {/* Progress while running. */}
        {running && status && (
          <span className="scan-progress">
            <progress value={status.done} max={status.total} /> {status.done} / {status.total} camera runs
          </span>
        )}
      </div>

      {/* Errors. */}
      {status?.status === "error" && <p className="error-text">Scan failed: {status.error}</p>}
      {/* A newer scan replaced this one. */}
      {status?.status === "cancelled" && <p className="muted small">This scan was replaced by a newer one.</p>}
      {/* Not scanned yet. */}
      {status === null && (
        <p className="muted small">
          Counts how often each key token is a camera centre over every layer and head, with the current settings.
        </p>
      )}

      {/* Results. */}
      {result && scannedSettings && (
        <>
          {/* What the ranking is based on, and whether it still matches the current settings. */}
          <p className={outOfDate ? "stale-note" : "muted small"}>
            {outOfDate ? "Out of date: settings changed since this scan. Scan again. " : ""}
            Based on {describeSettings(scannedSettings)}; {result.total_boxes} boxes in total.
          </p>
          {/* Display toggle: per position or merged by text. */}
          <label className="inline small">
            <input type="checkbox" checked={mergeByText} onChange={(event) => setMergeByText(event.target.checked)} /> Merge
            positions with the same token text
          </label>
          {/* The ranking table. */}
          <table className="ranking-table">
            <thead>
              <tr>
                <th>#</th>
                <th>token</th>
                <th>{mergeByText ? "positions" : "position"}</th>
                <th>in / out</th>
                <th>boxes</th>
                <th>share</th>
              </tr>
            </thead>
            <tbody>
              {/* One row per token (or token text). */}
              {visibleRows.map((row, rowIdx) => (
                <tr key={rowIdx}>
                  {/* Rank. */}
                  <td>{rowIdx + 1}</td>
                  {/* The token, quoted. */}
                  <td>
                    <code>{quoted(row.token)}</code>
                  </td>
                  {/* Position, or the list of positions when merged. "in" checks which kind of entry this is. */}
                  <td>{"positions" in row ? positionsText(row.positions) : row.position}</td>
                  {/* Input, output, or both. */}
                  <td>{row.segment}</td>
                  {/* How many boxes. */}
                  <td>{row.count}</td>
                  {/* Share of all boxes, as a percentage. */}
                  <td>{(row.share * 100).toFixed(1)}%</td>
                </tr>
              ))}
            </tbody>
          </table>
          {/* No boxes at all. */}
          {rows.length === 0 && <p className="muted small">The camera found no boxes for this prompt.</p>}
          {/* Expand / collapse when there are more rows than the short list. */}
          {rows.length > SHORT_LIST && (
            <button className="link-button" onClick={() => setShowAll(!showAll)}>
              {showAll ? `Show top ${SHORT_LIST}` : `Show all ${rows.length}`}
            </button>
          )}
        </>
      )}
    </div>
  );
}
