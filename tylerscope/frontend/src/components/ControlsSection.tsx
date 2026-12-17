// The controls section: every adjustable setting of the attention camera, grouped by the card it
// changes, so it's clear what each control affects. The settings are shared by all three prompt
// columns, so every prompt is analysed the same way (apples to apples).
//
// This component holds no settings itself. It shows App's copy and reports changes back up; the
// backend (Python) does every calculation the settings feed into.

// The settings type.
import type { CameraSettings } from "../api";

// The kernel lengths the backend accepts (odd, so every kernel has a centre tap).
const KERNEL_LENGTHS = [3, 5, 7, 9, 11];

// The inputs this component expects.
type Props = {
  // The current settings.
  settings: CameraSettings;
  // Called with only the fields that changed, e.g. { lam: 0.02 }. "Partial" means "some of the fields".
  onChange: (changes: Partial<CameraSettings>) => void;
  // The minimum valid taps the backend actually used (after the ceil rule), or null before any results.
  minTapsUsed: number | null;
};

/**
 * Draw the controls section. Takes in Props; returns the JSX.
 */
export default function ControlsSection({ settings, onChange, minTapsUsed }: Props) {
  // The whole section.
  return (
    <section className="controls-section">
      {/* Section heading. */}
      <h2>Controls</h2>
      {/* Groups sit side by side. */}
      <div className="control-groups">
        {/* ----- Group 0: which map every card is built from (upstream of everything else, so it comes first) ----- */}
        <fieldset className="control-group">
          <legend>Attention source (all cards)</legend>
          {/* Two radio buttons sharing a name, so only one can be selected. */}
          <div className="control">
            <label className="inline">
              <input
                type="radio"
                name="attention_source"
                checked={!settings.value_weighted}
                onChange={() => onChange({ value_weighted: false })}
              />{" "}
              Raw attention
            </label>
            <label className="inline">
              <input
                type="radio"
                name="attention_source"
                checked={settings.value_weighted}
                onChange={() => onChange({ value_weighted: true })}
              />{" "}
              Value-weighted (share of each key's contribution)
            </label>
            {/* What it does, in one line. */}
            <span className="hint">
              Value-weighted scales each weight by how much that token actually writes through this head, so tokens that
              attract attention without passing anything on fade out. Every card and the camera use the chosen map.
            </span>
          </div>
        </fieldset>

        {/* ----- Group 1: settings that change the baseline card (and so everything after it) ----- */}
        {/* <fieldset> draws a box around related controls; <legend> is its title. */}
        <fieldset className="control-group">
          <legend>Baseline card</legend>
          {/* Lambda slider. */}
          <label className="control">
            {/* Label with the current value. */}
            <span>
              λ (even-attention blend): <strong>{settings.lam.toFixed(3)}</strong>
            </span>
            {/* 0 to 0.2 in steps of 0.001. */}
            <input
              type="range"
              min={0}
              max={0.2}
              step={0.001}
              value={settings.lam}
              // The browser gives text; Number() converts it.
              onChange={(event) => onChange({ lam: Number(event.target.value) })}
            />
            {/* What it does, in one line. */}
            <span className="hint">Higher λ caps how surprising any one cell can be. 0 = pure lag habits.</span>
          </label>
        </fieldset>

        {/* ----- Group 2: settings that only change where the camera looks (attention and surprise cards) ----- */}
        <fieldset className="control-group">
          <legend>Camera (attention and surprise cards)</legend>
          {/* Kernel length dropdown. */}
          <label className="control">
            <span>Kernel length</span>
            <select
              value={settings.kernel_length}
              // Convert the chosen text back to a number.
              onChange={(event) => onChange({ kernel_length: Number(event.target.value) })}
            >
              {/* One option per allowed length. */}
              {KERNEL_LENGTHS.map((length) => (
                <option key={length} value={length}>
                  {length} taps
                </option>
              ))}
            </select>
          </label>
          {/* Evidence proportion slider. */}
          <label className="control">
            <span>
              Minimum evidence: <strong>{settings.min_tap_proportion.toFixed(2)}</strong> of the taps
              {/* Show the actual tap count Python used, once results exist. */}
              {minTapsUsed !== null && ` (= ${minTapsUsed} of ${settings.kernel_length} taps)`}
            </span>
            {/* 0 to 1 in steps of 0.05. */}
            <input
              type="range"
              min={0}
              max={1}
              step={0.05}
              value={settings.min_tap_proportion}
              onChange={(event) => onChange({ min_tap_proportion: Number(event.target.value) })}
            />
            {/* The note Tyler asked for. */}
            <span className="hint">0 = any evidence counts (a single valid tap is enough).</span>
          </label>
          {/* Kernel type dropdown. */}
          <label className="control">
            <span>Pattern shape</span>
            <select
              value={settings.kernel_type}
              // "as" tells TypeScript the text is one of the allowed values (the options below guarantee it).
              onChange={(event) => onChange({ kernel_type: event.target.value as CameraSettings["kernel_type"] })}
            >
              <option value="any">Any (best of all three)</option>
              <option value="column">Column: lookups (many queries → one key)</option>
              <option value="diagonal">Diagonal: stripes (same distance back)</option>
              <option value="row_span">Row span: phrases (one query → neighbouring keys)</option>
            </select>
          </label>
          {/* Search mode: two radio buttons. */}
          <div className="control">
            <span>Search</span>
            <label className="inline">
              <input
                type="radio"
                // Both radios share a name, so the browser only lets one be selected.
                name="search_mode"
                checked={settings.search_mode === "map"}
                onChange={() => onChange({ search_mode: "map" })}
              />{" "}
              Whole map (box stays put)
            </label>
            <label className="inline">
              <input
                type="radio"
                name="search_mode"
                checked={settings.search_mode === "row"}
                onChange={() => onChange({ search_mode: "row" })}
              />{" "}
              Selected step's row (box follows the step slider)
            </label>
          </div>
          {/* Rows toggle. Row mode searches exactly one row, so the toggle has no effect there. */}
          <label className="control inline">
            <input
              type="checkbox"
              checked={!settings.generated_rows_only}
              disabled={settings.search_mode === "row"}
              onChange={(event) => onChange({ generated_rows_only: !event.target.checked })}
            />{" "}
            Also search prompt rows {settings.search_mode === "row" && "(not used in row mode)"}
          </label>
          {/* Top N slider. */}
          <label className="control">
            <span>
              Camera boxes: <strong>{settings.top_n}</strong>
            </span>
            <input
              type="range"
              min={1}
              max={5}
              step={1}
              value={settings.top_n}
              onChange={(event) => onChange({ top_n: Number(event.target.value) })}
            />
            <span className="hint">Each extra box is a distinct pattern: the whole pattern behind each box is blocked first.</span>
          </label>
          {/* Pattern-end slider: how far a pattern is followed before it counts as over. */}
          <label className="control">
            <span>
              Pattern ends below: <strong>{Math.round(settings.pattern_end_fraction * 100)}%</strong> of the box's score
            </span>
            {/* 0 to 1 in steps of 0.05. */}
            <input
              type="range"
              min={0}
              max={1}
              step={0.05}
              value={settings.pattern_end_fraction}
              onChange={(event) => onChange({ pattern_end_fraction: Number(event.target.value) })}
            />
            {/* What the two ends mean. */}
            <span className="hint">
              Lower = patterns are followed further (0% blocks the whole line). 100% blocks only the square around each box.
            </span>
          </label>
        </fieldset>
      </div>
    </section>
  );
}
