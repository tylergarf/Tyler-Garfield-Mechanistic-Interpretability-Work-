// One prompt column: a text box to type the prompt, and (after a run) the generated tokens.
// Clicking a generated token moves the step slider to that token.
//
// A React "component" is just a function that takes in "props" (its inputs, like function arguments)
// and returns JSX (HTML-like markup describing what to draw). React calls it again whenever its props
// or state change, and updates only the parts of the page that actually changed.

// First we'll import the PromptSummary type so TypeScript knows the shape of a finished prompt's results.
import type { PromptSummary } from "../api";

// The inputs this component expects. The parent (App.tsx) must pass all of these except the optional one.
type Props = {
  // The column's letter: "A", "B", or "C".
  label: string;
  // The current text in the prompt box. The parent owns this value, so the box always shows the parent's copy.
  value: string;
  // A function to call with the new text whenever the user types. The parent updates its state with it.
  onChange: (text: string) => void;
  // This prompt's results, once a run has finished. "?" = may be missing (before any run).
  summary?: PromptSummary;
  // Which generated token is selected (its index, starting at 0).
  step: number;
  // A function to call when the user clicks a token, so the parent can move the step slider.
  onPickStep: (step: number) => void;
  // True while a run is generating, so the box can't be edited mid-run.
  disabled: boolean;
};

/**
 * Draw one prompt column. Takes in Props; returns the JSX for the column.
 * The `{ label, value, ... }: Props` syntax unpacks the props object into separate variables
 * (like writing `label = props["label"]` for each one).
 */
export default function PromptColumn({ label, value, onChange, summary, step, onPickStep, disabled }: Props) {
  // Everything inside return ( ... ) is JSX. Curly braces {...} inside JSX drop back into normal code.
  return (
    // <section> is a plain container; className="..." is how JSX sets an HTML class (used by styles.css).
    <section className="prompt-column">
      {/* The column heading, e.g. "A". {label} inserts the variable's value into the markup. */}
      <h3>{label}</h3>
      {/* The prompt input box. */}
      <textarea
        // Show the parent's copy of the text (this makes it a "controlled" input).
        value={value}
        // On every keystroke the browser gives us an event; event.target.value is the box's new text, which we pass up.
        onChange={(event) => onChange(event.target.value)}
        // Grey hint text shown while the box is empty.
        placeholder={`Prompt ${label} (leave empty to skip)`}
        // Make the box eight lines tall.
        rows={8}
        // Lock the box while generating.
        disabled={disabled}
      />
      {/* "summary && (...)" means: only draw the following block if summary exists (JSX's version of an if). */}
      {summary && (
        // A container for the run's results.
        <div className="output">
          {/* A small caption with the token counts. */}
          <div className="output-meta">
            {summary.n_prompt_tokens} prompt tokens · {summary.n_generated} generated
          </div>
          {/* The generated tokens, one clickable span each. */}
          <div className="token-stream">
            {/* slice(n) drops the prompt tokens (like tokens[n:] in Python); .map draws one <span> per remaining token,
                exactly like a list comprehension that produces markup: [make_span(tok, idx) for idx, tok in enumerate(...)]. */}
            {summary.tokens.slice(summary.n_prompt_tokens).map((tokenText, generatedIdx) => (
              <span
                // React needs a unique "key" for each item in a list so it can tell items apart between redraws.
                key={generatedIdx}
                // Give the selected token an extra "selected" class so styles.css highlights it.
                className={generatedIdx === step ? "token selected" : "token"}
                // Tooltip shown on hover.
                title={`step ${generatedIdx}`}
                // When clicked, tell the parent which step was picked.
                onClick={() => onPickStep(generatedIdx)}
              >
                {/* The token's text itself. */}
                {tokenText}
              </span>
            ))}
          </div>
        </div>
      )}
    </section>
  );
}
