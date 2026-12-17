// VISUAL STUB: compare heads across the prompts for one layer.
// The backend endpoint (/compare) is also a stub; see backend/tylerscope/visuals.py::compare_heads.

// First we'll import React's useState (remembered value) and useEffect (run code when inputs change).
import { useEffect, useState } from "react";
// Next we'll import our API functions.
import { api } from "../api";

// The inputs this component expects.
type Props = {
  // Which run to compare.
  runId: string;
  // Which layer to compare.
  layer: number;
};

/**
 * Fetch the comparison for this run and layer and show the stub's plan text. Takes in Props; returns JSX.
 */
export default function HeadComparePanel({ runId, layer }: Props) {
  // The text to display, starting as "Loading…".
  const [panelText, setPanelText] = useState<string>("Loading…");

  // Whenever the run or layer changes, fetch the comparison again.
  useEffect(() => {
    // Flag that lets a stale request (from a layer the user already left) ignore its result.
    let cancelled = false;
    // Ask the backend for the comparison.
    api
      .compare(runId, layer)
      .then((response) => {
        // Ignore stale results.
        if (cancelled) return;
        // While the backend is a stub, show its plan; later this is where real data gets stored.
        setPanelText(response.status === "stub" ? response.plan : "Ready");
      })
      .catch((error: Error) => {
        // Ignore stale errors.
        if (cancelled) return;
        // Show the error message in the panel.
        setPanelText(error.message);
      });
    // Cleanup: when the inputs change again, mark this request as stale.
    return () => {
      // Results from this request will now be ignored.
      cancelled = true;
    };
    // Re-run only when the run or layer changes.
  }, [runId, layer]);

  // Draw the stub panel across the full width of the page.
  return (
    <div className="panel stub wide">
      {/* The orange "VISUAL STUB" label, including the layer number. */}
      <div className="stub-label">VISUAL STUB · head comparison across prompts (layer {layer})</div>
      {/* The plan text (or an error). */}
      <p>{panelText}</p>
      {/* TODO: an n_heads x prompt-pair heatmap of how differently each head behaves. */}
    </div>
  );
}
