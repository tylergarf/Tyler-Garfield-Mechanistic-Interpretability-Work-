// The three sliders that choose what the visual panels show: which layer, which head, which generation step.
// This component holds no state of its own: it shows the parent's values and reports changes back up.

// The inputs this component expects from App.tsx.
type Props = {
  // Number of layers in the model (the layer slider goes 0..nLayers-1).
  nLayers: number;
  // Number of query heads (the head slider goes 0..nHeads-1).
  nHeads: number;
  // The largest generated-token index across all prompts.
  maxStep: number;
  // The currently selected layer.
  layer: number;
  // The currently selected head.
  head: number;
  // The currently selected step.
  step: number;
  // Called with the new layer when the layer slider moves.
  onLayer: (value: number) => void;
  // Called with the new head when the head slider moves.
  onHead: (value: number) => void;
  // Called with the new step when the step slider moves.
  onStep: (value: number) => void;
};

// The inputs for one labelled slider.
type SliderProps = {
  // Text shown above the slider.
  label: string;
  // The slider's current position.
  value: number;
  // The slider's maximum (its minimum is always 0).
  max: number;
  // Called with the new number when the slider moves.
  onChange: (value: number) => void;
};

/**
 * One labelled slider. Takes in SliderProps; returns the JSX.
 * It's a small helper component defined right before it's used, just like a small helper function.
 */
function Slider({ label, value, max, onChange }: SliderProps) {
  // Draw the label text and the slider stacked together.
  return (
    // Wrapping the slider in a <label> makes clicking the text focus the slider.
    <label className="slider">
      {/* "Layer: 14 / 27", with the current value in bold. */}
      <span>
        {label}: <strong>{value}</strong> / {max}
      </span>
      {/* type="range" is the browser's built-in slider. */}
      <input
        // Make it a slider.
        type="range"
        // Lowest value.
        min={0}
        // Highest value.
        max={max}
        // Current position (controlled by the parent).
        value={value}
        // The browser gives us the value as text, so Number(...) converts it to a number before passing it up.
        onChange={(event) => onChange(Number(event.target.value))}
      />
    </label>
  );
}

/**
 * The row of three sliders. Takes in Props; returns the JSX.
 */
export default function InspectorControls({ nLayers, nHeads, maxStep, layer, head, step, onLayer, onHead, onStep }: Props) {
  // Lay the three sliders out side by side.
  return (
    <div className="inspector-controls">
      {/* Layer slider: 0 up to the last layer. */}
      <Slider label="Layer" value={layer} max={nLayers - 1} onChange={onLayer} />
      {/* Head slider: 0 up to the last query head. */}
      <Slider label="Head" value={head} max={nHeads - 1} onChange={onHead} />
      {/* Step slider. Math.max(..., 0) guards against -1 if a prompt generated nothing. */}
      <Slider label="Step" value={step} max={Math.max(maxStep, 0)} onChange={onStep} />
    </div>
  );
}
