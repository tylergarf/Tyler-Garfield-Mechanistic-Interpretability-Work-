// VISUAL STUB: how much the attention block vs the MLP block writes into the residual stream.
//
// What arrives here (each is a Float32Array of length S, one number per token position):
//   attnOutNorm    the L2 norm (size) of the attention block's output at each position
//   mlpOutNorm     the L2 norm of the MLP block's output at each position
//   residPostNorm  the L2 norm of the residual stream after this layer
//
// Ideas for the real visual:
//   - Two line charts over token position (attention vs MLP), with the selected step marked.
//   - A ratio strip, mlp / (attn + mlp) per token, coloured and shown under the token text.
//   - The raw (S x d_model) tensors are available with ?full=true on the /mlp endpoint for
//     dimension-level views (e.g. the "one dominant dimension" effect from the summer run).

// First we'll import the Tensor type.
import type { Tensor } from "../api";

// The inputs this component expects.
type Props = {
  // Attention-output norms (missing while loading).
  attnOutNorm?: Tensor;
  // MLP-output norms.
  mlpOutNorm?: Tensor;
  // Residual-stream norms.
  residPostNorm?: Tensor;
  // The token position that matches the selected step.
  position: number;
  // True while the data is being fetched.
  loading: boolean;
};

/**
 * Draw the MLP panel (currently: three numbers at the selected position). Takes in Props; returns JSX.
 */
export default function MlpPanel({ attnOutNorm, mlpOutNorm, residPostNorm, position, loading }: Props) {
  // Until all three arrays are here, show a loading message.
  if (loading || !attnOutNorm || !mlpOutNorm || !residPostNorm) return <div className="panel">Loading MLP…</div>;
  // Keep the position inside the arrays in case the step is past this prompt's end.
  const safePosition = Math.min(position, attnOutNorm.data.length - 1);
  // Draw the stub panel.
  return (
    <div className="panel stub">
      {/* The orange "VISUAL STUB" label. */}
      <div className="stub-label">VISUAL STUB · attention vs MLP flow</div>
      {/* Which position we're reporting. */}
      <p>At position {safePosition}:</p>
      {/* A bulleted list of the three norms at that position. */}
      <ul>
        {/* Size of what the attention block wrote. */}
        <li>‖attn out‖ = {attnOutNorm.data[safePosition].toFixed(3)}</li>
        {/* Size of what the MLP block wrote. */}
        <li>‖MLP out‖ = {mlpOutNorm.data[safePosition].toFixed(3)}</li>
        {/* Size of the residual stream after the layer. */}
        <li>‖residual‖ = {residPostNorm.data[safePosition].toFixed(3)}</li>
      </ul>
      {/* TODO: chart these three series over every position. */}
    </div>
  );
}
