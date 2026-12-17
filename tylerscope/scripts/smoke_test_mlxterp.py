"""Smoke test: does mlxterp hand back what tylerscope's engine expects, for a given model?

Run from the tylerscope/ folder on Apple Silicon:
    python scripts/smoke_test_mlxterp.py
    python scripts/smoke_test_mlxterp.py --model mlx-community/Qwen2.5-1.5B-Instruct-4bit

It loads the model through MLXEngine, generates a few tokens, captures one layer, and prints
the shapes plus three sanity checks on the attention probabilities:
    1. every query row sums to 1 (it's a probability distribution),
    2. nothing is above the diagonal (no attention to future tokens),
    3. there is one map per QUERY head (not per key/value head),
and one check that the numbers are actually RIGHT, not just well-shaped:
    5. the weights reproduce the layer's real attention output: weights x values -> output projection
       must give back what the attention block produced in the stock forward pass.
and one check for value-weighted attention:
    6. the per-head contribution vectors (v_k W_O^h, measured by running the output projection on a
       zero-padded vector, as the engine does) rebuild the same attention output when weighted by attention
       and added up over keys and heads. That proves each head's slot and the bias handling are right.
If they all pass, the model can be marked "verified" in backend/tylerscope/models.py.
"""

# First we'll import argparse so the model and layer can be chosen from the command line.
import argparse
# sys lets us put the backend folder on the import path.
import sys
# time lets us report how long each expensive step takes.
import time
# Path builds the backend path relative to this script.
from pathlib import Path

# numpy for the sanity checks.
import numpy as np

# Make "import tylerscope" work without installing the package.
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "backend"))
# Now import the real engine.
from tylerscope.engine import MLXEngine, head_contribution_vectors

# Default model: the small 4-bit Llama loads fastest.
DEFAULT_MODEL = "mlx-community/Llama-3.2-1B-Instruct-4bit"
# Short prompt so the attention matrix is small enough to eyeball.
TEST_PROMPT = "List three facts about airline passenger growth in the 1950s."


def main():
    """Load, generate, capture, and print checks. Takes command-line args; returns nothing."""
    # Read the command-line options.
    parser = argparse.ArgumentParser(description=__doc__)
    # Which model to test.
    parser.add_argument("--model", default=DEFAULT_MODEL)
    # Which layer to capture.
    parser.add_argument("--layer", type=int, default=3)
    # Parse them.
    args = parser.parse_args()

    # Build the engine.
    engine = MLXEngine()
    # Time the load, since it may include a download.
    start = time.time()
    # Load the model.
    info = engine.load(args.model)
    # Stop the clock.
    stop = time.time()
    # Report the model's shape facts.
    print(f"{'='*30} MODEL {'='*30}")
    # Print the loaded info.
    print(f"{info}  (loaded in {stop - start:.1f}s)")

    # Generate a short answer.
    start = time.time()
    # Twenty tokens is plenty for a smoke test.
    generation = engine.generate(TEST_PROMPT, max_tokens=20, use_chat_template=True)
    # Stop the clock.
    stop = time.time()
    # Show what came out.
    print(f"{'='*30} GENERATION {'='*30}")
    # Prompt length, answer length, and timing.
    print(f"{len(generation.prompt_ids)} prompt tokens, {len(generation.generated_ids)} generated in {stop - start:.1f}s")
    # The answer text itself.
    print(f"Answer: {generation.output_text!r}")

    # Capture the chosen layer over prompt + answer.
    start = time.time()
    # One traced forward pass.
    capture = engine.capture_layer(generation.all_ids, args.layer)
    # Stop the clock.
    stop = time.time()
    # Report the shapes of everything captured.
    print(f"{'='*30} CAPTURE (layer {args.layer}, {stop - start:.2f}s) {'='*30}")
    # Walk each captured tensor by name.
    for name in ["attention", "attn_out", "mlp_out", "resid_post"]:
        # Print its shape and dtype.
        print(f"{name:>11}: shape {getattr(capture, name).shape}, dtype {getattr(capture, name).dtype}")

    # Shorter name for the attention array, shape (heads, S, S).
    attention = capture.attention
    # Number of tokens in the traced sequence.
    seq_len = len(generation.all_ids)

    # Check 1: every row should sum to 1.
    row_sums = attention.sum(axis=-1)
    # The worst row tells us how far off we are.
    worst_row_error = float(np.abs(row_sums - 1.0).max())
    # Report it.
    print(f"{'='*30} CHECKS {'='*30}")
    # Allow a little bf16 rounding.
    print(f"[{'PASS' if worst_row_error < 1e-2 else 'FAIL'}] rows sum to 1 (worst error {worst_row_error:.5f})")

    # Check 2: total attention placed on future tokens should be ~0.
    future_mask = np.triu(np.ones((seq_len, seq_len), dtype=bool), k=1)
    # Sum every above-diagonal entry over all heads.
    future_mass = float(attention[:, future_mask].sum())
    # Report it.
    print(f"[{'PASS' if future_mass < 1e-3 else 'FAIL'}] causal (attention on future tokens = {future_mass:.6f})")

    # Check 3: one map per query head.
    heads_ok = attention.shape[0] == info.n_heads
    # Report it.
    print(f"[{'PASS' if heads_ok else 'FAIL'}] {attention.shape[0]} maps for {info.n_heads} query heads ({info.n_kv_heads} KV heads)")
    # Also confirm the matrix covers the whole sequence.
    print(f"[{'PASS' if attention.shape[1:] == (seq_len, seq_len) else 'FAIL'}] matrix is {seq_len}x{seq_len}")

    # Check 5: do the weights reproduce the layer's real attention output?
    # MLX itself, for the trace input and the output projection.
    import mlx.core as mx
    # Trace again so we can read this layer's value projection (v_proj) output.
    with engine._interp_model.trace(mx.array([generation.all_ids])) as trace:
        # Nothing to save explicitly; the trace records every module's output.
        pass
    # Find the recorded value-projection output for this layer (key names include a model-specific prefix).
    value_keys = [key for key in trace.activations if key.endswith(f"layers.{args.layer}.self_attn.v_proj")]
    # Values: (S, n_kv_heads * head_dim) as float32.
    values = np.array(trace.activations[value_keys[0]].astype(mx.float32))[0]
    # Size of one head, from the values' width.
    head_dim = values.shape[1] // info.n_kv_heads
    # Split into key/value heads: (n_kv_heads, S, head_dim).
    values_by_head = values.reshape(seq_len, info.n_kv_heads, head_dim).transpose(1, 0, 2)
    # Grouped-query attention: each key/value head serves n_heads / n_kv_heads query heads, in order.
    values_per_query_head = np.repeat(values_by_head, info.n_heads // info.n_kv_heads, axis=0)
    # Mix the values with the captured weights: (n_heads, S, head_dim).
    mixed = attention @ values_per_query_head
    # Put the heads back side by side: (S, n_heads * head_dim).
    heads_joined = mixed.transpose(1, 0, 2).reshape(seq_len, info.n_heads * head_dim)
    # Run the layer's own output projection on it.
    output_projection = engine._model.layers[args.layer].self_attn.o_proj
    # Back to numpy as float32.
    rebuilt = np.array(output_projection(mx.array(heads_joined)).astype(mx.float32))
    # The attention block's real output from the stock forward pass (captured by the engine).
    actual = capture.attn_out
    # Relative error: size of the difference compared with the size of the real output.
    relative_error = float(np.linalg.norm(rebuilt - actual) / np.linalg.norm(actual))
    # A few percent allows for bf16 / 4-bit rounding; a wrong head layout or position encoding gives far more.
    print(f"[{'PASS' if relative_error < 0.05 else 'FAIL'}] weights reproduce the attention output (relative error {relative_error:.4f})")

    # Check 6: do the engine's per-head contribution vectors add back up to the attention output?
    # Start from zero and add every head's part: sum over keys of A_h[q, k] * (v_k W_O^h).
    rebuilt_from_heads = np.zeros_like(actual)
    # One head at a time, exactly as the engine measures contribution sizes.
    for head in range(info.n_heads):
        # What each token would write through this head: (S, d_model).
        contributions = head_contribution_vectors(output_projection, values, head, info.n_heads, info.n_kv_heads)
        # Weight by this head's attention and add up over keys: (S, S) @ (S, d_model).
        rebuilt_from_heads += attention[head] @ contributions
    # Add the output projection's bias back once (zero for Llama and Qwen, which have none).
    rebuilt_from_heads += np.array(output_projection(mx.zeros((1, info.n_heads * head_dim), dtype=mx.float32)).astype(mx.float32))
    # Relative error against the real attention output.
    per_head_error = float(np.linalg.norm(rebuilt_from_heads - actual) / np.linalg.norm(actual))
    # Same tolerance as check 5.
    print(f"[{'PASS' if per_head_error < 0.05 else 'FAIL'}] per-head contributions rebuild the attention output (relative error {per_head_error:.4f})")
    # Show the effect on one row: the sink's share before and after value-weighting, for head 0 at the last token.
    sizes = np.linalg.norm(head_contribution_vectors(output_projection, values, 0, info.n_heads, info.n_kv_heads), axis=-1)
    # Raw attention row and its value-weighted version.
    last_row = attention[0, -1]
    # Weight and rescale.
    weighted_row = last_row * sizes / (last_row * sizes).sum()
    # Report the sink's share both ways.
    print(f"       head 0, last token: sink gets {last_row[0]:.3f} of the attention but {weighted_row[0]:.3f} of the contribution")


# Only run main() when this file is executed directly.
if __name__ == "__main__":
    # Go.
    main()

