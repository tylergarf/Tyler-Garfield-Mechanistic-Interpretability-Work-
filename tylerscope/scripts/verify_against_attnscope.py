"""Check mlxterp's attention against the hand-written forward pass in updated_summer_manual_foward/.

The summer repo re-implemented every Llama-3.2-3B layer by hand (attnscope/forward.py), so it is a
trusted reference: if mlxterp's attention maps match it, we can trust mlxterp for this model and
retire the hand-written code in this app.

Run from the tylerscope/ folder on Apple Silicon (both folders live side by side in this repo):
    python scripts/verify_against_attnscope.py
    python scripts/verify_against_attnscope.py --layers 0 7 14 27 --float32

Note: attnscope computes attention in float32, while the stock model runs in bf16, so small
differences that grow with depth are expected. To tell rounding apart from a real bug, run with
--float32: both passes then use float32 weights, and any difference left over (beyond 1e-3) is real.
"""

# First we'll import argparse for command-line options.
import argparse
# sys lets us add both repos to the import path.
import sys
# Path builds those paths relative to this script.
from pathlib import Path

# numpy for comparing the two sets of maps.
import numpy as np

# The tylerscope/ folder (one level above scripts/).
TYLERSCOPE_ROOT = Path(__file__).resolve().parents[1]
# The summer project's folder, which sits next to tylerscope/ in the same repo.
ATTNSCOPE_ROOT = TYLERSCOPE_ROOT.parent / "updated_summer_manual_foward"
# Make tylerscope's backend importable.
sys.path.insert(0, str(TYLERSCOPE_ROOT / "backend"))
# Make the attnscope package importable.
sys.path.insert(0, str(ATTNSCOPE_ROOT))

# MLX for converting attnscope's outputs.
import mlx.core as mx
# The hand-written reference forward pass.
from attnscope.forward import embed, layer_forward
# The engine that uses mlxterp.
from tylerscope.engine import MLXEngine

# The model attnscope was written for.
MODEL_ID = "mlx-community/Llama-3.2-3B-Instruct"
# The summer experiment's DICT prompt is a good realistic input; fall back to a short sentence.
DICT_PROMPT_PATH = ATTNSCOPE_ROOT / "prompts" / "dict.txt"
# Largest single-entry difference we still call a match when the model runs in bf16 (rounding builds up with depth).
BF16_TOLERANCE = 3e-2
# Largest single-entry difference we still call a match when both passes run in float32 (should be near zero).
FLOAT32_TOLERANCE = 1e-3


def main():
    """Compare attention maps layer by layer and print a pass/fail table."""
    # Read the command-line options.
    parser = argparse.ArgumentParser(description=__doc__)
    # Which layers to compare.
    parser.add_argument("--layers", type=int, nargs="+", default=[0, 7, 14, 21, 27])
    # Cast the model to float32 so both passes use the same precision (isolates rounding from real bugs).
    parser.add_argument("--float32", action="store_true")
    # Parse them.
    args = parser.parse_args()
    # Pick the tolerance that matches the precision we're running in.
    match_tolerance = FLOAT32_TOLERANCE if args.float32 else BF16_TOLERANCE

    # Load the model once through the engine (mlx_lm + mlxterp).
    engine = MLXEngine()
    # Load Llama-3.2-3B.
    engine.load(MODEL_ID)
    # attnscope needs the raw mlx_lm model and tokenizer, which the engine already holds.
    model = engine._model
    # Same for the tokenizer.
    tokenizer = engine._tokenizer
    # Optionally convert every floating-point weight to float32. mlxterp wraps this same model object,
    # so both the attnscope pass and the mlxterp pass see the float32 weights.
    if args.float32:
        # set_dtype only touches floating-point parameters.
        model.set_dtype(mx.float32)
    # Say which precision this run uses, since it changes what "close" means.
    print(f"Precision: {'float32 (both passes)' if args.float32 else 'bf16 model vs float32 attnscope'}; tolerance {match_tolerance}")

    # Use the DICT prompt if the summer repo is next to us.
    if DICT_PROMPT_PATH.exists():
        # Read it as plain text.
        prompt_text = DICT_PROMPT_PATH.read_text()
    # Otherwise use a short stand-in.
    else:
        # Any sentence works for a numeric comparison.
        prompt_text = "The quick brown fox jumps over the lazy dog."
    # attnscope.embed tokenizes with tokenizer.encode, so use the same ids for mlxterp.
    token_ids = [int(token_id) for token_id in tokenizer.encode(prompt_text)]
    # Report the size of the test.
    print(f"{'='*30} Comparing on {len(token_ids)} tokens {'='*30}")

    # Run attnscope's hand-written layers in order, keeping the attention of the layers we want.
    reference_attention = {}
    # Start from the token embeddings: (1, S, d_model).
    hidden = embed(model, tokenizer, prompt_text)
    # Walk every layer up to the deepest one requested.
    for layer_idx in range(max(args.layers) + 1):
        # One hand-written decoder block; returns the new residual stream and the attention probs.
        hidden, attention_curr = layer_forward(model, hidden, layer_idx)
        # Keep this layer's attention if it's one we compare.
        if layer_idx in args.layers:
            # (1, heads, S, S) -> (heads, S, S) as float32 numpy.
            reference_attention[layer_idx] = np.array(attention_curr.astype(mx.float32))[0]

    # Build a mask of the entries that can be non-zero (on or below the diagonal), so the averages
    # aren't diluted by the masked-out future positions, which are exactly 0 in both versions.
    seq_len = len(token_ids)
    # True on and below the diagonal.
    causal_mask = np.tril(np.ones((seq_len, seq_len), dtype=bool))

    # Count how many layers matched.
    n_matched = 0
    # Compare each requested layer.
    for layer_idx in args.layers:
        # mlxterp's version of the same layer, shape (heads, S, S).
        mlxterp_attention = engine.capture_layer(token_ids, layer_idx).attention
        # The reference version, same shape.
        attnscope_attention = reference_attention[layer_idx]
        # Absolute difference at every entry.
        abs_diff = np.abs(mlxterp_attention - attnscope_attention)
        # Worst single entry anywhere in the layer.
        max_diff = float(abs_diff.max())
        # Typical entry: mean over the causal (non-masked) entries of every head.
        mean_diff = float(abs_diff[:, causal_mask].mean())
        # For every head and every query row, which key gets the most attention in each version.
        top_keys_mlxterp = mlxterp_attention.argmax(axis=-1)
        # Same for the reference.
        top_keys_attnscope = attnscope_attention.argmax(axis=-1)
        # Share of (head, row) pairs where both versions agree on the top key. This is a stronger check
        # than one head's last row, which almost always points at token 0 (the attention sink).
        top_key_agreement = float((top_keys_mlxterp == top_keys_attnscope).mean()) * 100
        # A layer matches if its worst entry is within tolerance.
        layer_matches = max_diff < match_tolerance
        # Count it.
        n_matched += int(layer_matches)
        # Print one line per layer.
        print(
            f"[{'PASS' if layer_matches else 'FAIL'}] layer {layer_idx:>2}: max |diff| = {max_diff:.5f}, "
            f"mean |diff| = {mean_diff:.2e}, top key agrees on {top_key_agreement:.2f}% of (head, row) pairs"
        )

    # Summary line.
    print(f"{n_matched}/{len(args.layers)} layers match within {match_tolerance}")


# Only run main() when this file is executed directly.
if __name__ == "__main__":
    # Go.
    main()
