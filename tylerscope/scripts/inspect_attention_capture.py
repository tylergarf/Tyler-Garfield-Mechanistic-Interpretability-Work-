"""Diagnose why mlxterp captures attention weights for one model but not another.

Run from the tylerscope/ folder on Apple Silicon:
    python scripts/inspect_attention_capture.py
    python scripts/inspect_attention_capture.py --model mlx-community/Qwen2.5-1.5B-Instruct-4bit

For a model that works (Llama 3.2 1B, verified) and the model being checked, it prints side by side:
    1. the library versions,
    2. the class of the attention module inside layer 0 and what's inside it,
    3. what get_attention_patterns returns (how many layers, which keys, what shape),
    4. which recorded activations mention attention, with their shapes.
Comparing the two shows where mlxterp's attention capture stops working for the second model.
"""

# First we'll import argparse so the models can be chosen from the command line.
import argparse
# importlib.metadata reads installed package versions.
from importlib import metadata

# MLX, for loading models and building inputs.
import mlx.core as mx
# mlx_lm loads models and tokenizers from Hugging Face.
from mlx_lm import load
# mlxterp's hookable wrapper.
from mlxterp import InterpretableModel
# mlxterp's attention extraction helper (the call that came back empty for Qwen).
from mlxterp.visualization import get_attention_patterns

# The verified reference model.
REFERENCE_MODEL = "mlx-community/Llama-3.2-1B-Instruct-4bit"
# The model to check by default.
DEFAULT_MODEL = "mlx-community/Qwen2.5-1.5B-Instruct-4bit"
# A short input keeps the printed shapes small.
TEST_TEXT = "The cat sat on the mat because it was warm."


def describe_shape(value) -> str:
    """Return a short description of a captured value's shape (handles arrays, tuples and anything else)."""
    # MLX and numpy arrays have a shape.
    if hasattr(value, "shape"):
        # e.g. "(1, 32, 12, 12)".
        return str(tuple(value.shape))
    # Tuples/lists: describe each item.
    if isinstance(value, (tuple, list)):
        # e.g. "tuple[(1, 12, 2048), None]".
        return f"{type(value).__name__}[{', '.join(describe_shape(item) for item in value)}]"
    # Anything else: just its type.
    return type(value).__name__


def inspect_model(model_id: str) -> None:
    """Load one model, trace TEST_TEXT, and print everything relevant to attention capture."""
    # Banner naming the model.
    print(f"\n{'='*30} {model_id} {'='*30}")
    # Load the model and tokenizer.
    model, tokenizer = load(model_id)
    # Wrap it with mlxterp.
    interp_model = InterpretableModel(model, tokenizer=tokenizer)

    # 2. The attention module inside layer 0.
    attention_module = model.layers[0].self_attn
    # Its class name differs between architectures (e.g. llama.Attention vs qwen2.Attention).
    print(f"Layer 0 attention module: {type(attention_module).__module__}.{type(attention_module).__name__}")
    # Its child modules and settings, which show how it's built (e.g. q_proj/k_proj/v_proj/o_proj, rope).
    child_names = [name for name in vars(attention_module) if not name.startswith("_")]
    # Print them.
    print(f"  attributes: {child_names}")

    # Encode the test text into token ids (shape (1, S)), the same way the engine traces ids.
    input_ids = mx.array([tokenizer.encode(TEST_TEXT)])
    # Report the sequence length, which the attention maps should match.
    print(f"Sequence length: {input_ids.shape[1]} tokens")
    # Trace once with nothing saved explicitly, as mlxterp's attention guide does.
    with interp_model.trace(input_ids) as trace:
        # Nothing to do inside; the trace records activations by itself.
        pass

    # 3. What get_attention_patterns returns.
    patterns = get_attention_patterns(trace)
    # How many layers came back, and which keys.
    print(f"get_attention_patterns: {type(patterns).__name__} with {len(patterns)} entries; keys {sorted(patterns.keys(), key=str)[:8]}")
    # Show the shape of the first entry, if there is one.
    if len(patterns) > 0:
        # First key.
        first_key = sorted(patterns.keys(), key=str)[0]
        # Its shape: should be (batch, heads, S, S).
        print(f"  first entry {first_key!r}: shape {describe_shape(patterns[first_key])}")

    # 4. Recorded activations that mention attention.
    activation_keys = list(getattr(trace, "activations", {}).keys())
    # Total number recorded.
    print(f"trace.activations: {len(activation_keys)} entries in total")
    # Keep only keys about attention, for layer 0, to keep the output short.
    attention_keys = [key for key in activation_keys if ("attn" in key or "attention" in key) and (".0." in key or key.endswith(".0"))]
    # Print each with its shape.
    for key in attention_keys[:15]:
        # e.g. "model.model.layers.0.self_attn: (1, 12, 2048)".
        print(f"  {key}: {describe_shape(trace.activations[key])}")
    # Say so if nothing matched.
    if not attention_keys:
        # Nothing about attention was recorded for layer 0.
        print("  (no layer-0 activations mention attention)")


def main():
    """Print library versions, then inspect the reference model and the model being checked."""
    # Read the command-line options.
    parser = argparse.ArgumentParser(description=__doc__)
    # The model to check.
    parser.add_argument("--model", default=DEFAULT_MODEL)
    # Parse them.
    args = parser.parse_args()

    # 1. Library versions, since behaviour can change between releases.
    print(f"{'='*30} VERSIONS {'='*30}")
    # Walk the relevant packages.
    for package in ["mlx", "mlx-lm", "mlxterp"]:
        # Print each installed version (or say it's missing).
        try:
            # Installed version.
            print(f"{package}: {metadata.version(package)}")
        except metadata.PackageNotFoundError:
            # Not installed under that name.
            print(f"{package}: not found")

    # The verified model first, as the "what working looks like" reference.
    inspect_model(REFERENCE_MODEL)
    # Then the model being checked.
    inspect_model(args.model)


# Only run main() when this file is executed directly.
if __name__ == "__main__":
    # Go.
    main()
