"""The models the app offers in its model picker.

Each entry is an MLX model on Hugging Face. "verified" means its attention capture
has been checked with scripts/verify_against_attnscope.py or scripts/smoke_test_mlxterp.py;
"untested" means it should load but nobody has confirmed the captured tensors yet.
"""

# First we'll import dataclass so each model entry is a small typed record instead of a loose dict.
from dataclasses import dataclass, asdict


@dataclass
class ModelSpec:
    """One model the user can pick.

    Takes in the Hugging Face id, a human-readable label, a rough memory footprint,
    and a status string. Exists so the frontend can show helpful labels and warnings.
    """

    # The Hugging Face repo id that mlx_lm.load() downloads.
    model_id: str
    # The friendly name shown in the model picker.
    label: str
    # Roughly how many GB of unified memory the weights take, so the UI can warn about big models.
    approx_gb: float
    # "verified" once the capture has been checked against a reference, otherwise "untested".
    status: str

    def to_dict(self) -> dict:
        """Return this spec as a plain dict so FastAPI can send it as JSON."""
        # asdict copies every field into a dict with the same names.
        return asdict(self)


# Next we'll list the models the app offers. The 3B Llama is the one the summer experiment
# (updated_summer_manual_foward/) used, so it is the model we can check against the hand-written attnscope forward pass.
SUPPORTED_MODELS = [
    # The exact model from the summer experiment (bf16 weights, about 6.4 GB).
    # Verified 2026-12-10: matches the hand-written attnscope pass in float32 on layers 0, 7, 14, 27.
    ModelSpec("mlx-community/Llama-3.2-3B-Instruct", "Llama 3.2 3B Instruct (bf16)", 6.4, "verified"),
    # A small 4-bit Llama that loads fast; it is the example model in mlxterp's own docs.
    # Verified 2026-12-10: passes all four smoke-test checks (rows sum to 1, causal, 32 query-head maps, full size).
    ModelSpec("mlx-community/Llama-3.2-1B-Instruct-4bit", "Llama 3.2 1B Instruct (4-bit)", 0.7, "verified"),
    # A different architecture family, to test how "universal" the capture really is.
    # Verified 2026-12-11: passes all five smoke-test checks, including rebuilding the attention output from the
    # captured weights (relative error 0.0007). Needs the head_dim workaround in engine.py (_add_missing_head_dim).
    ModelSpec("mlx-community/Qwen2.5-1.5B-Instruct-4bit", "Qwen 2.5 1.5B Instruct (4-bit)", 0.9, "verified"),
]


def find_model_spec(model_id: str) -> ModelSpec | None:
    """Look up a model by its id. Returns the ModelSpec, or None if the id isn't in the list."""
    # Walk the supported list looking for a matching id.
    for spec_curr in SUPPORTED_MODELS:
        # Return the first entry whose id matches exactly.
        if spec_curr.model_id == model_id:
            # Found it, so hand it back.
            return spec_curr
    # Nothing matched, so tell the caller the model is unknown.
    return None
