"""VISUAL STUBS: derived numbers for the panels we haven't built yet.

The raw tensors already reach the frontend through app.py. These functions are where we'll
turn them into the smaller summaries the visual panels will draw. Each one documents what
it takes in and what it should return; for now each returns a "stub" marker so the frontend
can show a placeholder.

Every function receives LayerCapture objects, one per prompt, captured from the same layer.
Shapes (S = number of tokens in that prompt's full sequence, which differs per prompt):
    capture.attention   (n_heads, S, S)
    capture.attn_out    (S, d_model)
    capture.mlp_out     (S, d_model)
    capture.resid_post  (S, d_model)
"""

# First we'll import numpy, which every real implementation here will use.
import numpy as np

# Import the capture type for the type hints.
from .engine import LayerCapture


def stub_response(name: str, plan: str) -> dict:
    """Return the standard placeholder dict that tells the frontend "not built yet"."""
    # The frontend checks for status == "stub" and shows the plan text instead of a chart.
    return {"status": "stub", "visual": name, "plan": plan}


def compare_heads(captures: list[LayerCapture], n_prompt_tokens: list[int]) -> dict:
    """VISUAL STUB: score how differently each head behaves across the prompts.

    Takes in one capture per prompt (same layer) and each prompt's prompt length.
    Should return something like {"scores": [[...n_heads...] per prompt pair]}.

    Because prompts have different tokens at each position, compare by DISTANCE rather than
    position: for each head, measure how much attention lands 0, 1, 2, ... tokens back
    (a "lag profile"), then compare the lag profiles between prompts.
    """
    # TODO: compute a per-head lag profile for each capture, then a distance between prompts.
    return stub_response("compare_heads", "Per-head lag profiles compared across prompts.")


def mlp_flow(captures: list[LayerCapture]) -> dict:
    """VISUAL STUB: summarise how much the attention and MLP blocks write into the residual stream.

    Takes in one capture per prompt (same layer). Should return, per prompt, per-token norms of
    attn_out, mlp_out and resid_post so the panel can show which block dominates at each token.
    """
    # TODO: per-token L2 norms already come back from the /mlp endpoint; decide on the chart here.
    return stub_response("mlp_flow", "Attention vs MLP contribution to the residual stream, per token.")


def per_token_norms(activation: np.ndarray) -> np.ndarray:
    """Return the L2 norm of each token's vector, shape (S,). Used by the /mlp endpoint today."""
    # Norm along the model-width axis leaves one number per token.
    return np.linalg.norm(activation, axis=-1)
