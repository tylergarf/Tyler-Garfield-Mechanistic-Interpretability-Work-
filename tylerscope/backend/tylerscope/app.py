"""The FastAPI web server that the React frontend talks to.

Start it from the backend/ folder:
    uvicorn tylerscope.app:app --reload --port 8000          (real model, Apple Silicon)
    TYLERSCOPE_FAKE=1 uvicorn tylerscope.app:app --reload     (fake data, any machine)

Endpoints (all under /api):
    GET  /health                                         is the server up, and is it in fake mode?
    GET  /models                                         the model picker list + which model is loaded
    POST /models/load                                    load a model
    POST /runs                                           generate for up to 3 prompts, return tokens + text
    GET  /runs/{run_id}                                  the same summary again
    GET  /runs/{run_id}/prompts/{p}/layers/{L}/attention one head's (S x S) map, or all heads
    GET  /runs/{run_id}/prompts/{p}/layers/{L}/mlp       per-token norms of attn / MLP / residual
    GET  /runs/{run_id}/prompts/{p}/layers/{L}/camera    A, baseline B', surprise S, lag profile, camera picks
    POST /runs/{run_id}/scan                             start a token-ranking scan over every layer x head
    GET  /scans/{job_id}                                 scan progress, and the rankings once done
    GET  /runs/{run_id}/layers/{L}/compare               VISUAL STUB: cross-prompt head comparison

Tensors are sent as base64-encoded float32 bytes plus a shape, which is far smaller and faster
than a JSON list of numbers; the frontend turns them back into a Float32Array.
"""

# First we'll import the standard-library pieces.
import base64
# os lets us read the TYLERSCOPE_FAKE switch from the environment.
import os

# numpy for array conversion.
import numpy as np
# FastAPI builds the web server; HTTPException sends error codes back to the browser.
from fastapi import FastAPI, HTTPException
# CORS lets the Vite dev server (a different port) call this server from the browser.
from fastapi.middleware.cors import CORSMiddleware
# pydantic models describe (and validate) the JSON bodies the frontend sends.
from pydantic import BaseModel, Field

# Our own modules.
from .engine import AttentionCaptureError, FakeEngine, MLXEngine
from .models import SUPPORTED_MODELS, find_model_spec
from .runs import RunStore
from . import visuals
# The attention camera: baseline, surprise, kernels and camera picks (all the maths lives there).
from . import camera
# asdict turns each CameraPick dataclass into a plain dict for JSON.
from dataclasses import asdict
# The token-ranking scan (background job).
from . import scan
# Threads run the scan in the background.
import threading

# Decide which engine to use: fake mode is on when TYLERSCOPE_FAKE is set to "1".
FAKE_MODE = os.environ.get("TYLERSCOPE_FAKE") == "1"
# Most prompts a single run can compare.
MAX_PROMPTS = 3
# Upper limit on generated tokens, to keep captured attention maps a manageable size.
MAX_TOKENS_LIMIT = 300

# Build the engine once; it holds the loaded model for the life of the server.
engine = FakeEngine() if FAKE_MODE else MLXEngine()
# Build the run store once too.
run_store = RunStore()
# And the scan-job store.
scan_store = scan.ScanStore()

# Create the FastAPI app.
app = FastAPI(title="tylerscope")
# Allow the Vite dev server origins to call us (only localhost; this app is local-only).
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173", "http://127.0.0.1:5173"],  # Vite's default dev port
    allow_methods=["*"],  # GET and POST are all we use, but there's no harm allowing the rest locally
    allow_headers=["*"],  # lets the browser send Content-Type: application/json
)


def encode_array(array: np.ndarray) -> dict:
    """Pack a numpy array as {"shape", "dtype", "data_b64"} for fast transfer to the browser."""
    # Make sure the data is little-endian float32 and laid out contiguously in memory.
    array = np.ascontiguousarray(array, dtype="<f4")
    # Base64-encode the raw bytes so they fit inside JSON.
    data_b64 = base64.b64encode(array.tobytes()).decode("ascii")
    # Send the shape alongside so the frontend knows how to index the flat buffer.
    return {"shape": list(array.shape), "dtype": "float32", "data_b64": data_b64}


class LoadModelRequest(BaseModel):
    """Body of POST /models/load."""

    # Which model to load.
    model_id: str


class CreateRunRequest(BaseModel):
    """Body of POST /runs."""

    # Which model to run.
    model_id: str
    # One to three prompts (empty strings are dropped).
    prompts: list[str] = Field(min_length=1, max_length=MAX_PROMPTS)
    # How many tokens to generate per prompt.
    max_tokens: int = Field(default=100, ge=1, le=MAX_TOKENS_LIMIT)
    # Wrap prompts in the model's chat template (recommended for Instruct models).
    use_chat_template: bool = True


def get_run_or_404(run_id: str):
    """Return the stored run, or raise a 404 the frontend can show."""
    # Look the run up.
    run = run_store.get_run(run_id)
    # Unknown (or evicted) runs can't be inspected.
    if run is None:
        # Tell the browser it's gone.
        raise HTTPException(status_code=404, detail="Run not found. It may have been evicted; run again.")
    # Return the run.
    return run


def get_layer_capture(run, prompt_idx: int, layer_idx: int):
    """Return the capture for (run, prompt, layer), computing it on a cache miss."""
    # Reject prompt indexes outside the run.
    if not 0 <= prompt_idx < len(run.generations):
        # 400 = the request itself was wrong.
        raise HTTPException(status_code=400, detail=f"prompt index must be 0..{len(run.generations) - 1}")
    # Reject layer indexes outside the model.
    if not 0 <= layer_idx < run.model_info.n_layers:
        # Same kind of error.
        raise HTTPException(status_code=400, detail=f"layer must be 0..{run.model_info.n_layers - 1}")
    # Captures only make sense for the model that produced the run.
    if engine.model_id != run.model_info.model_id:
        # Ask the user to reload instead of silently tracing with the wrong weights.
        raise HTTPException(status_code=409, detail="A different model is loaded now; re-run to inspect.")
    # Try the cache first.
    capture = run_store.get_layer(run.run_id, prompt_idx, layer_idx)
    # On a miss, run one traced forward pass over prompt + answer.
    if capture is None:
        # Trace the exact token ids that were generated.
        try:
            # One traced forward pass.
            capture = engine.capture_layer(run.generations[prompt_idx].all_ids, layer_idx)
        # mlxterp couldn't capture attention for this model: show the reason in the browser (422 = valid request, can't process).
        except AttentionCaptureError as error:
            # The message names the layer, the model, and the diagnostic script to run.
            raise HTTPException(status_code=422, detail=str(error))
        # Keep it for the next request.
        run_store.put_layer(run.run_id, prompt_idx, layer_idx, capture)
    # Return the capture.
    return capture


@app.get("/api/health")
def health():
    """Tell the frontend the server is up and whether it's serving fake data."""
    # Include the loaded model so the UI can show it.
    return {"ok": True, "fake_mode": FAKE_MODE, "loaded_model": engine.model_id}


@app.get("/api/models")
def list_models():
    """Return the model picker list and the currently loaded model id."""
    # In fake mode, offer only the fake model so there's no confusion.
    if FAKE_MODE:
        # A single entry describing the fake model.
        model_dicts = [{"model_id": engine.model_id, "label": "Fake tiny model (UI testing)", "approx_gb": 0.0, "status": "fake"}]
    # Otherwise offer the real list.
    else:
        # Convert each spec to a dict for JSON.
        model_dicts = [spec.to_dict() for spec in SUPPORTED_MODELS]
    # Send both pieces.
    return {"models": model_dicts, "loaded_model": engine.model_id}


@app.post("/api/models/load")
def load_model(request: LoadModelRequest):
    """Load the requested model and return its shape facts."""
    # Only allow models from our list (or the fake one), so the UI can't download anything arbitrary.
    if not FAKE_MODE and find_model_spec(request.model_id) is None:
        # Unknown id.
        raise HTTPException(status_code=400, detail="Model is not in SUPPORTED_MODELS.")
    # Load it (this can take a while the first time, while weights download).
    model_info = engine.load(request.model_id)
    # Send the facts back as a dict.
    return vars(model_info)


@app.post("/api/runs")
def create_run(request: CreateRunRequest):
    """Generate an answer for every non-empty prompt, store the run, and return its summary."""
    # Drop empty prompt boxes so the user can compare just one or two prompts.
    prompts = [prompt for prompt in request.prompts if prompt.strip()]
    # There must be at least one real prompt.
    if not prompts:
        # Nothing to run.
        raise HTTPException(status_code=400, detail="Enter at least one prompt.")
    # Make sure the requested model is the loaded one.
    load_model(LoadModelRequest(model_id=request.model_id))
    # Collect one Generation per prompt.
    generations = []
    # Generate for each prompt in column order.
    for prompt_text in prompts:
        # Greedy generation, so results are reproducible.
        generations.append(engine.generate(prompt_text, request.max_tokens, request.use_chat_template))
    # Store the finished run.
    run = run_store.add_run(engine.info, prompts, generations, request.max_tokens, request.use_chat_template)
    # Return its summary (tokens and text, no tensors).
    return run.summary()


@app.get("/api/runs/{run_id}")
def get_run(run_id: str):
    """Return a stored run's summary."""
    # Look it up (404 if missing) and summarise it.
    return get_run_or_404(run_id).summary()


@app.get("/api/runs/{run_id}/prompts/{prompt_idx}/layers/{layer_idx}/attention")
def get_attention(run_id: str, prompt_idx: int, layer_idx: int, head: int | None = None):
    """Return one head's attention map (S x S), or all heads (n_heads x S x S) if head is omitted."""
    # Find the run.
    run = get_run_or_404(run_id)
    # Get (or compute) this layer's capture.
    capture = get_layer_capture(run, prompt_idx, layer_idx)
    # If a head was requested, check it exists.
    if head is not None and not 0 <= head < capture.attention.shape[0]:
        # Out of range.
        raise HTTPException(status_code=400, detail=f"head must be 0..{capture.attention.shape[0] - 1}")
    # Pick either the one head or every head.
    attention = capture.attention if head is None else capture.attention[head]
    # Send it, plus the prompt length so the frontend can map a generation step to a query row
    # (step t was predicted from position n_prompt_tokens - 1 + t).
    return {
        "attention": encode_array(attention),
        "n_prompt_tokens": len(run.generations[prompt_idx].prompt_ids),
    }


@app.get("/api/runs/{run_id}/prompts/{prompt_idx}/layers/{layer_idx}/mlp")
def get_mlp(run_id: str, prompt_idx: int, layer_idx: int, full: bool = False):
    """Return per-token L2 norms of the attention output, MLP output and residual stream.

    With full=true, also return the raw (S x d_model) tensors (large: ~7 MB each for 600 tokens on the 3B).
    """
    # Find the run.
    run = get_run_or_404(run_id)
    # Get (or compute) this layer's capture.
    capture = get_layer_capture(run, prompt_idx, layer_idx)
    # Build the norm summary that the MLP panel stub receives.
    response = {
        "attn_out_norm": encode_array(visuals.per_token_norms(capture.attn_out)),
        "mlp_out_norm": encode_array(visuals.per_token_norms(capture.mlp_out)),
        "resid_post_norm": encode_array(visuals.per_token_norms(capture.resid_post)),
    }
    # Add the raw tensors only when asked, since they are large.
    if full:
        # Raw attention-block output.
        response["attn_out"] = encode_array(capture.attn_out)
        # Raw MLP output.
        response["mlp_out"] = encode_array(capture.mlp_out)
        # Raw residual stream.
        response["resid_post"] = encode_array(capture.resid_post)
    # Send it.
    return response


@app.get("/api/runs/{run_id}/layers/{layer_idx}/compare")
def compare_layer(run_id: str, layer_idx: int):
    """VISUAL STUB: cross-prompt head comparison for one layer (see visuals.compare_heads)."""
    # Find the run.
    run = get_run_or_404(run_id)
    # Capture this layer for every prompt in the run.
    captures = []
    # Walk the prompts in column order.
    for prompt_idx in range(len(run.generations)):
        # Get (or compute) this prompt's capture.
        captures.append(get_layer_capture(run, prompt_idx, layer_idx))
    # Each prompt's prompt length, for mapping positions to generation steps.
    n_prompt_tokens = [len(generation.prompt_ids) for generation in run.generations]
    # Hand everything to the (stub) comparison.
    return visuals.compare_heads(captures, n_prompt_tokens)


def build_camera_settings(
    lam: float,
    kernel_length: int,
    min_tap_proportion: float,
    kernel_type: str,
    generated_rows_only: bool,
    search_mode: str,
    top_n: int,
    pattern_end_fraction: float,
) -> camera.CameraSettings:
    """Check every camera setting and bundle them into a CameraSettings. Raises a 400 on a bad value.

    Shared by the /camera endpoint and the token-ranking scan, so both accept exactly the same settings.
    """
    # First we'll check every setting, so a bad value gets a clear message instead of a crash.
    if not 0.0 <= lam <= 1.0:
        # Lambda is a blend weight, so it must be between 0 and 1.
        raise HTTPException(status_code=400, detail="lam must be between 0 and 1")
    # Kernels need a centre tap, so only odd lengths from 3 to 11 are allowed.
    if kernel_length not in (3, 5, 7, 9, 11):
        # Reject anything else.
        raise HTTPException(status_code=400, detail="kernel_length must be 3, 5, 7, 9 or 11")
    # The evidence proportion is a fraction of the kernel's taps.
    if not 0.0 <= min_tap_proportion <= 1.0:
        # Reject values outside 0..1.
        raise HTTPException(status_code=400, detail="min_tap_proportion must be between 0 and 1")
    # Only the three kernel shapes or "any" are allowed.
    if kernel_type not in camera.KERNEL_KINDS + ["any"]:
        # Reject unknown shapes.
        raise HTTPException(status_code=400, detail=f"kernel_type must be one of {camera.KERNEL_KINDS + ['any']}")
    # Two search modes exist.
    if search_mode not in ("map", "row"):
        # Reject anything else.
        raise HTTPException(status_code=400, detail="search_mode must be 'map' or 'row'")
    # Between one and five camera boxes.
    if not 1 <= top_n <= 5:
        # Reject out-of-range counts.
        raise HTTPException(status_code=400, detail="top_n must be between 1 and 5")
    # The pattern-end threshold is a fraction of the pick's score.
    if not 0.0 <= pattern_end_fraction <= 1.0:
        # Reject values outside 0..1.
        raise HTTPException(status_code=400, detail="pattern_end_fraction must be between 0 and 1")

    # All good: bundle them into one record.
    return camera.CameraSettings(
        lam=lam,
        kernel_length=kernel_length,
        min_tap_proportion=min_tap_proportion,
        kernel_type=kernel_type,
        generated_rows_only=generated_rows_only,
        search_mode=search_mode,
        top_n=top_n,
        pattern_end_fraction=pattern_end_fraction,
    )


@app.get("/api/runs/{run_id}/prompts/{prompt_idx}/layers/{layer_idx}/camera")
def get_camera(
    run_id: str,
    prompt_idx: int,
    layer_idx: int,
    head: int,
    step: int = 0,
    lam: float = 0.01,
    kernel_length: int = 5,
    min_tap_proportion: float = 0.6,
    kernel_type: str = "any",
    generated_rows_only: bool = True,
    search_mode: str = "map",
    top_n: int = 1,
    pattern_end_fraction: float = 0.25,
    value_weighted: bool = False,
):
    """Run the attention camera on one head's map and return everything the three cards draw.

    All maths happens in camera.run_camera; this function only checks the settings, runs it, and
    packs the arrays for the browser. See docs/attention_camera_design.md for every setting.
    """
    # Check every setting and bundle them (shared with the token-ranking scan).
    settings = build_camera_settings(lam, kernel_length, min_tap_proportion, kernel_type, generated_rows_only, search_mode, top_n, pattern_end_fraction)

    # Find the run (404 if it's gone).
    run = get_run_or_404(run_id)
    # Get (or compute) this layer's capture.
    capture = get_layer_capture(run, prompt_idx, layer_idx)
    # Check the head exists.
    if not 0 <= head < capture.attention.shape[0]:
        # Out of range.
        raise HTTPException(status_code=400, detail=f"head must be 0..{capture.attention.shape[0] - 1}")
    # This head's (S x S) attention map, as float64 so the log and averages are computed precisely.
    raw_attention = capture.attention[head].astype(np.float64)
    # This head's contribution size for every key: (S,).
    contribution_sizes = capture.contribution_sizes[head].astype(np.float64)
    # Attention source toggle: value-weighted shares replace raw attention for EVERY card (decided: whole pipeline).
    attention, row_totals = camera.attention_for_source(raw_attention, contribution_sizes, value_weighted)
    # The prompt length, which sets where the generation rows start.
    n_prompt_tokens = len(run.generations[prompt_idx].prompt_ids)
    # The row that predicted the selected step's token (used by search mode "row").
    selected_row = n_prompt_tokens - 1 + step

    # Run the whole camera pipeline.
    result = camera.run_camera(attention, n_prompt_tokens, settings, selected_row=selected_row)

    # Pack everything for the browser: three maps, the lag profile, the picks and the colour ranges.
    response = {
        # Which source the maps were built from.
        "value_weighted": value_weighted,
        # The map every card draws: raw attention, or value-weighted shares.
        "attention": encode_array(attention),
        "baseline": encode_array(result.baseline),
        "surprise": encode_array(result.surprise),
        "lag_profile": encode_array(result.lag_profile.values),
        # Rows behind each lag's average (sent as floats so it uses the same decoder).
        "rows_per_lag": encode_array(result.lag_profile.rows_per_lag.astype(np.float32)),
        # 1.0 where the lag used its own average, 0.0 where it used the pooled tail.
        "trusted_lags": encode_array(result.lag_profile.trusted.astype(np.float32)),
        "pooled_value": result.lag_profile.pooled_value,
        # Each pick as a plain dict: rank, kind, q, k, score, valid_taps, box, extent.
        "picks": [asdict(pick) for pick in result.picks],
        "min_taps": result.min_taps,
        "kernel_length": kernel_length,
        "search_rows": result.search_rows,
        "selected_row": selected_row,
        "n_prompt_tokens": n_prompt_tokens,
        "main_max": result.main_max,
        "surprise_max": result.surprise_max,
    }
    # In value-weighted mode, also send what the hover readout needs to show why a cell went up or down.
    if value_weighted:
        # The original attention weights.
        response["raw_attention"] = encode_array(raw_attention)
        # ||v_k W_O^h|| for every key.
        response["contribution_sizes"] = encode_array(contribution_sizes)
        # Total size of the pieces each row wrote.
        response["row_totals"] = encode_array(row_totals)
    # Send it.
    return response


@app.post("/api/runs/{run_id}/scan")
def start_scan(
    run_id: str,
    step: int = 0,
    lam: float = 0.01,
    kernel_length: int = 5,
    min_tap_proportion: float = 0.6,
    kernel_type: str = "any",
    generated_rows_only: bool = True,
    search_mode: str = "map",
    top_n: int = 1,
    pattern_end_fraction: float = 0.25,
    value_weighted: bool = False,
):
    """Start a background scan that counts camera centres over every layer x head, with these settings."""
    # Check the settings exactly as the camera endpoint does.
    settings = build_camera_settings(lam, kernel_length, min_tap_proportion, kernel_type, generated_rows_only, search_mode, top_n, pattern_end_fraction)
    # Find the run.
    run = get_run_or_404(run_id)
    # The scan needs the model that produced the run.
    if engine.model_id != run.model_info.model_id:
        # Ask the user to re-run instead of scanning with the wrong weights.
        raise HTTPException(status_code=409, detail="A different model is loaded now; re-run to scan.")
    # Model sizes.
    n_layers, n_heads = run.model_info.n_layers, run.model_info.n_heads
    # Total camera runs: every prompt x layer x head.
    total = len(run.generations) * n_layers * n_heads

    def get_capture(prompt_idx: int, layer_idx: int):
        """Return a layer's capture: the cached one if the cards already loaded it, else a fresh forward pass.

        Fresh captures are NOT added to the cache, so a scan doesn't push out the layers you're looking at.
        """
        # Try the cache first.
        cached = run_store.get_layer(run.run_id, prompt_idx, layer_idx)
        # Use it if present; otherwise run one traced forward pass.
        return cached if cached is not None else engine.capture_layer(run.generations[prompt_idx].all_ids, layer_idx)

    # Create the job (this also cancels any older scan of this run).
    job = scan_store.start(run.run_id, total)
    # Run the scan in a background thread so this request returns immediately.
    threading.Thread(
        target=scan.run_scan,
        args=(job, run, get_capture, n_layers, n_heads, settings, value_weighted, step),
        daemon=True,  # don't keep the server alive just for a scan when it shuts down
    ).start()
    # Tell the browser which job to poll.
    return {"job_id": job.job_id, "total": total}


@app.get("/api/scans/{job_id}")
def get_scan(job_id: str):
    """Return a scan's progress, and its rankings once it's done."""
    # Look the job up.
    job = scan_store.get(job_id)
    # Unknown id.
    if job is None:
        # 404 so the browser can stop polling.
        raise HTTPException(status_code=404, detail="Scan not found.")
    # Progress, status, and results (None until done).
    return {"status": job.status, "done": job.done, "total": job.total, "error": job.error, "results": job.results}
