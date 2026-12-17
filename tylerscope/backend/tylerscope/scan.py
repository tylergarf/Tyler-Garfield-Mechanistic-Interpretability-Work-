"""Token ranking scan: which key tokens the camera keeps landing on, across EVERY layer and head.

For each prompt in a run, the scan runs the attention camera (with the current settings, including the
attention source, top-N and search mode) on every layer x head, and counts how often each KEY token is a
camera centre. Every box counts as 1, so the ranking follows the top-N setting like everything else.

It's slow-ish (a forward pass per layer per prompt, plus one camera run per head), so it runs as a
background job: the browser starts it, then polls for progress and results.
"""

# First we'll import threading so the scan runs in the background without blocking the web server.
import threading
# uuid gives each job a unique id for its URL.
import uuid
# dataclass for the job record.
from dataclasses import dataclass

# numpy for the counting.
import numpy as np

# The camera pipeline and the attention-source helper.
from . import camera


@dataclass
class ScanJob:
    """One scan's progress and, once finished, its results."""

    # Unique id used in the polling URL.
    job_id: str
    # The run being scanned.
    run_id: str
    # How many camera runs the whole scan needs (prompts x layers x heads).
    total: int
    # How many are done so far.
    done: int = 0
    # "running", "done", "error" or "cancelled".
    status: str = "running"
    # The error message if something failed.
    error: str | None = None
    # One ranking per prompt, once done.
    results: list | None = None
    # Set when a newer scan of the same run starts, so this one stops early.
    cancel_requested: bool = False


class ScanStore:
    """Keeps scan jobs by id. Starting a new scan of a run cancels any older scan of the same run."""

    def __init__(self):
        """Start empty."""
        # job_id -> ScanJob.
        self._jobs: dict[str, ScanJob] = {}
        # Protects the dictionary from simultaneous requests.
        self._lock = threading.Lock()

    def start(self, run_id: str, total: int) -> ScanJob:
        """Create a new running job for run_id (cancelling older ones for the same run) and return it."""
        # Hold the lock while changing shared state.
        with self._lock:
            # Ask any still-running scan of this run to stop; only the newest settings matter.
            for job in self._jobs.values():
                # Same run and still running.
                if job.run_id == run_id and job.status == "running":
                    # The scan loop checks this flag between layers.
                    job.cancel_requested = True
            # The new job.
            job = ScanJob(job_id=uuid.uuid4().hex[:12], run_id=run_id, total=total)
            # Store it.
            self._jobs[job.job_id] = job
            # Return it.
            return job

    def get(self, job_id: str) -> ScanJob | None:
        """Return the job with this id, or None."""
        # Read under the lock.
        with self._lock:
            # .get returns None for unknown ids.
            return self._jobs.get(job_id)


def rank_key_tokens(counts: np.ndarray, score_totals: np.ndarray, tokens: list, n_prompt_tokens: int) -> dict:
    """Turn per-position counts into the two rankings the card shows.

    Takes in how many boxes centred on each key position, their summed scores, the token labels and the
    prompt length. Returns {"total_boxes", "by_position", "by_text"}, each ranking sorted by count (then
    total score), highest first, keeping only tokens that were a centre at least once.
    """
    # Every box counted once, so this is the total number of boxes in the scan.
    total_boxes = int(counts.sum())
    # Ranking 1: one entry per position.
    by_position = []
    # Visit every position that was a centre at least once.
    for position in np.nonzero(counts)[0]:
        # One entry.
        by_position.append({
            "position": int(position),
            "token": tokens[position],
            # Prompt tokens are "input"; generated tokens are "output".
            "segment": "input" if position < n_prompt_tokens else "output",
            "count": int(counts[position]),
            "score_total": float(score_totals[position]),
            # Share of all boxes in the scan.
            "share": float(counts[position] / total_boxes) if total_boxes else 0.0,
        })
    # Highest count first; ties broken by total score.
    by_position.sort(key=lambda entry: (-entry["count"], -entry["score_total"]))

    # Ranking 2: merge every position that has the same token text.
    merged = {}
    # Walk the per-position entries.
    for entry in by_position:
        # Start a merged entry the first time we see this text.
        if entry["token"] not in merged:
            # Empty totals for this text.
            merged[entry["token"]] = {"token": entry["token"], "positions": [], "segments": set(), "count": 0, "score_total": 0.0}
        # The merged entry for this text.
        group = merged[entry["token"]]
        # Remember the position.
        group["positions"].append(entry["position"])
        # And whether it's in the input or output.
        group["segments"].add(entry["segment"])
        # Add its count.
        group["count"] += entry["count"]
        # And its scores.
        group["score_total"] += entry["score_total"]
    # Finish each merged entry.
    by_text = []
    # Walk the groups.
    for group in merged.values():
        # "input", "output", or "both" if the text appears in both.
        segment = group["segments"].pop() if len(group["segments"]) == 1 else "both"
        # One entry.
        by_text.append({
            "token": group["token"],
            # Positions in order.
            "positions": sorted(group["positions"]),
            "segment": segment,
            "count": group["count"],
            "score_total": group["score_total"],
            # Share of all boxes in the scan.
            "share": group["count"] / total_boxes if total_boxes else 0.0,
        })
    # Highest count first; ties broken by total score.
    by_text.sort(key=lambda entry: (-entry["count"], -entry["score_total"]))
    # Both rankings plus the total.
    return {"total_boxes": total_boxes, "by_position": by_position, "by_text": by_text}


def run_scan(job: ScanJob, run, get_capture, n_layers: int, n_heads: int, settings: camera.CameraSettings, value_weighted: bool, step: int) -> None:
    """Run the camera on every layer x head of every prompt and store the rankings on the job.

    Takes in the job (updated as it goes), the run, a function get_capture(prompt_idx, layer) returning that
    layer's LayerCapture, the model's sizes, the camera settings, the attention source, and the selected
    step (used only when the search mode is "row"). Runs in a background thread.
    """
    # Catch anything that goes wrong so the browser gets a message instead of a silent stall.
    try:
        # One ranking per prompt.
        results = []
        # Visit every prompt in the run.
        for prompt_idx, generation in enumerate(run.generations):
            # Number of tokens in this prompt's full sequence.
            seq_len = len(generation.all_ids)
            # Where the generated answer starts.
            n_prompt_tokens = len(generation.prompt_ids)
            # How many boxes centred on each key position.
            counts = np.zeros(seq_len, dtype=int)
            # Their summed scores.
            score_totals = np.zeros(seq_len)
            # The row for the selected step (search mode "row" only searches this row).
            selected_row = n_prompt_tokens - 1 + step
            # Visit every layer.
            for layer in range(n_layers):
                # Stop early if a newer scan of this run has started.
                if job.cancel_requested:
                    # Record why it stopped.
                    job.status = "cancelled"
                    # Leave without results.
                    return
                # This layer's capture (one forward pass, or the cached one).
                capture = get_capture(prompt_idx, layer)
                # Visit every head.
                for head in range(n_heads):
                    # This head's attention map, as float64 like the camera endpoint uses.
                    raw_attention = capture.attention[head].astype(np.float64)
                    # This head's contribution sizes.
                    contribution_sizes = capture.contribution_sizes[head].astype(np.float64)
                    # The map selected by the attention-source toggle.
                    attention, _ = camera.attention_for_source(raw_attention, contribution_sizes, value_weighted)
                    # Run the camera with the current settings.
                    result = camera.run_camera(attention, n_prompt_tokens, settings, selected_row=selected_row)
                    # Count each box's centre key (every box counts once, following top-N).
                    for pick in result.picks:
                        # One more box on this key.
                        counts[pick.k] += 1
                        # Add its score.
                        score_totals[pick.k] += pick.score
                    # One more camera run done.
                    job.done += 1
            # Turn this prompt's counts into rankings.
            results.append(rank_key_tokens(counts, score_totals, generation.token_strs, n_prompt_tokens))
        # Store the results.
        job.results = results
        # Finished.
        job.status = "done"
    # Anything unexpected: record it for the browser.
    except Exception as error:  # noqa: BLE001 (we really do want every failure reported, not raised in a thread)
        # Status for the poller.
        job.status = "error"
        # The message.
        job.error = f"{type(error).__name__}: {error}"
