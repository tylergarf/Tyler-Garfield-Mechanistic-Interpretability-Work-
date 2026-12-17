"""In-memory storage for finished runs and for recently captured layers.

A "run" is one click of the Run button: one model, up to three prompts, each generated once.
Captured layers are big (a 600-token sequence on Llama-3.2-3B is about 35 MB of attention
per layer), so we keep only the most recently viewed ones in a small LRU cache.
"""

# First we'll import what we need from the standard library.
from __future__ import annotations
# uuid gives each run a unique id for its URL.
import uuid
# A lock protects the two dictionaries from simultaneous requests.
import threading
# OrderedDict remembers insertion/use order, which is what an LRU cache needs.
from collections import OrderedDict
# dataclass for the Run record.
from dataclasses import dataclass, field

# Our own result types.
from .engine import Generation, LayerCapture, ModelInfo

# How many finished runs to keep before forgetting the oldest.
MAX_RUNS_KEPT = 10
# How many (run, prompt, layer) captures to keep before evicting the least recently used.
MAX_LAYERS_CACHED = 8


@dataclass
class Run:
    """One Run-button click: which model, which prompts, and what each prompt generated."""

    # Unique id used in API URLs.
    run_id: str
    # Shape facts about the model used.
    model_info: ModelInfo
    # The raw prompt texts, in column order (A, B, C).
    prompts: list[str]
    # One Generation per prompt, in the same order.
    generations: list[Generation]
    # The generation limit the user chose.
    max_tokens: int
    # Whether prompts were wrapped in the chat template.
    use_chat_template: bool

    def summary(self) -> dict:
        """Return a JSON-ready description of the run (no tensors), for the frontend."""
        # Build one entry per prompt.
        prompt_summaries = []
        # Walk prompts and generations together, in column order.
        for prompt_text, generation in zip(self.prompts, self.generations):
            # Describe this prompt's result.
            prompt_summaries.append({
                "prompt": prompt_text,
                # How many tokens belong to the prompt (the answer starts at this position).
                "n_prompt_tokens": len(generation.prompt_ids),
                # How many tokens were generated.
                "n_generated": len(generation.generated_ids),
                # One label per position, prompt then answer.
                "tokens": generation.token_strs,
                "output_text": generation.output_text,
            })
        # Wrap the prompt entries with the run-level details.
        return {
            "run_id": self.run_id,
            # The model's shape facts, as a dict.
            "model": vars(self.model_info),
            "max_tokens": self.max_tokens,
            "use_chat_template": self.use_chat_template,
            "prompts": prompt_summaries,
        }


class RunStore:
    """Holds recent runs and an LRU cache of captured layers."""

    def __init__(self):
        """Start empty."""
        # run_id -> Run, oldest first.
        self._runs: OrderedDict[str, Run] = OrderedDict()
        # (run_id, prompt_idx, layer_idx) -> LayerCapture, least recently used first.
        self._layer_cache: OrderedDict[tuple, LayerCapture] = OrderedDict()
        # One lock for both dictionaries.
        self._lock = threading.Lock()

    def add_run(self, model_info, prompts, generations, max_tokens, use_chat_template) -> Run:
        """Create, store, and return a new Run (evicting the oldest if we're over the limit)."""
        # Build the record with a fresh short id.
        run = Run(uuid.uuid4().hex[:12], model_info, prompts, generations, max_tokens, use_chat_template)
        # Hold the lock while changing shared state.
        with self._lock:
            # Store the run.
            self._runs[run.run_id] = run
            # Drop the oldest runs while we hold too many.
            while len(self._runs) > MAX_RUNS_KEPT:
                # popitem(last=False) removes the oldest entry.
                self._runs.popitem(last=False)
        # Return the new run.
        return run

    def get_run(self, run_id: str) -> Run | None:
        """Return the run with this id, or None if it's unknown (or was evicted)."""
        # Read under the lock.
        with self._lock:
            # .get returns None for a missing id.
            return self._runs.get(run_id)

    def get_layer(self, run_id: str, prompt_idx: int, layer_idx: int) -> LayerCapture | None:
        """Return a cached capture (marking it recently used), or None if not cached."""
        # Build the cache key.
        cache_key = (run_id, prompt_idx, layer_idx)
        # Read under the lock.
        with self._lock:
            # Look it up.
            capture = self._layer_cache.get(cache_key)
            # If found, move it to the "most recently used" end.
            if capture is not None:
                # Mark as recently used.
                self._layer_cache.move_to_end(cache_key)
            # Return what we found (or None).
            return capture

    def put_layer(self, run_id: str, prompt_idx: int, layer_idx: int, capture: LayerCapture) -> None:
        """Cache a capture, evicting the least recently used ones beyond the limit."""
        # Write under the lock.
        with self._lock:
            # Store it under its key.
            self._layer_cache[(run_id, prompt_idx, layer_idx)] = capture
            # Evict until we're within the limit.
            while len(self._layer_cache) > MAX_LAYERS_CACHED:
                # Remove the least recently used entry.
                self._layer_cache.popitem(last=False)
