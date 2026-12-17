"""Loading a model, generating text, and capturing a layer's internals.

Two engines share the same methods:
    MLXEngine   the real one: mlx_lm for loading/generation, mlxterp for hooking into the model.
    FakeEngine  random-but-well-shaped tensors, so the website can be built and tested without
                loading a model (start the server with TYLERSCOPE_FAKE=1).

The approach is "generate first, then browse": we generate the full answer once, then run ONE
forward pass over prompt + answer whenever a layer is inspected. Because attention is causal,
row t of that single pass's attention matrix is exactly what the model computed when it sat at
position t during generation. That replaces the summer code's "re-run the whole sequence at
every step" loop with a single pass per layer.

ALL mlxterp calls live in MLXEngine.capture_layer, so if mlxterp's API changes, that is the
only function to fix (scripts/smoke_test_mlxterp.py prints what it actually returns).
"""

# First we'll import the standard-library pieces we need.
from __future__ import annotations
# A lock keeps two web requests from driving the MLX model at the same time.
import threading
# contextmanager builds the "swap a layer in, always swap it back" helper; nullcontext is the do-nothing version.
from contextlib import contextmanager, nullcontext
# dataclass gives us small typed records for the results we pass around.
from dataclasses import dataclass

# numpy is the hand-off format: every tensor leaves the engine as a numpy array.
import numpy as np


class AttentionCaptureError(RuntimeError):
    """Raised when mlxterp returns no attention weights for a layer that exists.

    This means mlxterp's attention capture doesn't work for this model's architecture (yet), as opposed to
    a bad layer number. app.py turns it into a readable message in the browser instead of a crash.
    """


@dataclass
class ModelInfo:
    """Shape facts about the loaded model that the frontend needs to build its sliders."""

    # Hugging Face id of the loaded model.
    model_id: str
    # Number of decoder layers (28 for Llama-3.2-3B).
    n_layers: int
    # Number of query heads per layer (24 for Llama-3.2-3B).
    n_heads: int
    # Number of key/value heads; smaller than n_heads under grouped-query attention (8 for Llama-3.2-3B).
    n_kv_heads: int
    # Width of the residual stream (3072 for Llama-3.2-3B).
    d_model: int


@dataclass
class Generation:
    """One prompt's generated answer, kept as token ids so it can be re-traced exactly."""

    # Token ids of the prompt as the model saw it (chat template included if used).
    prompt_ids: list[int]
    # Token ids the model generated, in order.
    generated_ids: list[int]
    # One display string per token across prompt + generated, for labelling plot axes.
    token_strs: list[str]
    # The generated answer decoded back to text.
    output_text: str

    @property
    def all_ids(self) -> list[int]:
        """Return prompt ids followed by generated ids: the full sequence we trace."""
        # Concatenate the two lists in order.
        return self.prompt_ids + self.generated_ids


@dataclass
class LayerCapture:
    """Everything captured from ONE layer in ONE forward pass over the full sequence (S tokens)."""

    # Attention probabilities, shape (n_heads, S, S): row = query token, column = key token.
    attention: np.ndarray
    # Output of the attention block before it is added to the residual stream, shape (S, d_model).
    attn_out: np.ndarray
    # Output of the MLP block before it is added to the residual stream, shape (S, d_model).
    mlp_out: np.ndarray
    # The residual stream after this layer (input to the next layer), shape (S, d_model).
    resid_post: np.ndarray
    # Contribution size of every key through every head, shape (n_heads, S): ||v_k W_O^h||, i.e. how big a
    # vector head h would add to the residual stream if it put all its attention on token k.
    contribution_sizes: np.ndarray


def _token_ids_from_chat_template(tokenizer, prompt_text: str) -> list[int]:
    """Wrap a prompt in the model's chat template and return its token ids.

    Takes in the tokenizer and the raw prompt; returns a plain list of ints. Exists because
    different transformers versions return either a list or a dict-like BatchEncoding here.
    """
    # Build a one-message conversation from the user's prompt.
    messages = [{"role": "user", "content": prompt_text}]
    # Apply the template and ask for the assistant's turn to start, so the model answers.
    templated = tokenizer.apply_chat_template(messages, add_generation_prompt=True)
    # Newer transformers versions can return a dict-like object; pull the ids out if so.
    if hasattr(templated, "keys") and "input_ids" in templated.keys():
        # Take the input_ids field.
        templated = templated["input_ids"]
    # Make sure we hand back plain Python ints.
    return [int(token_id) for token_id in templated]


def _saved_value(save_result, trace, trace_key: str):
    """Return a captured tensor, whether .save() handed it back directly or only stored it on the trace.

    mlxterp's docs show both styles (using the value .save() returns, and reading it afterwards with
    trace.get("layers.3.output")) without saying which always works, so we try the direct value first.
    Takes in what .save() returned, the Trace, and the key to fall back to; returns the raw value.
    """
    # Import here so the FakeEngine never needs MLX installed.
    import mlx.core as mx
    # If .save() returned a real MLX array (or a tuple holding one), use it directly.
    if isinstance(save_result, mx.array) or isinstance(save_result, (tuple, list)):
        # This is the tensor we wanted.
        return save_result
    # Otherwise .save() gave back something else (e.g. a proxy), so read the stored value from the trace.
    stored_value = trace.get(trace_key)
    # If neither route worked, stop with a message that says exactly which key to look for.
    if stored_value is None:
        # Point at the smoke test, which prints the trace's real contents.
        raise RuntimeError(
            f"mlxterp returned no value for {trace_key!r}. "
            "Run scripts/smoke_test_mlxterp.py and check trace.saved_values for the real key names."
        )
    # Return what the trace stored.
    return stored_value


def _to_numpy_float32(value) -> np.ndarray:
    """Convert an MLX array (or a tuple whose first item is one) into a float32 numpy array.

    Exists because some attention modules return (output, cache) tuples, and because numpy
    can't read bf16 directly, so we cast to float32 inside MLX first.
    """
    # Import here so the FakeEngine never needs MLX installed.
    import mlx.core as mx
    # Some modules return a tuple; the tensor we want is the first item.
    if isinstance(value, (tuple, list)):
        # Keep just the first element.
        value = value[0]
    # Cast to float32 inside MLX, then copy into numpy.
    return np.array(value.astype(mx.float32))


def _read_config_value(config, name: str):
    """Read one setting from a model config that may be an object or a dict. Returns None if missing."""
    # Dict-style configs use key lookup.
    if isinstance(config, dict):
        # Return the value, or None when the key isn't there.
        return config.get(name)
    # Object-style configs use attribute lookup.
    return getattr(config, name, None)


def _add_missing_head_dim(model) -> int:
    """Give every attention module a head_dim attribute if it lacks one. Returns how many were added.

    mlxterp computes attention weights by reshaping each layer's queries and keys into heads, and it reads
    the head size from self_attn.head_dim. mlx_lm's Llama attention stores head_dim, but some
    architectures (e.g. Qwen 2) don't, so mlxterp silently captures nothing for them
    ("'Attention' object has no attribute 'head_dim'"). We work the value out from the model's own config,
    exactly as those architectures do internally: config.head_dim if present, else hidden_size // num_heads.
    """
    # Start from the model's config.
    args = model.args
    # Some models keep the language-model settings under text_config.
    if hasattr(args, "text_config") and not hasattr(args, "num_attention_heads"):
        # Use the nested text config instead.
        args = args.text_config
    # Prefer an explicit head size from the config.
    head_dim = _read_config_value(args, "head_dim")
    # Otherwise compute it the standard way: residual width split evenly across the query heads.
    if not head_dim:
        # e.g. 1536 // 12 = 128 for Qwen 2.5 1.5B.
        head_dim = _read_config_value(args, "hidden_size") // _read_config_value(args, "num_attention_heads")
    # Count how many modules we patch, for the log line.
    patched_count = 0
    # Visit every decoder layer.
    for layer in model.layers:
        # This layer's attention module.
        attention_module = layer.self_attn
        # Only add the attribute where it's missing; never overwrite a model's own value.
        if not hasattr(attention_module, "head_dim"):
            # A plain integer attribute, the same kind Llama's attention module sets in its constructor.
            attention_module.head_dim = int(head_dim)
            # Count it.
            patched_count += 1
    # Report how many modules needed it.
    return patched_count


def head_contribution_vectors(output_projection, values: np.ndarray, head: int, n_heads: int, n_kv_heads: int) -> np.ndarray:
    """Return what each token would write to the residual stream through ONE head: v_k W_O^h, shape (S, d_model).

    Takes in the layer's output projection (an MLX layer, possibly 4-bit), the layer's value-projection output
    (S, n_kv_heads * head_dim), the head index, and the head counts.

    How: the output projection is linear, so feeding it a vector that is zero everywhere except head h's
    slot (which holds v_k) gives exactly v_k W_O^h, whatever format the weights are stored in (bf16, 4-bit,
    8-bit). If the projection has a bias, its output for an all-zero input is subtracted so only the head's
    own contribution is left.
    """
    # MLX, for calling the layer.
    import mlx.core as mx
    # Number of tokens.
    seq_len = values.shape[0]
    # Size of one head, from the values' width.
    head_dim = values.shape[1] // n_kv_heads
    # Grouped-query attention: query head h reads key/value head h // (n_heads / n_kv_heads).
    kv_head = head // (n_heads // n_kv_heads)
    # This head's value vectors for every token: (S, head_dim).
    head_values = values[:, kv_head * head_dim : (kv_head + 1) * head_dim]
    # An all-zero input as wide as the concatenated heads.
    padded = np.zeros((seq_len, n_heads * head_dim), dtype=np.float32)
    # Put this head's values in its own slot; every other head's slot stays zero.
    padded[:, head * head_dim : (head + 1) * head_dim] = head_values
    # Run the layer: (S, d_model).
    written = np.array(output_projection(mx.array(padded)).astype(mx.float32))
    # The layer's output for an all-zero input (its bias, or zeros if it has none).
    bias_only = np.array(output_projection(mx.zeros((1, n_heads * head_dim), dtype=mx.float32)).astype(mx.float32))
    # Remove the bias so only this head's contribution remains.
    return written - bias_only


class _AddVectorAfterLayer:
    """Stands in for one transformer layer: runs the original layer, then adds a fixed vector at every position.

    Used for steering (stage 3 of the topic-to-circuit plan). The model's forward loop calls each layer as
    layer(h, mask, cache=...), so this only has to accept the same arguments and pass them through.
    """

    def __init__(self, original_layer, vector):
        """Keep the real layer and the vector to add (shape (d_model,), broadcast over batch and positions)."""
        # The layer we are standing in for.
        self.original_layer = original_layer
        # What we add to its output.
        self.vector = vector

    def __call__(self, *args, **kwargs):
        """Run the real layer, then add the vector to its output."""
        # First we'll let the real layer do its normal work.
        layer_output = self.original_layer(*args, **kwargs)
        # Some model families return (hidden_state, extras); the residual stream is always the first item.
        if isinstance(layer_output, tuple):
            # Add to the hidden state (matching its dtype, e.g. float16 or bfloat16) and keep the extras.
            return (layer_output[0] + self.vector.astype(layer_output[0].dtype),) + tuple(layer_output[1:])
        # Usual case: the output IS the residual stream after this layer.
        return layer_output + self.vector.astype(layer_output.dtype)

    def __getattr__(self, name):
        """Anything else (e.g. .self_attn) is answered by the real layer, so code that inspects layers still works."""
        # Guard: if original_layer itself isn't set yet, don't recurse forever.
        if name == "original_layer":
            # Behave like a normal missing attribute.
            raise AttributeError(name)
        # Forward the lookup.
        return getattr(self.original_layer, name)


@contextmanager
def steer_layer_output(model, layer_idx: int, vector):
    """Inside this block, model.layers[layer_idx]'s output gets `vector` added at every position; afterwards, it doesn't.

    The original layer is always put back, even if the forward pass raises an error.
    """
    # The model's own list of layers (mlx_lm exposes it as model.layers).
    layers = model.layers
    # Remember the real layer.
    original_layer = layers[layer_idx]
    # The stand-in that adds the vector.
    steered_layer = _AddVectorAfterLayer(original_layer, vector)
    # Swap it into the list the forward loop reads.
    layers[layer_idx] = steered_layer
    # If model.layers handed us a copy instead of the real list, the swap did nothing: fail loudly rather than
    # silently report "steering has no effect".
    if model.layers[layer_idx] is not steered_layer:
        # Undo our change to the copy before complaining.
        layers[layer_idx] = original_layer
        # Explain what went wrong.
        raise RuntimeError("model.layers returned a copy, so the steering hook could not be installed")
    # Run the caller's code with the stand-in in place.
    try:
        # Hand control to the with-block.
        yield
    # Always restore, even after an error.
    finally:
        # Put the real layer back.
        layers[layer_idx] = original_layer


class MLXEngine:
    """The real engine: mlx_lm loads and generates, mlxterp hooks the layers."""

    def __init__(self):
        """Start with no model loaded; load() fills these in."""
        # Id of the model currently in memory, or None.
        self.model_id = None
        # The raw mlx_lm model (used for generation).
        self._model = None
        # The mlx_lm tokenizer wrapper.
        self._tokenizer = None
        # The mlxterp wrapper around the same model (used for tracing).
        self._interp_model = None
        # Shape facts for the loaded model.
        self.info = None
        # One lock for every model call, because FastAPI serves requests on several threads.
        self._lock = threading.Lock()

    def load(self, model_id: str) -> ModelInfo:
        """Load model_id (unloading any previous model first) and return its ModelInfo."""
        # Hold the lock so no request uses a half-loaded model.
        with self._lock:
            # If this model is already loaded, there is nothing to do.
            if model_id == self.model_id:
                # Return the existing info.
                return self.info
            # Import MLX pieces lazily so the server can start (in fake mode) without them.
            import mlx.core as mx
            # mlx_lm.load downloads (first time) and builds the model + tokenizer.
            from mlx_lm import load
            # InterpretableModel is mlxterp's hookable wrapper.
            from mlxterp import InterpretableModel

            # Drop references to the old model first so its memory can be freed.
            self._model = None
            # Same for the old tokenizer.
            self._tokenizer = None
            # And the old mlxterp wrapper.
            self._interp_model = None
            # Ask MLX to release cached GPU buffers (the function moved between MLX versions).
            clear_cache = getattr(mx, "clear_cache", None) or getattr(mx.metal, "clear_cache")
            # Run whichever version exists.
            clear_cache()

            # Now load the new model and tokenizer.
            model, tokenizer = load(model_id)
            # Keep the raw model for generation.
            self._model = model
            # Keep the tokenizer for encoding/decoding.
            self._tokenizer = tokenizer
            # Some architectures don't store head_dim, which mlxterp needs to compute attention weights; add it.
            patched_count = _add_missing_head_dim(model)
            # Say so in the server log when it happened, so it's never a silent change.
            if patched_count > 0:
                # One line per load.
                print(f"[tylerscope] added head_dim to {patched_count} attention modules of {model_id} (needed by mlxterp)")
            # Wrap the SAME model object with mlxterp, so tracing uses the same weights.
            self._interp_model = InterpretableModel(model, tokenizer=tokenizer)
            # Remember which model is loaded.
            self.model_id = model_id
            # Read the shape facts off the model's config.
            self.info = self._read_model_info(model_id, model)
            # Hand them back to the caller.
            return self.info

    @staticmethod
    def _read_model_info(model_id: str, model) -> ModelInfo:
        """Pull layer/head/width counts from an mlx_lm model's config.

        mlx_lm models keep their config on `model.args`; some multimodal models nest the
        text config one level down, so we check for that too.
        """
        # Start from the model's args object.
        args = model.args
        # Some models keep the language-model settings under text_config.
        if hasattr(args, "text_config") and not hasattr(args, "num_attention_heads"):
            # Use the nested text config instead.
            args = args.text_config
        # Read each setting, whether the config is an object (attribute access) or a dict (key access).
        n_heads = _read_config_value(args, "num_attention_heads")
        # Grouped-query models have fewer KV heads; fall back to n_heads when the field is missing.
        n_kv_heads = _read_config_value(args, "num_key_value_heads") or n_heads
        # Width of the residual stream.
        d_model = _read_config_value(args, "hidden_size")
        # Build the info record.
        return ModelInfo(
            model_id=model_id,
            # Count the layers directly from the module list, which is always right.
            n_layers=len(model.layers),
            n_heads=n_heads,
            n_kv_heads=n_kv_heads,
            d_model=d_model,
        )

    def _encode(self, text: str, use_chat_template: bool) -> list[int]:
        """Turn text into token ids (chat template optional). Takes no lock; callers already hold it."""
        # Grab the tokenizer once to keep the lines below short.
        tokenizer = self._tokenizer
        # Instruct models answer properly only inside their chat template.
        if use_chat_template and getattr(tokenizer, "chat_template", None):
            # Template the text and tokenize it.
            return _token_ids_from_chat_template(tokenizer, text)
        # Otherwise feed the raw text (plain encode adds BOS by the tokenizer's default).
        return [int(token_id) for token_id in tokenizer.encode(text)]

    def tokenize(self, text: str, use_chat_template: bool = False) -> tuple[list[int], list[str]]:
        """Return (token ids, one display string per token) for a piece of text, without generating anything.

        Used by the topic-direction experiments, which read plain sentences (no chat template by default).
        """
        # Hold the lock while using the tokenizer.
        with self._lock:
            # The ids.
            token_ids = self._encode(text, use_chat_template)
            # Decode each token on its own, for display and checks.
            token_strs = [self._tokenizer.decode([token_id]) for token_id in token_ids]
            # Both together.
            return token_ids, token_strs

    def capture_last_token_residuals(self, token_ids: list[int]) -> np.ndarray:
        """Return the LAST token's residual stream after every layer, shape (n_layers, d_model), in ONE forward pass.

        Stage 2 of the topic-to-circuit plan needs one vector per prompt per layer. capture_layer would need a
        separate traced pass per layer; this saves every layer's output in a single trace instead.
        """
        # MLX, for building the input.
        import mlx.core as mx
        # Hold the lock for the forward pass.
        with self._lock:
            # Shorter name for the wrapper.
            interp_model = self._interp_model
            # A (1, S) batch of the exact token ids.
            input_ids = mx.array([token_ids])
            # What each layer's .save() returned, in layer order.
            saved_outputs = []
            # One forward pass, recording every layer's output (the residual stream after that layer).
            with interp_model.trace(input_ids) as trace:
                # Visit every layer.
                for layer_idx in range(self.info.n_layers):
                    # Save this layer's output.
                    saved_outputs.append(interp_model.layers[layer_idx].output.save())
            # Collect the last token's row from each layer.
            last_rows = []
            # Walk the saved outputs in layer order.
            for layer_idx, saved in enumerate(saved_outputs):
                # (S, d_model) as float32 (falls back to the trace key if .save() didn't return the tensor).
                layer_output = _to_numpy_float32(_saved_value(saved, trace, f"layers.{layer_idx}.output"))[0]
                # Keep only the last token's vector.
                last_rows.append(layer_output[-1])
            # Stack into (n_layers, d_model).
            return np.stack(last_rows)

    def generate(self, prompt_text: str, max_tokens: int, use_chat_template: bool) -> Generation:
        """Greedily generate up to max_tokens for one prompt and return the token ids and text."""
        # stream_generate yields one response per generated token, including its token id.
        from mlx_lm import stream_generate

        # Hold the lock for the whole generation.
        with self._lock:
            # Grab the tokenizer once to keep the lines below short.
            tokenizer = self._tokenizer
            # Prompt ids, with or without the chat template.
            prompt_ids = self._encode(prompt_text, use_chat_template)

            # Collect generated token ids here.
            generated_ids = []
            # Generate token by token. With no sampler given, mlx_lm picks the argmax (greedy),
            # so runs are deterministic, as in the original experiment.
            for response_curr in stream_generate(self._model, tokenizer, prompt_ids, max_tokens=max_tokens):
                # Save the id of the token produced at this step.
                generated_ids.append(int(response_curr.token))

            # Gather the end-of-sequence ids so a trailing EOS isn't shown as part of the answer.
            eos_ids = set(getattr(tokenizer, "eos_token_ids", None) or [])
            # Strip any EOS tokens from the end.
            while generated_ids and generated_ids[-1] in eos_ids:
                # Remove the last token.
                generated_ids.pop()

            # Decode every token on its own so the UI can label each axis position.
            token_strs = []
            # Walk the full sequence (prompt then answer).
            for token_id in prompt_ids + generated_ids:
                # Decode this single token.
                token_strs.append(tokenizer.decode([token_id]))

            # Package the result.
            return Generation(
                prompt_ids=prompt_ids,
                generated_ids=generated_ids,
                token_strs=token_strs,
                # Decode the whole answer at once so multi-token characters join correctly.
                output_text=tokenizer.decode(generated_ids),
            )

    def _steering(self, steer_layer, steer_vector):
        """The steering context for a forward pass: the real hook if a layer is given, otherwise a no-op."""
        # MLX, for turning the numpy vector into an MLX array.
        import mlx.core as mx
        # No layer means an ordinary, unsteered pass.
        if steer_layer is None:
            # A context that does nothing.
            return nullcontext()
        # The vector must be one residual-stream vector for this model.
        assert np.shape(steer_vector) == (self.info.d_model,), f"steer_vector must have shape ({self.info.d_model},)"
        # Install the hook on that layer.
        return steer_layer_output(self._model, steer_layer, mx.array(np.asarray(steer_vector, dtype=np.float32)))

    def next_token_logprobs(self, token_ids: list[int], steer_layer: int | None = None, steer_vector=None) -> np.ndarray:
        """Log-probabilities of every possible next token after token_ids, shape (vocab_size,).

        With steer_layer and steer_vector given, steer_vector is added to the residual stream after that layer at
        every position (stage 3 steering); without them, this is the ordinary model.
        """
        # MLX, for the input and the softmax.
        import mlx.core as mx
        # Hold the lock: the hook changes the shared model while it's installed.
        with self._lock:
            # One forward pass, steered or not.
            with self._steering(steer_layer, steer_vector):
                # Logits for every position: (1, S, vocab).
                logits = self._model(mx.array([token_ids]))
                # Make MLX compute now, while the hook is definitely still installed.
                mx.eval(logits)
            # The last position's logits are the prediction for the next token (float32 for a precise softmax).
            last_logits = logits[0, -1].astype(mx.float32)
            # Log-softmax: subtract log(sum(exp(logits))) so exp(log_probs) sums to 1.
            log_probs = last_logits - mx.logsumexp(last_logits)
            # Back to numpy.
            return np.array(log_probs)

    def generate_greedy(self, token_ids: list[int], max_tokens: int, steer_layer: int | None = None, steer_vector=None) -> str:
        """Greedily continue token_ids for up to max_tokens tokens (optionally steered) and return the new text.

        Reruns the whole sequence each step (no cache). That's slower, but the hook then applies to every
        position including the new tokens, and for a handful of tokens the cost doesn't matter.
        """
        # MLX, for the input and argmax.
        import mlx.core as mx
        # Hold the lock for the whole generation.
        with self._lock:
            # End-of-sequence ids, so we stop where the model would.
            eos_ids = set(getattr(self._tokenizer, "eos_token_ids", None) or [])
            # The growing sequence: prompt first.
            sequence = list(token_ids)
            # Only the new tokens.
            new_ids = []
            # Keep the hook installed for every step.
            with self._steering(steer_layer, steer_vector):
                # One token per step.
                for _ in range(max_tokens):
                    # Logits for the whole sequence so far.
                    logits = self._model(mx.array([sequence]))
                    # Greedy: the single most likely next token.
                    next_id = int(mx.argmax(logits[0, -1]).item())
                    # Stop at end-of-sequence.
                    if next_id in eos_ids:
                        # Done.
                        break
                    # Extend the sequence.
                    sequence.append(next_id)
                    # Remember it as generated.
                    new_ids.append(next_id)
            # Decode the new tokens together so multi-token words join correctly.
            return self._tokenizer.decode(new_ids)

    def capture_layer(self, token_ids: list[int], layer_idx: int) -> LayerCapture:
        """Run one traced forward pass over token_ids and return layer layer_idx's internals."""
        # MLX itself, for building the input array.
        import mlx.core as mx
        # mlxterp's helper that pulls attention probabilities out of a trace.
        from mlxterp.visualization import get_attention_patterns

        # Hold the lock for the forward pass.
        with self._lock:
            # Shorter name for the wrapper.
            interp_model = self._interp_model
            # Build a (1, S) batch of token ids. Passing ids (not text) means we trace exactly the
            # tokens that were generated, with no re-tokenization surprises.
            input_ids = mx.array([token_ids])
            # Run the forward pass with hooks recording activations.
            with interp_model.trace(input_ids) as trace:
                # Save the attention block's output for this layer.
                attn_out = interp_model.layers[layer_idx].self_attn.output.save()
                # Save the MLP block's output for this layer.
                mlp_out = interp_model.layers[layer_idx].mlp.output.save()
                # Save the whole layer's output, i.e. the residual stream after this layer.
                resid_post = interp_model.layers[layer_idx].output.save()

            # Pull out this layer's attention probabilities: (batch, heads, S, S).
            patterns = get_attention_patterns(trace, layers=[layer_idx])
            # If mlxterp returned nothing for this layer, its attention capture doesn't work for this model.
            # Say so clearly (including what it DID return) instead of failing with a bare KeyError.
            if layer_idx not in patterns:
                # The keys mlxterp did return (often empty, which means it found no attention weights at all).
                returned_keys = sorted(patterns.keys(), key=str)
                # Raise the dedicated error so app.py can show the message in the browser.
                raise AttentionCaptureError(
                    f"mlxterp captured no attention weights for layer {layer_idx} of {self.model_id} "
                    f"(it returned {len(returned_keys)} layers: {returned_keys[:10]}). Its attention capture may not "
                    "support this model's architecture. Run scripts/inspect_attention_capture.py for details."
                )
            # Take batch item 0 -> (heads, S, S), as float32.
            attention = np.asarray(patterns[layer_idx], dtype=np.float32)[0]

            # The layer's value-projection output, recorded by the trace (key names carry a model-specific prefix).
            value_keys = [key for key in trace.activations if key.endswith(f"layers.{layer_idx}.self_attn.v_proj")]
            # Without it we can't measure contributions, so fail with a clear message.
            if not value_keys:
                # Name what was missing.
                raise AttentionCaptureError(f"mlxterp recorded no value projection (v_proj) for layer {layer_idx} of {self.model_id}.")
            # Values: (S, n_kv_heads * head_dim) as float32.
            values = _to_numpy_float32(trace.activations[value_keys[0]])[0]
            # This layer's output projection.
            output_projection = self._model.layers[layer_idx].self_attn.o_proj
            # Contribution size of every key through every head: (n_heads, S).
            contribution_sizes = np.zeros((self.info.n_heads, values.shape[0]), dtype=np.float32)
            # One head at a time (keeps memory small even for the 3B model).
            for head in range(self.info.n_heads):
                # What each token would write through this head: (S, d_model).
                vectors = head_contribution_vectors(output_projection, values, head, self.info.n_heads, self.info.n_kv_heads)
                # Their sizes (L2 norms): (S,).
                contribution_sizes[head] = np.linalg.norm(vectors, axis=-1)

            # Convert each saved activation to numpy and drop the batch axis -> (S, d_model).
            return LayerCapture(
                attention=attention,
                contribution_sizes=contribution_sizes,
                # Attention-block output (falls back to the trace key if .save() didn't return it).
                attn_out=_to_numpy_float32(_saved_value(attn_out, trace, f"layers.{layer_idx}.self_attn.output"))[0],
                # MLP-block output.
                mlp_out=_to_numpy_float32(_saved_value(mlp_out, trace, f"layers.{layer_idx}.mlp.output"))[0],
                # Residual stream after the layer.
                resid_post=_to_numpy_float32(_saved_value(resid_post, trace, f"layers.{layer_idx}.output"))[0],
            )


class FakeEngine:
    """Stand-in engine with random but correctly shaped outputs, for UI work without a model."""

    def __init__(self):
        """Pretend a tiny model is always loaded."""
        # Name it clearly so nobody mistakes the fake data for real results.
        self.model_id = "fake/tiny-model"
        # Small sizes keep the fake tensors cheap.
        self.info = ModelInfo(model_id=self.model_id, n_layers=6, n_heads=8, n_kv_heads=2, d_model=64)

    def load(self, model_id: str) -> ModelInfo:
        """Ignore the requested id and return the fake model's info."""
        # Every "load" succeeds instantly.
        return self.info

    def generate(self, prompt_text: str, max_tokens: int, use_chat_template: bool) -> Generation:
        """Split the prompt into word "tokens" and invent a short numbered answer."""
        # Treat each whitespace-separated word as one token (keep at least one).
        prompt_words = prompt_text.split() or ["<empty>"]
        # Make up a short answer so the UI has generated tokens to browse.
        answer_words = []
        # Produce min(max_tokens, 20) fake tokens.
        for step_idx in range(min(max_tokens, 20)):
            # Label each fake token with its step number.
            answer_words.append(f"tok{step_idx}")
        # Package the result with fake ids that just count upward.
        return Generation(
            prompt_ids=list(range(len(prompt_words))),
            generated_ids=list(range(len(prompt_words), len(prompt_words) + len(answer_words))),
            # Prefix a space so the joined text reads naturally.
            token_strs=[" " + word for word in prompt_words + answer_words],
            output_text=" ".join(answer_words),
        )

    def tokenize(self, text: str, use_chat_template: bool = False) -> tuple[list[int], list[str]]:
        """Fake tokenizer: one token per whitespace-separated word, ids from the word's characters."""
        # Split into words (at least one).
        words = text.split() or ["<empty>"]
        # A repeatable id per word (sum of character codes), so equal words get equal ids.
        token_ids = [sum(ord(char) for char in word) % 50000 for word in words]
        # Display strings with a leading space, like real tokens.
        return token_ids, [" " + word for word in words]

    def capture_last_token_residuals(self, token_ids: list[int]) -> np.ndarray:
        """Fake version: the last row of each layer's fake residual stream, shape (n_layers, d_model)."""
        # Reuse capture_layer so the two fake methods always agree (the notebook checks that they do).
        return np.stack([self.capture_layer(token_ids, layer_idx).resid_post[-1] for layer_idx in range(self.info.n_layers)])

    def next_token_logprobs(self, token_ids: list[int], steer_layer: int | None = None, steer_vector=None) -> np.ndarray:
        """Fake version: random log-probabilities over the fake 50,000-token vocabulary, repeatable per input."""
        # Seed from the tokens, so the same prompt always gives the same numbers.
        rng = np.random.default_rng(sum(token_ids) % 100_000)
        # Random logits.
        logits = rng.normal(size=50_000)
        # Steering changes the numbers (in a meaningless but repeatable way), so sweeps show something.
        if steer_layer is not None:
            # Shift every logit by an amount set by the layer and the vector.
            logits = logits + 0.1 * float(np.sum(steer_vector)) * np.random.default_rng(steer_layer).normal(size=50_000)
        # Log-softmax (subtract the max first so exp can't overflow).
        shifted = logits - logits.max()
        # Normalise.
        return shifted - np.log(np.exp(shifted).sum())

    def generate_greedy(self, token_ids: list[int], max_tokens: int, steer_layer: int | None = None, steer_vector=None) -> str:
        """Fake version: a placeholder continuation."""
        # Numbered fake tokens.
        return "".join(f" tok{step_idx}" for step_idx in range(max_tokens))

    def capture_layer(self, token_ids: list[int], layer_idx: int) -> LayerCapture:
        """Return causal, row-normalised random attention plus random activations."""
        # Seed from the layer and length so the same request always returns the same numbers.
        rng = np.random.default_rng(layer_idx * 1000 + len(token_ids))
        # Number of tokens in the sequence.
        seq_len = len(token_ids)
        # Random attention scores for every head, query and key.
        scores = rng.normal(size=(self.info.n_heads, seq_len, seq_len)).astype(np.float32)
        # Build a causal mask: True above the diagonal (future tokens).
        future_mask = np.triu(np.ones((seq_len, seq_len), dtype=bool), k=1)
        # Block attention to the future, like a real decoder.
        scores[:, future_mask] = -np.inf
        # Softmax each row: subtract the row max for numerical stability first.
        scores = np.exp(scores - scores.max(axis=-1, keepdims=True))
        # Normalise so each query row sums to 1.
        attention = scores / scores.sum(axis=-1, keepdims=True)
        # Activations are just random vectors of the right shape.
        activation_shape = (seq_len, self.info.d_model)
        # Package the fake capture.
        return LayerCapture(
            attention=attention,
            # Random positive sizes, with a small one for token 0 so the fake sink fades when value-weighted.
            contribution_sizes=np.concatenate(
                [np.full((self.info.n_heads, 1), 0.05), rng.uniform(0.5, 2.0, size=(self.info.n_heads, seq_len - 1))], axis=1
            ).astype(np.float32),
            attn_out=rng.normal(size=activation_shape).astype(np.float32),
            mlp_out=rng.normal(size=activation_shape).astype(np.float32),
            resid_post=rng.normal(size=activation_shape).astype(np.float32),
        )
