// Everything the frontend knows about the backend lives in this file: the shapes of the JSON the
// backend sends (as TypeScript types) and one small function per backend endpoint.
// Keeping it all here means that if the backend changes, this is the only frontend file to update.

// ======================================================================================
// Types that mirror the backend's JSON.
// A TypeScript `type` is like a Python dataclass with no code: it only describes which fields
// exist and what kind of value each holds. Types disappear when the code runs; they exist so the
// editor and the type checker can catch mistakes like a misspelled field name.
// ======================================================================================

// One entry in the model picker. Mirrors ModelSpec in backend/tylerscope/models.py.
// "export" makes the type importable from other files (like Python's module-level names).
export type ModelSpec = {
  // Hugging Face id, e.g. "mlx-community/Llama-3.2-3B-Instruct".
  model_id: string;
  // Friendly name shown in the dropdown.
  label: string;
  // Rough memory footprint in GB.
  approx_gb: number;
  // "verified", "untested", or "fake".
  status: string;
};

// Shape facts about the loaded model. Mirrors ModelInfo in backend/tylerscope/engine.py.
export type ModelInfo = {
  // Which model these facts describe.
  model_id: string;
  // Number of layers, used as the layer slider's maximum.
  n_layers: number;
  // Number of query heads, used as the head slider's maximum.
  n_heads: number;
  // Number of key/value heads (fewer than n_heads under grouped-query attention).
  n_kv_heads: number;
  // Width of the residual stream.
  d_model: number;
};

// One prompt's results inside a run. Mirrors the dicts built in Run.summary() in runs.py.
export type PromptSummary = {
  // The prompt text the user typed.
  prompt: string;
  // How many tokens the prompt has; the generated answer starts at this position.
  n_prompt_tokens: number;
  // How many tokens were generated.
  n_generated: number;
  // One display string per position: the prompt tokens, then the answer tokens. "string[]" means "list of strings".
  tokens: string[];
  // The whole generated answer as text.
  output_text: string;
};

// Everything about one click of the Run button.
export type RunSummary = {
  // Unique id used in the URLs of later requests.
  run_id: string;
  // Shape facts for the model that was used.
  model: ModelInfo;
  // The generation limit that was used.
  max_tokens: number;
  // Whether prompts were wrapped in the chat template.
  use_chat_template: boolean;
  // One entry per non-empty prompt, in column order.
  prompts: PromptSummary[];
};

// A tensor as the backend sends it (see encode_array in app.py): raw float32 bytes written as
// base64 text so they fit inside JSON, plus the shape needed to interpret them.
export type EncodedArray = {
  // Dimensions, like numpy's .shape, e.g. [600, 600].
  shape: number[];
  // Always "float32". Writing the literal "float32" as the type means no other string is allowed.
  dtype: "float32";
  // The bytes, as base64 text.
  data_b64: string;
};

// A decoded tensor: one flat list of numbers plus its shape.
// Like a numpy array that was .ravel()ed: element [row, col] of a 2D tensor is at data[row * n_cols + col].
export type Tensor = {
  // Float32Array is JavaScript's fast, fixed-type array of 32-bit floats (much like a 1D numpy float32 array).
  data: Float32Array;
  // The original dimensions.
  shape: number[];
};

// What the /attention endpoint returns.
export type AttentionResponse = {
  // One head's (S x S) map.
  attention: EncodedArray;
  // The prompt's length, used to turn a generation step into a query row.
  n_prompt_tokens: number;
};

// What the /mlp endpoint returns (each is one number per token).
export type MlpResponse = {
  // Size (L2 norm) of the attention block's output at each token.
  attn_out_norm: EncodedArray;
  // Size of the MLP block's output at each token.
  mlp_out_norm: EncodedArray;
  // Size of the residual stream after the layer at each token.
  resid_post_norm: EncodedArray;
};

// What the /health endpoint returns. The "| null" means the field can hold a string OR null (like Optional[str]).
export type HealthResponse = { ok: boolean; fake_mode: boolean; loaded_model: string | null };

// What the /models endpoint returns.
export type ModelListResponse = { models: ModelSpec[]; loaded_model: string | null };

// The attention camera's adjustable settings. Mirrors CameraSettings in backend/tylerscope/camera.py.
// They're shared by all three prompt columns, so every prompt is analysed the same way.
export type CameraSettings = {
  // Attention source group: false = raw attention, true = value-weighted shares (for every card).
  value_weighted: boolean;
  // Baseline group: how much even attention is blended into the baseline B'.
  lam: number;
  // Camera group: taps per kernel (odd: 3, 5, 7, 9 or 11).
  kernel_length: number;
  // Camera group: minimum valid taps = ceil(kernel_length * proportion); 0 = any evidence counts.
  min_tap_proportion: number;
  // Camera group: which kernel shape may win.
  kernel_type: "any" | "column" | "diagonal" | "row_span";
  // Camera group: search only the generation rows (true) or every row (false).
  generated_rows_only: boolean;
  // Camera group: search the whole map, or only the selected step's row.
  search_mode: "map" | "row";
  // Camera group: how many camera boxes to show, each on a distinct pattern.
  top_n: number;
  // Camera group: a pattern "ends" where the response drops below this fraction of the pick's score.
  pattern_end_fraction: number;
};

// The settings the page starts with (the defaults from the design doc).
export const DEFAULT_CAMERA_SETTINGS: CameraSettings = {
  value_weighted: false,
  lam: 0.01,
  kernel_length: 5,
  min_tap_proportion: 0.6,
  kernel_type: "any",
  generated_rows_only: true,
  search_mode: "map",
  top_n: 1,
  pattern_end_fraction: 0.25,
};

// One camera box. Mirrors CameraPick in camera.py.
export type CameraPick = {
  // 1 = strongest.
  rank: number;
  // Which kernel shape found it.
  kind: "column" | "diagonal" | "row_span";
  // Centre row (query).
  q: number;
  // Centre column (key).
  k: number;
  // Masked average of the surprise map along the kernel (pattern strength).
  score: number;
  // How many taps were valid at this centre (confidence).
  valid_taps: number;
  // Bounding box of the valid taps: [q_min, q_max, k_min, k_max], inclusive.
  box: [number, number, number, number];
  // Extent of the whole pattern this pick belongs to: [q_min, q_max, k_min, k_max], inclusive.
  extent: [number, number, number, number];
};

// What the /camera endpoint returns. Every number here was computed in Python.
export type CameraResponse = {
  // Which source the maps were built from.
  value_weighted: boolean;
  // The map every card draws: raw attention A, or (value-weighted mode) each key's share of what the row wrote.
  attention: EncodedArray;
  // Value-weighted mode only: the original attention weights.
  raw_attention?: EncodedArray;
  // Value-weighted mode only: ||v_k W_O^h|| for every key.
  contribution_sizes?: EncodedArray;
  // Value-weighted mode only: total size of the pieces each row wrote.
  row_totals?: EncodedArray;
  // B': what position alone predicts.
  baseline: EncodedArray;
  // S: attention the positional habits don't explain.
  surprise: EncodedArray;
  // p[lag]: the head's average attention at each distance.
  lag_profile: EncodedArray;
  // How many rows were averaged for each lag.
  rows_per_lag: EncodedArray;
  // 1 where the lag used its own average, 0 where it used the pooled tail.
  trusted_lags: EncodedArray;
  // The shared value for untrusted lags (null if none needed pooling).
  pooled_value: number | null;
  // The camera boxes, strongest first.
  picks: CameraPick[];
  // Minimum valid taps actually used (after the ceil rule).
  min_taps: number;
  // Kernel length used.
  kernel_length: number;
  // Rows the camera searched: [first, last].
  search_rows: [number, number];
  // The row for the selected step (n_prompt_tokens - 1 + step).
  selected_row: number;
  // Where the generated answer starts.
  n_prompt_tokens: number;
  // Shared colour-scale maximum for the attention and baseline cards (sink column excluded).
  main_max: number;
  // Colour-scale maximum for the surprise card.
  surprise_max: number;
};

// ---------- Token-ranking scan ----------

// One key position in the ranking: how often the camera centred on it across every layer x head.
export type ScanPositionEntry = {
  // Where the token is in the sequence.
  position: number;
  // The token's text.
  token: string;
  // "input" (prompt) or "output" (generated).
  segment: "input" | "output";
  // How many camera boxes centred on it.
  count: number;
  // Those boxes' scores added up.
  score_total: number;
  // count / all boxes in the scan.
  share: number;
};

// One token TEXT in the merged ranking (all positions with the same text added together).
export type ScanTextEntry = {
  // The token's text.
  token: string;
  // Every position with this text that was a centre.
  positions: number[];
  // "input", "output", or "both".
  segment: "input" | "output" | "both";
  // Total boxes over those positions.
  count: number;
  // Their scores added up.
  score_total: number;
  // count / all boxes in the scan.
  share: number;
};

// One prompt's scan result.
export type ScanPromptResult = {
  // Every box counted once.
  total_boxes: number;
  // Ranking by position.
  by_position: ScanPositionEntry[];
  // Ranking merged by token text.
  by_text: ScanTextEntry[];
};

// What polling a scan returns.
export type ScanStatus = {
  // "running", "done", "error" or "cancelled".
  status: "running" | "done" | "error" | "cancelled";
  // Camera runs finished so far.
  done: number;
  // Camera runs the whole scan needs.
  total: number;
  // Error message, if any.
  error: string | null;
  // One result per prompt once done (null before).
  results: ScanPromptResult[] | null;
};

/**
 * Turn the step and camera settings into URL query text. Shared by the camera endpoint and the scan.
 */
function cameraQuery(step: number, settings: CameraSettings): URLSearchParams {
  // Every setting as text, because URLs only carry strings.
  return new URLSearchParams({
    step: String(step),
    value_weighted: String(settings.value_weighted),
    lam: String(settings.lam),
    kernel_length: String(settings.kernel_length),
    min_tap_proportion: String(settings.min_tap_proportion),
    kernel_type: settings.kernel_type,
    generated_rows_only: String(settings.generated_rows_only),
    search_mode: settings.search_mode,
    top_n: String(settings.top_n),
    pattern_end_fraction: String(settings.pattern_end_fraction),
  });
}

// What the /compare endpoint returns while it's still a stub.
export type CompareResponse = { status: string; visual: string; plan: string };

// What we send to the /runs endpoint when the user clicks Run.
export type CreateRunRequest = {
  // Which model to use.
  model_id: string;
  // The three prompt boxes (empty ones are dropped by the backend).
  prompts: string[];
  // How many tokens to generate per prompt.
  max_tokens: number;
  // Whether to wrap prompts in the chat template.
  use_chat_template: boolean;
};

// ======================================================================================
// Helpers.
// ======================================================================================

/**
 * Turn the backend's base64 payload back into a Float32Array.
 * Takes in an EncodedArray; returns a Tensor. This is the browser-side mirror of encode_array in app.py.
 */
export function decodeArray(encoded: EncodedArray): Tensor {
  // First we'll undo the base64 step. atob ("ASCII to binary") gives a string where each character is one byte.
  const binaryString = atob(encoded.data_b64);
  // Next we'll make an empty byte array of the same length to copy those bytes into.
  const bytes = new Uint8Array(binaryString.length);
  // Copy each byte across. (A classic C-style loop: start at 0, keep going while byteIdx < length, add 1 each time.)
  for (let byteIdx = 0; byteIdx < binaryString.length; byteIdx++) {
    // charCodeAt reads the numeric value (0-255) of the character at this position, i.e. the byte.
    bytes[byteIdx] = binaryString.charCodeAt(byteIdx);
  }
  // Finally we'll reinterpret those same bytes as 32-bit floats (every 4 bytes become one number), like np.frombuffer.
  const floats = new Float32Array(bytes.buffer);
  // Return the numbers together with the shape. "{ data: floats, shape: ... }" builds an object, much like a Python dict.
  return { data: floats, shape: encoded.shape };
}

/**
 * Send a request to the backend and parse the JSON reply.
 * Takes in a URL and optional request options; returns a Promise of the parsed reply.
 * Exists so every endpoint function gets the same error handling.
 *
 * About the syntax:
 *  - <T> makes this a "generic" function: the caller says what type the reply has (e.g. requestJson<RunSummary>),
 *    and TypeScript then knows the result's fields. It's like a TypeVar in Python's typing.
 *  - "async" and "await" work just like Python's asyncio: `await` pauses this function until the network
 *    reply arrives, without freezing the page.
 *  - Promise<T> is JavaScript's version of an awaitable that will eventually hold a T.
 */
async function requestJson<T>(url: string, init?: RequestInit): Promise<T> {
  // First we'll make the request. fetch is the browser's built-in function for HTTP calls (like requests.get).
  const response = await fetch(url, init);
  // If the backend replied with an error status (400, 404, 500...), turn it into a readable exception.
  if (!response.ok) {
    // Start with the generic status text (e.g. "Not Found") in case the body has nothing better.
    let errorDetail = response.statusText;
    // FastAPI puts its error message in a JSON body under "detail"; try to read it.
    try {
      // Parse the body as JSON.
      const errorBody = await response.json();
      // Use its "detail" field if it has one. "??" means "use the right side if the left side is null/undefined".
      errorDetail = errorBody.detail ?? errorDetail;
    } catch {
      // The body wasn't JSON, so we keep the status text. (An empty catch is fine here on purpose.)
    }
    // Raise the error. "throw new Error(...)" is JavaScript's `raise Exception(...)`.
    // The backtick string with ${...} inside is a template string, JavaScript's f-string.
    throw new Error(`${response.status}: ${errorDetail}`);
  }
  // The request succeeded, so parse the JSON body and tell TypeScript it has type T.
  return (await response.json()) as T;
}

/**
 * POST a JSON body to the backend. Takes in a URL and any value to send; returns the parsed reply.
 */
function postJson<T>(url: string, body: unknown): Promise<T> {
  // Reuse requestJson, adding the three things a JSON POST needs.
  return requestJson<T>(url, {
    // Use POST instead of the default GET.
    method: "POST",
    // Tell FastAPI the body is JSON so it parses it into our pydantic model.
    headers: { "Content-Type": "application/json" },
    // Convert the JavaScript object into JSON text (like json.dumps).
    body: JSON.stringify(body),
  });
}

// ======================================================================================
// One function per backend endpoint. Other files call these, e.g. `await api.createRun({...})`.
// Each `name: (args) => expression` line is an arrow function, JavaScript's lambda: it returns the expression.
// ======================================================================================

export const api = {
  // GET /api/health: is the server up, and is it in fake mode?
  health: () => requestJson<HealthResponse>("/api/health"),

  // GET /api/models: the model picker list and which model is loaded.
  listModels: () => requestJson<ModelListResponse>("/api/models"),

  // POST /api/runs: generate for every prompt and return tokens + text (this one takes a while).
  createRun: (body: CreateRunRequest) => postJson<RunSummary>("/api/runs", body),

  // GET one head's attention map for one prompt and layer. The ?head=... part is a query parameter.
  attention: (runId: string, promptIdx: number, layer: number, head: number) =>
    requestJson<AttentionResponse>(`/api/runs/${runId}/prompts/${promptIdx}/layers/${layer}/attention?head=${head}`),

  // GET the per-token attention / MLP / residual norms for one prompt and layer.
  mlp: (runId: string, promptIdx: number, layer: number) =>
    requestJson<MlpResponse>(`/api/runs/${runId}/prompts/${promptIdx}/layers/${layer}/mlp`),

  // GET the attention camera for one prompt, layer and head. The settings travel as query parameters;
  // URLSearchParams builds the "?lam=0.01&kernel_length=5&..." string for us (like urllib.parse.urlencode).
  camera: (runId: string, promptIdx: number, layer: number, head: number, step: number, settings: CameraSettings) => {
    // The shared settings query, plus which head.
    const query = cameraQuery(step, settings);
    // Add the head.
    query.set("head", String(head));
    // Ask the backend; all the maths happens there.
    return requestJson<CameraResponse>(`/api/runs/${runId}/prompts/${promptIdx}/layers/${layer}/camera?${query}`);
  },

  // POST: start a token-ranking scan of every layer x head with these settings; returns the job to poll.
  startScan: (runId: string, step: number, settings: CameraSettings) =>
    requestJson<{ job_id: string; total: number }>(`/api/runs/${runId}/scan?${cameraQuery(step, settings)}`, { method: "POST" }),

  // GET: a scan's progress, and its rankings once done.
  scanStatus: (jobId: string) => requestJson<ScanStatus>(`/api/scans/${jobId}`),

  // GET the (stub) cross-prompt head comparison for one layer.
  compare: (runId: string, layer: number) => requestJson<CompareResponse>(`/api/runs/${runId}/layers/${layer}/compare`),
};
