// A custom React "hook": a function, named use..., that components call to get some data that stays
// up to date. This one fetches, for every prompt in the current run, the attention camera results
// (A, B', S, lag profile, camera boxes) and the MLP norms for the selected layer and head. It
// re-fetches automatically whenever the run, layer, head, camera settings or (in row mode) step change.
// Nothing is computed here: every number arrives already computed by Python.

// First we'll import the React hooks we build on: useState (remembered value) and useEffect (run code when inputs change).
import { useEffect, useState } from "react";
// Next we'll import the API functions, the decoder and the types we use.
import { api, decodeArray, type CameraPick, type CameraResponse, type CameraSettings, type RunSummary, type Tensor } from "./api";

// How long to wait after the last slider movement before asking the backend, in milliseconds.
// Without this, dragging a slider would fire a request for every pixel it moves.
const DEBOUNCE_MS = 250;

// What we know about one prompt's data for the current settings.
// The "?" after a field name means the field may be missing (undefined), like Optional with a default of None.
export type PromptLayerData = {
  // True while the requests are still in flight.
  loading: boolean;
  // The layer and head this data belongs to (so playback can tell when the CURRENT frame has arrived).
  forLayer?: number;
  // See forLayer.
  forHead?: number;
  // An error message, if a request failed.
  error?: string;
  // The camera results with every array already decoded.
  camera?: DecodedCamera;
  // Per-token size of the attention block's output, length S.
  attnOutNorm?: Tensor;
  // Per-token size of the MLP block's output, length S.
  mlpOutNorm?: Tensor;
  // Per-token size of the residual stream after this layer, length S.
  residPostNorm?: Tensor;
};

// The camera response with its base64 arrays turned into Tensors. Everything else is passed through unchanged.
export type DecodedCamera = {
  // True when the maps are value-weighted shares instead of raw attention.
  valueWeighted: boolean;
  // The map every card draws (raw attention, or value-weighted shares).
  attention: Tensor;
  // Value-weighted mode only: the original attention weights.
  rawAttention?: Tensor;
  // Value-weighted mode only: each key's contribution size.
  contributionSizes?: Tensor;
  // Value-weighted mode only: total size of the pieces each row wrote.
  rowTotals?: Tensor;
  // B': the position-only expectation.
  baseline: Tensor;
  // S: the surprise map.
  surprise: Tensor;
  // p[lag].
  lagProfile: Tensor;
  // Rows behind each lag.
  rowsPerLag: Tensor;
  // 1 = trusted lag, 0 = pooled tail.
  trustedLags: Tensor;
  // Shared value for the pooled tail.
  pooledValue: number | null;
  // Camera boxes, strongest first.
  picks: CameraPick[];
  // Minimum valid taps used.
  minTaps: number;
  // Kernel length used.
  kernelLength: number;
  // Rows the camera searched.
  searchRows: [number, number];
  // The selected step's row.
  selectedRow: number;
  // Colour maximum for the attention and baseline cards.
  mainMax: number;
  // Colour maximum for the surprise card.
  surpriseMax: number;
};

/**
 * Decode every array in a camera response. Takes in the raw response; returns a DecodedCamera.
 */
function decodeCamera(response: CameraResponse): DecodedCamera {
  // Field by field: decode the arrays, copy the plain values.
  return {
    valueWeighted: response.value_weighted,
    attention: decodeArray(response.attention),
    // The three value-weighted extras are only present in that mode; "?" and the ternary keep them undefined otherwise.
    rawAttention: response.raw_attention ? decodeArray(response.raw_attention) : undefined,
    contributionSizes: response.contribution_sizes ? decodeArray(response.contribution_sizes) : undefined,
    rowTotals: response.row_totals ? decodeArray(response.row_totals) : undefined,
    baseline: decodeArray(response.baseline),
    surprise: decodeArray(response.surprise),
    lagProfile: decodeArray(response.lag_profile),
    rowsPerLag: decodeArray(response.rows_per_lag),
    trustedLags: decodeArray(response.trusted_lags),
    pooledValue: response.pooled_value,
    picks: response.picks,
    minTaps: response.min_taps,
    kernelLength: response.kernel_length,
    searchRows: response.search_rows,
    selectedRow: response.selected_row,
    mainMax: response.main_max,
    surpriseMax: response.surprise_max,
  };
}

/**
 * Fetch both endpoints for one prompt and return the decoded data.
 * Takes in the run id, prompt index, layer, head, step and camera settings; returns a Promise of PromptLayerData.
 */
async function fetchOnePrompt(
  runId: string,
  promptIdx: number,
  layer: number,
  head: number,
  step: number,
  settings: CameraSettings,
): Promise<PromptLayerData> {
  // Start both requests at once and wait for both (like asyncio.gather), which is faster than one after the other.
  const [cameraResponse, mlpResponse] = await Promise.all([
    // The attention camera for the chosen head.
    api.camera(runId, promptIdx, layer, head, step, settings),
    // The attention / MLP / residual norms.
    api.mlp(runId, promptIdx, layer),
  ]);
  // Decode and package everything.
  return {
    // Finished loading.
    loading: false,
    // Which frame this is.
    forLayer: layer,
    // Which head.
    forHead: head,
    // Camera results.
    camera: decodeCamera(cameraResponse),
    // Attention-output norms.
    attnOutNorm: decodeArray(mlpResponse.attn_out_norm),
    // MLP-output norms.
    mlpOutNorm: decodeArray(mlpResponse.mlp_out_norm),
    // Residual-stream norms.
    residPostNorm: decodeArray(mlpResponse.resid_post_norm),
  };
}

/**
 * The hook itself. Takes in the current run (or null), layer, head, step and camera settings.
 * Returns one PromptLayerData per prompt in the run, in the same order as run.prompts.
 */
export function useLayerData(
  run: RunSummary | null,
  layer: number,
  head: number,
  step: number,
  settings: CameraSettings,
): PromptLayerData[] {
  // The remembered list of per-prompt results, starting empty.
  const [perPromptData, setPerPromptData] = useState<PromptLayerData[]>([]);

  // In "map" search mode the step doesn't change any result, so we send 0 and moving the step slider
  // doesn't trigger a new request. In "row" mode the step picks the row the camera searches.
  const stepForRequest = settings.search_mode === "row" ? step : 0;

  // Describe what to do whenever any input in the dependency list at the bottom changes.
  useEffect(() => {
    // Before any run exists there's nothing to fetch, so clear the results and stop.
    if (run === null) {
      // Empty list = no cards.
      setPerPromptData([]);
      // Leave the effect early.
      return;
    }

    // Flag that lets stale requests (from settings the user has already moved past) ignore their results.
    let cancelled = false;

    // Wait DEBOUNCE_MS before fetching; if the inputs change again sooner, the cleanup below cancels this timer.
    const timerId = setTimeout(() => {
      // Mark every prompt as loading, keeping the previous results visible underneath so the cards don't flash empty.
      setPerPromptData((previousList) => markAllLoading(previousList, run.prompts.length));
      // Start fetching each prompt's data; each card fills in as soon as its own data arrives.
      for (let promptIdx = 0; promptIdx < run.prompts.length; promptIdx++) {
        // Start the requests for this prompt.
        fetchOnePrompt(run.run_id, promptIdx, layer, head, stepForRequest, settings)
          .then((loadedData) => {
            // Ignore results that arrived after the user had already moved on.
            if (cancelled) return;
            // Replace only this prompt's entry (functional form, so we always work from the latest list).
            setPerPromptData((previousList) => replaceAt(previousList, promptIdx, loadedData));
          })
          .catch((error: Error) => {
            // Ignore errors from stale requests too.
            if (cancelled) return;
            // Store the error message so this prompt's cards can show it.
            setPerPromptData((previousList) =>
              // Record the failure for this frame, so playback can move on instead of waiting forever.
              replaceAt(previousList, promptIdx, { loading: false, error: error.message, forLayer: layer, forHead: head }),
            );
          });
      }
    }, DEBOUNCE_MS);

    // Cleanup: runs just before the effect runs again (or when the component disappears).
    return () => {
      // Stop a timer that hasn't fired yet.
      clearTimeout(timerId);
      // Mark any requests already started as stale.
      cancelled = true;
    };
    // Dependencies: re-run only when one of these changes.
  }, [run, layer, head, stepForRequest, settings]);

  // Hand the current results to whichever component called the hook.
  return perPromptData;
}

/**
 * Return a list of `count` entries, each marked loading but keeping any previous data it had.
 * Exists so cards keep showing their last image while new results load, instead of going blank.
 */
function markAllLoading(previousList: PromptLayerData[], count: number): PromptLayerData[] {
  // Build the new list here.
  const loadingList: PromptLayerData[] = [];
  // One entry per prompt.
  for (let promptIdx = 0; promptIdx < count; promptIdx++) {
    // The previous entry, if there was one ("?? {}" gives an empty object when there wasn't).
    const previousEntry = previousList[promptIdx] ?? {};
    // Copy its fields ("..." spreads an object's fields, like {**d} in Python), then set loading and clear the error.
    loadingList.push({ ...previousEntry, loading: true, error: undefined });
  }
  // Return the new list.
  return loadingList;
}

/**
 * Return a copy of a list with one entry replaced.
 * We copy instead of editing in place because React only redraws when it sees a NEW object.
 */
function replaceAt<T>(list: T[], targetIdx: number, newEntry: T): T[] {
  // Shallow copy (like list.copy() in Python).
  const updatedList = [...list];
  // Put the new entry at the target position.
  updatedList[targetIdx] = newEntry;
  // Return the copy.
  return updatedList;
}
