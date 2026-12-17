// The whole page: the model picker and run settings at the top, the inspector sliders, the controls
// section, three prompt columns (each with the attention, baseline and surprise cards and the MLP stub),
// the (stub) head-comparison panel, and the collapsible explanations section at the bottom.
//
// App owns all the important state (the prompts, the finished run, the selected layer/head/step) and
// passes pieces of it down to child components as props. Children report changes back up by calling
// functions App gives them (onChange, onPickStep, onLayer...). This "state lives at the top, flows down"
// pattern is the core idea of React.

// First we'll import React's two hooks: useState (remembered values) and useEffect (run code at the right moments).
import { useEffect, useState } from "react";
// Next we'll import our API functions and the types we use.
import { api, DEFAULT_CAMERA_SETTINGS, type CameraSettings, type ModelSpec, type RunSummary } from "./api";
// Now we'll import every child component.
import PromptColumn from "./components/PromptColumn";
import InspectorControls from "./components/InspectorControls";
import { AttentionCard, BaselineCard, HoverReadout, SurpriseCard } from "./components/CameraCards";
import ControlsSection from "./components/ControlsSection";
import ExplanationsSection from "./components/ExplanationsSection";
import type { Cell } from "./components/Heatmap";
import MlpPanel from "./components/MlpPanel";
import HeadComparePanel from "./components/HeadComparePanel";
// Finally we'll import our data-fetching hook.
import { useLayerData } from "./useLayerData";
// Automatic playback of the layer/head sliders.
import { usePlayback } from "./usePlayback";
// The playback row under the sliders.
import PlaybackControls from "./components/PlaybackControls";
// The token-ranking scan (one scan covers every prompt).
import { useScan } from "./useScan";
// The per-prompt ranking card.
import TokenRankingCard from "./components/TokenRankingCard";

// The three column letters, in order. Written as a constant near the top, like a Python UPPER_CASE constant.
const COLUMN_LABELS = ["A", "B", "C"];

/**
 * The top-level component. Takes no props; returns the JSX for the whole page.
 */
export default function App() {
  // ======================= State: settings for the next run =======================
  // Each useState line creates one remembered value plus the function that changes it. Calling the
  // setter (e.g. setModelId("x")) stores the new value and makes React redraw App with it.

  // The model picker's options, filled in from the backend when the page opens.
  const [models, setModels] = useState<ModelSpec[]>([]);
  // The model chosen in the picker.
  const [modelId, setModelId] = useState("");
  // Whether the backend is serving fake data (shows a warning badge).
  const [fakeMode, setFakeMode] = useState(false);
  // The text in the three prompt boxes.
  const [prompts, setPrompts] = useState(["", "", ""]);
  // How many tokens to generate per prompt.
  const [maxTokens, setMaxTokens] = useState(100);
  // Whether to wrap prompts in the chat template.
  const [useChatTemplate, setUseChatTemplate] = useState(true);

  // ======================= State: the finished run and what we're inspecting =======================
  // The latest finished run, or null before the first run (or after a prompt is edited).
  const [run, setRun] = useState<RunSummary | null>(null);
  // True while the backend is generating.
  const [running, setRunning] = useState(false);
  // An error message to show at the top, or null when there's nothing wrong.
  const [error, setError] = useState<string | null>(null);
  // The selected layer.
  const [layer, setLayer] = useState(0);
  // The selected head.
  const [head, setHead] = useState(0);
  // The selected generation step.
  const [step, setStep] = useState(0);
  // The attention camera's settings, shared by all three columns.
  const [cameraSettings, setCameraSettings] = useState<CameraSettings>(DEFAULT_CAMERA_SETTINGS);
  // The cell under the mouse in each column (one entry per column, null = not hovering).
  // Each column has its own, so all three of a column's cards highlight the same cell.
  const [hoverCells, setHoverCells] = useState<(Cell | null)[]>([null, null, null]);

  // ======================= Load the model list once, when the page opens =======================
  // An effect with an empty dependency list [] runs once, right after the first draw.
  useEffect(() => {
    // Ask whether the server is in fake mode. Ignore failures here; the model list below reports them.
    api
      .health()
      .then((health) => setFakeMode(health.fake_mode))
      .catch(() => {});
    // Fetch the list of models for the picker.
    api
      .listModels()
      .then((response) => {
        // Fill the picker.
        setModels(response.models);
        // Pre-select the model that's already loaded, otherwise the first one in the list (or "" if the list is empty).
        setModelId(response.loaded_model ?? response.models[0]?.model_id ?? "");
      })
      // If this fails, the backend probably isn't running, so say that plainly.
      .catch((err: Error) => setError(`Can't reach the backend: ${err.message}`));
  }, []);

  /**
   * Runs when the Run button is clicked: send the prompts to the backend and store the finished run.
   * It's async because it waits for the backend, which can take many seconds.
   */
  async function handleRun() {
    // Lock the controls and show "Generating…".
    setRunning(true);
    // Clear any old error.
    setError(null);
    // try/catch/finally works just like Python's try/except/finally.
    try {
      // Ask the backend to generate for every prompt, and wait for the result.
      const summary = await api.createRun({
        // The model chosen in the picker.
        model_id: modelId,
        // All three boxes; the backend drops empty ones.
        prompts: prompts,
        // The generation limit.
        max_tokens: maxTokens,
        // The chat-template checkbox.
        use_chat_template: useChatTemplate,
      });
      // Store the run; this redraws the page with the outputs and sliders.
      setRun(summary);
      // Keep the current layer if this model has it; otherwise move to the model's last layer.
      setLayer(Math.min(layer, summary.model.n_layers - 1));
      // Same for the head.
      setHead(Math.min(head, summary.model.n_heads - 1));
      // Start at the first generated token.
      setStep(0);
    } catch (err) {
      // Show what went wrong. "as Error" tells TypeScript what kind of object err is.
      setError((err as Error).message);
    } finally {
      // Whether it worked or not, unlock the controls.
      setRunning(false);
    }
  }

  /**
   * Runs when the user types in a prompt box. Takes in the column index and its new text.
   */
  function handlePromptChange(columnIdx: number, newText: string) {
    // Copy the prompts list (React needs a NEW list to notice the change; see replaceAt in useLayerData.ts).
    const updatedPrompts = [...prompts];
    // Put the new text in this column.
    updatedPrompts[columnIdx] = newText;
    // Store the new list.
    setPrompts(updatedPrompts);
    // Editing a prompt means the old results no longer match the boxes, so clear the run.
    setRun(null);
  }

  /**
   * Runs when a control changes. Takes in only the fields that changed and merges them into the settings.
   */
  function handleCameraChange(changes: Partial<CameraSettings>) {
    // Build a NEW settings object (React only redraws on a new object): old fields, then the changed ones on top.
    setCameraSettings((previous) => ({ ...previous, ...changes }));
  }

  /**
   * Runs when the mouse moves over (or leaves) any map in a column. Takes in the column index and the cell.
   */
  function handleHover(columnIdx: number, cell: Cell | null) {
    // Copy the list (React needs a new object to notice the change).
    const updatedHoverCells = [...hoverCells];
    // Store this column's hovered cell.
    updatedHoverCells[columnIdx] = cell;
    // Save it.
    setHoverCells(updatedHoverCells);
  }

  // ======================= Values derived from state (recomputed on every draw) =======================
  // Fetch the camera results and MLP norms for the current run/layer/head/settings (one entry per prompt).
  const layerData = useLayerData(run, layer, head, step, cameraSettings);

  // Playback is "ready" to advance once the CURRENT layer/head has finished loading for every prompt
  // (a failed prompt counts as finished, so playback never waits forever).
  let frameReady = layerData.length > 0;
  // Check each prompt's data.
  for (const promptData of layerData) {
    // Not ready if it's still loading or still showing a different frame.
    if (promptData.loading || promptData.forLayer !== layer || promptData.forHead !== head) {
      // One unfinished prompt is enough to wait.
      frameReady = false;
    }
  }
  // The token-ranking scan over every layer x head, with the current settings.
  const tokenScan = useScan(run, step, cameraSettings);

  // Automatic playback of the layer and head sliders (all its state lives in the hook).
  const playback = usePlayback({
    nLayers: run ? run.model.n_layers : 1,
    nHeads: run ? run.model.n_heads : 1,
    layer,
    head,
    setLayer,
    setHead,
    ready: frameReady,
  });

  // The minimum taps Python actually used, shown next to the evidence slider (from the first prompt with results).
  let minTapsUsed: number | null = null;
  // Look through the prompts' results.
  for (const promptData of layerData) {
    // Take the first one that has camera results.
    if (promptData.camera !== undefined) {
      // Python's value.
      minTapsUsed = promptData.camera.minTaps;
      // One is enough; they all use the same settings.
      break;
    }
  }

  // The step slider's maximum: the largest generated-token index across the prompts.
  let maxStep = 0;
  // Only meaningful once a run exists.
  if (run !== null) {
    // Check every prompt's answer length.
    for (const promptSummary of run.prompts) {
      // Keep the largest last index seen so far.
      maxStep = Math.max(maxStep, promptSummary.n_generated - 1);
    }
  }

  // The picker's currently selected model entry (to show the "untested" warning). .find returns undefined if no match.
  const selectedModel = models.find((model) => model.model_id === modelId);

  // The backend drops empty prompt boxes, so run.prompts can be shorter than 3. Work out which entry of
  // run.prompts belongs to each column, using null for columns that were left empty.
  const runIdxForColumn: (number | null)[] = [];
  // The next run.prompts entry to hand out.
  let nextRunIdx = 0;
  // Walk the three boxes in order.
  for (const promptText of prompts) {
    // Empty (or only spaces) boxes were skipped by the backend.
    if (promptText.trim() === "") {
      // This column has no results.
      runIdxForColumn.push(null);
    } else {
      // This column got the next result.
      runIdxForColumn.push(nextRunIdx);
      // Move on to the following result.
      nextRunIdx += 1;
    }
  }

  // ======================= What to draw =======================
  return (
    <div className="app">
      {/* ----- Top bar: title, fake-mode badge, model picker, run settings, Run button ----- */}
      <header>
        {/* The app's name. */}
        <h1>tylerscope</h1>
        {/* Only show the badge when the backend is serving fake data. */}
        {fakeMode && <span className="badge">FAKE DATA MODE</span>}
        {/* The model picker dropdown. */}
        <select
          // Show the chosen model.
          value={modelId}
          // Store a new choice when the user picks one.
          onChange={(event) => setModelId(event.target.value)}
          // Lock it while generating.
          disabled={running}
        >
          {/* One <option> per model, built with .map (a list comprehension that produces markup). */}
          {models.map((model) => (
            // key identifies each option between redraws; value is what setModelId receives.
            <option key={model.model_id} value={model.model_id}>
              {model.label} · ~{model.approx_gb} GB · {model.status}
            </option>
          ))}
        </select>
        {/* The generation limit. */}
        <label>
          Max tokens{" "}
          <input
            // A number box.
            type="number"
            // Smallest allowed value.
            min={1}
            // Largest allowed value (matches MAX_TOKENS_LIMIT in app.py).
            max={300}
            // Show the current value.
            value={maxTokens}
            // The box gives us text, so convert it to a number before storing it.
            onChange={(event) => setMaxTokens(Number(event.target.value))}
          />
        </label>
        {/* The chat-template switch. */}
        <label>
          <input
            // A checkbox.
            type="checkbox"
            // Ticked or not.
            checked={useChatTemplate}
            // For checkboxes the new state is in event.target.checked.
            onChange={(event) => setUseChatTemplate(event.target.checked)}
          />{" "}
          Chat template
        </label>
        {/* The Run button. onClick={handleRun} passes the function itself (no parentheses), so it runs on click, not now. */}
        <button onClick={handleRun} disabled={running || modelId === ""}>
          {/* A ternary (condition ? a : b) is Python's "a if condition else b". */}
          {running ? "Generating…" : "Run"}
        </button>
      </header>

      {/* Warn when the chosen model's attention capture hasn't been checked yet. "?." stops safely if selectedModel is undefined. */}
      {selectedModel?.status === "untested" && (
        <div className="notice">This model's attention capture hasn't been verified yet (see scripts/).</div>
      )}
      {/* Show any error message. */}
      {error && <div className="notice error">{error}</div>}

      {/* ----- The sliders, once there's a run to inspect ----- */}
      {run && (
        <InspectorControls
          // Layer slider range.
          nLayers={run.model.n_layers}
          // Head slider range.
          nHeads={run.model.n_heads}
          // Step slider range.
          maxStep={maxStep}
          // Current selections.
          layer={layer}
          head={head}
          step={step}
          // Moving a slider by hand also pauses playback (grabbing a slider = pause).
          onLayer={(value) => {
            // Pause first (does nothing if playback isn't running).
            playback.interrupt();
            // Then move the slider.
            setLayer(value);
          }}
          onHead={(value) => {
            // Pause first.
            playback.interrupt();
            // Then move the slider.
            setHead(value);
          }}
          onStep={(value) => {
            // Pause first.
            playback.interrupt();
            // Then move the slider.
            setStep(value);
          }}
        />
      )}

      {/* ----- Automatic playback of the layer/head sliders, directly under them ----- */}
      {run && (
        <PlaybackControls
          playing={playback.playing}
          paused={playback.paused}
          mode={playback.mode}
          holdSeconds={playback.holdSeconds}
          loop={playback.loop}
          positionLabel={`layer ${layer} / ${run.model.n_layers - 1} · head ${head} / ${run.model.n_heads - 1}`}
          onPlay={playback.play}
          onPause={playback.pause}
          onModeChange={playback.setMode}
          onHoldChange={playback.setHoldSeconds}
          onLoopChange={playback.setLoop}
        />
      )}

      {/* ----- Controls for the camera cards, grouped by the card each control changes ----- */}
      <ControlsSection settings={cameraSettings} onChange={handleCameraChange} minTapsUsed={minTapsUsed} />

      {/* ----- The three prompt columns ----- */}
      <main className="columns">
        {/* Build one column per label. Unlike a one-line .map, this callback has a body with several steps. */}
        {COLUMN_LABELS.map((label, columnIdx) => {
          // Which run.prompts entry belongs to this column (null if the box was empty).
          const runIdx = runIdxForColumn[columnIdx];
          // This column's results, if a run exists and the column was used.
          const summary = run !== null && runIdx !== null ? run.prompts[runIdx] : undefined;
          // This column's fetched tensors, if any.
          const data = runIdx !== null ? layerData[runIdx] : undefined;
          // Shorter answers stop early, so clamp the global step to this prompt's last generated token.
          const stepForPrompt = summary ? Math.min(step, summary.n_generated - 1) : 0;
          // Draw the column.
          return (
            // key tells React which column is which between redraws.
            <div className="column" key={label}>
              {/* The prompt box and its generated tokens. */}
              <PromptColumn
                // "A", "B", or "C".
                label={label}
                // This column's text.
                value={prompts[columnIdx]}
                // Update this column's text when the user types.
                onChange={(newText) => handlePromptChange(columnIdx, newText)}
                // This column's results (or undefined).
                summary={summary}
                // The clamped step, so the right token is highlighted.
                step={stepForPrompt}
                // Clicking a token moves the global step slider.
                onPickStep={setStep}
                // Lock while generating.
                disabled={running}
              />
              {/* Any error for this column. */}
              {summary && data?.error && <div className="panel error">Camera: {data.error}</div>}
              {/* First load for this column: nothing to show yet. */}
              {summary && data && data.camera === undefined && !data.error && <div className="panel">Loading cards…</div>}
              {/* The three camera cards, once results exist. "<>...</>" groups elements without adding a wrapper. */}
              {summary && data?.camera && (
                <>
                  {/* Exact numbers for the hovered cell, shared by the three cards below. */}
                  <HoverReadout camera={data.camera} tokens={summary.tokens} hoverCell={hoverCells[columnIdx]} />
                  {/* Card 1: real attention with the camera boxes. */}
                  <AttentionCard
                    camera={data.camera}
                    tokens={summary.tokens}
                    updating={data.loading}
                    hoverCell={hoverCells[columnIdx]}
                    onHover={(cell) => handleHover(columnIdx, cell)}
                  />
                  {/* Card 2: what position alone predicts. */}
                  <BaselineCard
                    camera={data.camera}
                    tokens={summary.tokens}
                    updating={data.loading}
                    hoverCell={hoverCells[columnIdx]}
                    onHover={(cell) => handleHover(columnIdx, cell)}
                  />
                  {/* Card 3: what the camera searches. */}
                  <SurpriseCard
                    camera={data.camera}
                    tokens={summary.tokens}
                    updating={data.loading}
                    hoverCell={hoverCells[columnIdx]}
                    onHover={(cell) => handleHover(columnIdx, cell)}
                  />
                </>
              )}
              {/* Which key tokens the camera keeps landing on, over every layer x head (this prompt's part of the scan). */}
              {summary && runIdx !== null && (
                <TokenRankingCard
                  result={tokenScan.status?.results?.[runIdx]}
                  status={tokenScan.status}
                  scannedSettings={tokenScan.scannedSettings}
                  outOfDate={tokenScan.outOfDate}
                  onScan={tokenScan.start}
                />
              )}
              {/* MLP-flow stub at the position that predicted the selected token. */}
              {summary && data && (
                <MlpPanel
                  attnOutNorm={data.attnOutNorm}
                  mlpOutNorm={data.mlpOutNorm}
                  residPostNorm={data.residPostNorm}
                  position={summary.n_prompt_tokens - 1 + stepForPrompt}
                  loading={data.loading && data.attnOutNorm === undefined}
                />
              )}
            </div>
          );
        })}
      </main>

      {/* ----- The cross-prompt head comparison, once there's a run ----- */}
      {run && <HeadComparePanel runId={run.run_id} layer={layer} />}

      {/* ----- What each card shows and the equations behind it (collapsible) ----- */}
      <ExplanationsSection />
    </div>
  );
}
