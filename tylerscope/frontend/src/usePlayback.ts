// A custom hook that plays the layer and/or head sliders automatically, like flipping through the frames of
// the summer GIFs. It lives in its own file so other cards (e.g. the MLP cards later) can reuse it.
//
// How it moves:
//   "layer": layer 0 -> last layer (head stays where it is)
//   "head":  head 0 -> last head (layer stays where it is)
//   "both":  heads inside layers, like reading a table row by row:
//            layer 0 / head 0, 1, ... last, then layer 1 / head 0, 1, ... and so on
// How it waits: it only advances once the current frame has loaded for every prompt (`ready`), then holds
// for `holdSeconds` so the frame can actually be seen.

// First we'll import the React hooks we build on.
import { useEffect, useState } from "react";

// What the playback moves.
export type PlaybackMode = "layer" | "head" | "both";

// The inputs the hook needs from the page.
type PlaybackInputs = {
  // Number of layers in the model.
  nLayers: number;
  // Number of heads per layer.
  nHeads: number;
  // Current layer.
  layer: number;
  // Current head.
  head: number;
  // Set the layer (the page's own setter).
  setLayer: (value: number) => void;
  // Set the head.
  setHead: (value: number) => void;
  // True once the current layer/head has finished loading for every prompt.
  ready: boolean;
};

/**
 * Work out the next frame. Takes in the mode, the current position and the sizes.
 * Returns the next { layer, head }, or null if the current frame was the last one.
 */
function nextFrame(mode: PlaybackMode, layer: number, head: number, nLayers: number, nHeads: number) {
  // Layer only: move down one layer.
  if (mode === "layer") {
    // null once we're on the last layer.
    return layer + 1 < nLayers ? { layer: layer + 1, head } : null;
  }
  // Head only: move across one head.
  if (mode === "head") {
    // null once we're on the last head.
    return head + 1 < nHeads ? { layer, head: head + 1 } : null;
  }
  // Both, heads inside layers: next head in this layer if there is one...
  if (head + 1 < nHeads) {
    // Same layer, next head.
    return { layer, head: head + 1 };
  }
  // ...otherwise the first head of the next layer, if there is one.
  return layer + 1 < nLayers ? { layer: layer + 1, head: 0 } : null;
}

/**
 * The hook. Takes in PlaybackInputs; returns the playback state and the functions the controls call.
 */
export function usePlayback({ nLayers, nHeads, layer, head, setLayer, setHead, ready }: PlaybackInputs) {
  // Is playback running right now?
  const [playing, setPlaying] = useState(false);
  // Was it paused part-way through (so the next Play resumes instead of restarting from 0)?
  const [paused, setPaused] = useState(false);
  // What it moves.
  const [mode, setModeState] = useState<PlaybackMode>("both");
  // How long each loaded frame stays on screen, in seconds.
  const [holdSeconds, setHoldSeconds] = useState(1);
  // Start again from 0 after the last frame instead of stopping.
  const [loop, setLoop] = useState(false);

  /**
   * Put the sliders on the first frame for the current mode (0 for whatever is being played).
   */
  function goToStart() {
    // Layer playback (and "both") starts at layer 0.
    if (mode !== "head") setLayer(0);
    // Head playback (and "both") starts at head 0.
    if (mode !== "layer") setHead(0);
  }

  /**
   * Play button: resume after a pause, otherwise start from 0 (like the summer GIFs).
   */
  function play() {
    // A fresh start resets the sliders to the first frame.
    if (!paused) goToStart();
    // No longer paused.
    setPaused(false);
    // Start (or resume) moving.
    setPlaying(true);
  }

  /**
   * Pause button: stop moving but remember that we're part-way through.
   */
  function pause() {
    // Stop moving.
    setPlaying(false);
    // The next Play resumes from here.
    setPaused(true);
  }

  /**
   * Called when the user grabs a slider by hand: pause, but only if playback was running.
   */
  function interrupt() {
    // Nothing to do if we weren't playing.
    if (playing) pause();
  }

  /**
   * Change what's being played. A new mode means a new sweep, so the next Play starts from 0.
   */
  function setMode(newMode: PlaybackMode) {
    // Stop any current playback.
    setPlaying(false);
    // Forget the paused position.
    setPaused(false);
    // Store the new mode.
    setModeState(newMode);
  }

  // The engine of the playback: whenever a frame has finished loading, wait holdSeconds, then advance.
  useEffect(() => {
    // Only while playing, and only once the current frame is on screen for every prompt.
    if (!playing || !ready) return;
    // Wait for the hold time before moving on.
    const timerId = setTimeout(() => {
      // Where to go next.
      const next = nextFrame(mode, layer, head, nLayers, nHeads);
      // There is a next frame: move the sliders to it.
      if (next !== null) {
        // New layer (unchanged in head-only mode).
        setLayer(next.layer);
        // New head (unchanged in layer-only mode).
        setHead(next.head);
      // We were on the last frame and looping is on: back to the first frame.
      } else if (loop) {
        // Reset whatever is being played to 0.
        goToStart();
      // Last frame, no loop: stop. Not "paused", so the next Play starts from 0 again.
      } else {
        // Stop moving.
        setPlaying(false);
        // A finished sweep isn't a pause.
        setPaused(false);
      }
    }, holdSeconds * 1000);
    // If anything changes before the timer fires (e.g. the user pauses), cancel it.
    return () => clearTimeout(timerId);
    // Re-run whenever the frame, readiness or settings change. (goToStart, setLayer and setHead only use
    // values already listed here or stable setters, so they don't need to be listed.)
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [playing, ready, mode, layer, head, nLayers, nHeads, holdSeconds, loop]);

  // Hand back everything the controls need.
  return { playing, paused, mode, setMode, holdSeconds, setHoldSeconds, loop, setLoop, play, pause, interrupt };
}
