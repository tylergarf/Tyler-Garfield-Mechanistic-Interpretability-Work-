// The small playback row directly under the layer/head/step sliders: play/pause, what to play, how long
// each frame is held, and whether to loop. It holds no state itself; usePlayback (via App) owns it.

// The playback mode type.
import type { PlaybackMode } from "../usePlayback";

// The inputs this component expects.
type Props = {
  // Is playback running?
  playing: boolean;
  // Was it paused part-way through (the button then says "Resume")?
  paused: boolean;
  // What's being played.
  mode: PlaybackMode;
  // Seconds each loaded frame stays on screen.
  holdSeconds: number;
  // Start again from 0 after the last frame?
  loop: boolean;
  // Where the playback is, e.g. "layer 3 · head 7".
  positionLabel: string;
  // Start or resume.
  onPlay: () => void;
  // Pause.
  onPause: () => void;
  // Change what's played.
  onModeChange: (mode: PlaybackMode) => void;
  // Change the hold time.
  onHoldChange: (seconds: number) => void;
  // Turn looping on or off.
  onLoopChange: (loop: boolean) => void;
};

/**
 * Draw the playback row. Takes in Props; returns the JSX.
 */
export default function PlaybackControls(props: Props) {
  // The label on the play button: "Pause" while playing, "Resume" after a pause, otherwise "Play from 0".
  const playLabel = props.playing ? "Pause" : props.paused ? "Resume" : "Play from 0";
  // One row of controls.
  return (
    <div className="playback-row">
      {/* Play / pause in one button. */}
      <button onClick={props.playing ? props.onPause : props.onPlay}>
        {/* A Tabler-style text icon isn't available here, so plain symbols keep it simple. */}
        {props.playing ? "⏸" : "▶"} {playLabel}
      </button>
      {/* What to play. */}
      <label className="inline">
        Play
        <select value={props.mode} onChange={(event) => props.onModeChange(event.target.value as PlaybackMode)}>
          <option value="both">layers and heads (heads inside layers)</option>
          <option value="layer">layers only</option>
          <option value="head">heads only</option>
        </select>
      </label>
      {/* Hold time per frame. */}
      <label className="inline">
        Hold each frame
        <input
          type="range"
          min={0.2}
          max={5}
          step={0.1}
          value={props.holdSeconds}
          onChange={(event) => props.onHoldChange(Number(event.target.value))}
        />
        <strong>{props.holdSeconds.toFixed(1)} s</strong>
      </label>
      {/* Loop checkbox. */}
      <label className="inline">
        <input type="checkbox" checked={props.loop} onChange={(event) => props.onLoopChange(event.target.checked)} /> Loop
      </label>
      {/* Where we are, plus a reminder that grabbing a slider pauses. */}
      <span className="hint">
        {props.positionLabel}
        {props.playing && " · grab a slider to pause"}
      </span>
    </div>
  );
}
