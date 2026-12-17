// A custom hook for the token-ranking scan: start it, poll its progress, and notice when the settings have
// changed since it ran (so the cards can say "out of date: scan again"). One scan covers every prompt in
// the run; each prompt's card shows its own part of the results. All counting happens in Python.

// First we'll import the React hooks we build on.
import { useEffect, useState } from "react";
// The API functions and types.
import { api, type CameraSettings, type RunSummary, type ScanStatus } from "./api";

// How often to ask the backend for progress while a scan runs, in milliseconds.
const POLL_MS = 500;

/**
 * Build a text "fingerprint" of everything that changes a scan's result: the run, every camera setting, and
 * the step (but only in "row" search mode, where the step decides which row the camera searches).
 * Two scans with the same fingerprint would give the same answer.
 */
function scanFingerprint(run: RunSummary | null, step: number, settings: CameraSettings): string {
  // JSON.stringify turns the object into comparable text (like json.dumps).
  return JSON.stringify({ run: run?.run_id ?? null, settings, step: settings.search_mode === "row" ? step : null });
}

/**
 * The hook. Takes in the current run, step and camera settings.
 * Returns the scan's status, the settings it used, whether it's out of date, and a function to start a new one.
 */
export function useScan(run: RunSummary | null, step: number, settings: CameraSettings) {
  // The job being polled (null = no scan started for this run).
  const [jobId, setJobId] = useState<string | null>(null);
  // The latest progress / results from the backend.
  const [status, setStatus] = useState<ScanStatus | null>(null);
  // The fingerprint of the settings the current scan used.
  const [scannedFingerprint, setScannedFingerprint] = useState<string | null>(null);
  // The settings the current scan used (to describe them on the card).
  const [scannedSettings, setScannedSettings] = useState<CameraSettings | null>(null);

  // A new run makes any old scan meaningless, so forget it.
  useEffect(() => {
    // No job to poll.
    setJobId(null);
    // No status.
    setStatus(null);
    // No fingerprint.
    setScannedFingerprint(null);
    // No settings.
    setScannedSettings(null);
  }, [run]);

  /**
   * Start a scan with the current settings (the "Scan all layers and heads" button).
   */
  async function start() {
    // Nothing to scan without a run.
    if (run === null) return;
    // Remember exactly which settings this scan uses.
    setScannedFingerprint(scanFingerprint(run, step, settings));
    // And keep a copy to describe on the card.
    setScannedSettings(settings);
    // Show a running state straight away, before the backend replies.
    setStatus({ status: "running", done: 0, total: 1, error: null, results: null });
    // Ask the backend to start (it returns immediately; the work happens in the background).
    try {
      // Start the job.
      const started = await api.startScan(run.run_id, step, settings);
      // Begin polling it.
      setJobId(started.job_id);
    } catch (error) {
      // Show why it couldn't start.
      setStatus({ status: "error", done: 0, total: 1, error: (error as Error).message, results: null });
    }
  }

  // Poll the job every POLL_MS until it stops running.
  useEffect(() => {
    // Nothing to poll yet.
    if (jobId === null) return;
    // Lets a stale poll loop (from an older job) stop itself.
    let cancelled = false;
    // The pending timer, so cleanup can cancel it.
    let timerId: ReturnType<typeof setTimeout> | undefined;

    /**
     * Ask for progress once, then schedule the next ask if the scan is still running.
     */
    async function poll() {
      // Network calls can fail; report rather than crash.
      try {
        // Latest progress.
        const latest = await api.scanStatus(jobId!);
        // Ignore answers for a job we've moved on from.
        if (cancelled) return;
        // Store it (this redraws the cards).
        setStatus(latest);
        // Keep polling while it's running.
        if (latest.status === "running") timerId = setTimeout(poll, POLL_MS);
      } catch (error) {
        // Ignore failures from a stale loop.
        if (cancelled) return;
        // Show the error on the cards.
        setStatus({ status: "error", done: 0, total: 1, error: (error as Error).message, results: null });
      }
    }

    // First ask straight away.
    poll();
    // Cleanup: stop this loop when the job changes or the page goes away.
    return () => {
      // Mark the loop stale.
      cancelled = true;
      // Cancel the next scheduled ask.
      if (timerId !== undefined) clearTimeout(timerId);
    };
  }, [jobId]);

  // Out of date when the settings (or run, or row-mode step) differ from what the scan used.
  const outOfDate = scannedFingerprint !== null && scannedFingerprint !== scanFingerprint(run, step, settings);
  // Hand everything to the page.
  return { status, scannedSettings, outOfDate, start };
}
