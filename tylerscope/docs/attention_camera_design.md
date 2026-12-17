# Attention camera: design notes

Working notes for the "most interesting attention pattern" camera in the attention panel.
Decisions are recorded as they're made.

**Status: implemented.** Maths in `backend/tylerscope/camera.py`, served by the `/camera` endpoint in
`app.py`, drawn by the cards in `frontend/src/components/CameraCards.tsx`. Every step is rebuilt by hand
and asserted against `camera.py` in `notebooks/01_attention_camera_walkthrough.ipynb`.

## Goal

The summer camera locked onto the highest-attention spot, which is almost always the attention
sink. The new camera locks onto the most *surprising* spot: attention that the head's own
positional habits don't explain. For this project that mostly means content lookups, where many
queries reach back to the same specific token because of what it is.

## Scope (decided)

One run of the method works on one attention map: one prompt, one layer, one head, and every row
(prompt + generated tokens). Everything "expected" is learned from that same map (option (a):
compare the head against its own habits). Moving the layer or head slider recomputes; moving the
step slider only highlights a row.

## Pipeline

1. **Raw map** `A[q, k]`: row = query, column = key, causal (k <= q), each row sums to 1.
2. **Lag view** `L[q, lag] = A[q, k]` with `lag = q - k` (inverse `k = q - lag`). One-to-one
   reshuffle: fixed-distance stripes in A become vertical columns in L; a single key column in A
   (sink, lookups) becomes a diagonal in L.
   **Lag profile** `p[lag]` = average of column `lag` of L over the rows that can see that far,
   skipping the key-0 (sink) entries. One profile for the whole head.
   **Thin lags (decided: pooled tail, option b):** a lag needs at least 20 rows behind its average
   (fixed for now). All lags below that threshold share one value: the average of every cell in
   that group, so a single lookup can't turn itself into a "habit".
3. **Baseline** `B[q, k]`, per row (decided: per-row sink, Tyler's version):
   - `B[q, 0] = A[q, 0]` (the sink gets exactly what it really got in that row)
   - for `k = 1..q`: `B[q, k] = p[q - k] * (1 - A[q, 0]) / sum_{j=1..q} p[q - j]`
   Why per-row instead of one head-wide sink share: with a fixed share, rows that happened to use
   the sink less look "above expected" everywhere. Per-row removes that, and makes the sink's
   surprise exactly zero by construction.
4. **Surprise** `S[q, k] = max(0, A[q, k] * log(A[q, k] / B[q, k]))`. Each entry's share of the
   row's KL divergence from the baseline, keeping only "more than expected".
   **Near-zero baseline (decided: sink-preserving blend, lambda adjustable from the frontend):**
   - `B'[q, 0] = A[q, 0]` (untouched, so sink surprise stays exactly zero)
   - for `k = 1..q`: `B'[q, k] = (1 - lambda) * B[q, k] + lambda * (1 - A[q, 0]) / q`
   Mixes the lag-based spread with an even spread over the q non-sink keys; rows still sum to 1.
   Lambda caps how surprising a single cell can be (default 0.01). Surprise uses `B'` in place of `B`.
5. **Oriented kernels** on `S` (decided over plain smoothing): diagonal, column, row-span
   (default length 5); average only taps inside the visible triangle. Highest response = camera position +
   pattern type.
   - **Kernel length (decided): adjustable from the frontend.** Odd lengths only (so there is a
     centre tap), one length shared by all three kernel types.
   - **Minimum valid taps (decided): a proportion slider from 0 to 1**, with
     `min_taps = ceil(kernel_length * proportion)` (round before the ceil: a proportion
     of 12 * 0.05 is 0.6000000000000001, and 5 times that is 3.0000000000000004). Centres with fewer valid taps score 0. **0 means "any
     evidence counts"** (the centre is always valid, so effectively 1 tap); the UI says so next to
     the slider.
   - **Valid-tap weighting (decided: option c):** rank by the plain masked average (pattern strength)
     and report the valid-tap count next to it (confidence). The min-taps proportion does the
     "require enough evidence" filtering, so patterns next to the diagonal are not penalised.
   - **Rows searched (decided):** generated rows by default, with a toggle to include prompt rows.
   - **Kernel choice (decided): selectable from the frontend**: column only, diagonal only,
     row-span only, or "any" (max across all three, the original proposal).

## Planned visuals (stubs first)

- Attention panel: raw map with the camera box and its pattern type.
- **Baseline panel (decided)**: the step-3 map `B` in its own card, for each prompt independently,
  so the head's positional habits are visible on their own, and so COS / DICT / CONTROL baselines
  can be compared.
- Controls (decided): lambda slider, kernel-length slider, minimum-valid-taps proportion slider
  (0 to 1), kernel-type selector, and a generated-rows-only / all-rows toggle.

## Page layout (decided)

- **Inspector (unchanged):** the layer, head and step sliders stay where they are, as the top-level
  "what am I looking at" controls for every card.
- **Controls section:** dedicated section for the adjustable settings, **one group per card**, so
  it's clear what each control affects. Settings are **shared across all prompt columns** so COS /
  DICT / CONTROL are always compared apples to apples.
  - Baseline group: lambda.
  - Camera group: kernel length, minimum-valid-taps proportion (with the "0 = any evidence
    counts" note), kernel type, generated-rows / all-rows toggle, camera search-mode toggle, and
    top-N count, pattern-end fraction. Rule: controls that change the same part of a visual live together.
- **Explanations section:** dedicated, **collapsible** section, again one group per card, explaining
  each visual's equations in detail, typeset with **KaTeX**.

## Camera search mode (decided)

Toggle between **whole map** (best response anywhere in the searched rows; the box stays put while
the step slider moves) and **selected row** (only responses centred on the step slider's row; the
box follows the generation). Default: whole map.

## Number of camera boxes (decided)

**Top N, one per distinct pattern**, N adjustable 1 to 5 (default 1) in the camera group. Pick the best
response; then **follow the pattern** (decided: option a): walk from the pick's centre in both directions
along the winning kernel's line while that kernel's response stays at or above `pattern_end_fraction` x the
pick's score, and block a kernel-length x kernel-length square around every cell walked over (a strip as
long as the pattern). Pick the next best outside the blocked areas; repeat. Each box is labelled with rank,
kernel type, score, valid-tap count and the pattern's extent.

- `pattern_end_fraction` default **0.25, adjustable** in the camera group. 0 = follow while any response is
  left (merges everything on the line); 1 = block only the square around each box.
- Why not "block the whole line": two separate bursts of attention to the same key would merge into one.
- Explained in the web app's explanations section (camera group, "One box per pattern").
- **No box centred on key 0 (decided).** The sink's surprise is zero by construction, so a box centred there
  (possible with the diagonal and row-span kernels, whose taps reach keys 1 and 2) would only credit the sink
  with its neighbours' surprise, and inflate it in the token ranking. Pattern-following stops before key 0 too.

## Value-weighted attention (decided, implemented)

The "attention source" toggle (Kobayashi et al., 2020, "Attention is Not Only a Weight").

- **What is weighted (decided: transformed value norm).** Contribution size per key and head,
  `c[k] = ||v_k W_O^h||`: how big a vector head h writes to the residual stream per unit of attention on
  token k. Measured in `engine.head_contribution_vectors` by running the layer's own output projection on a
  vector that is zero except head h's slot, so it works for bf16 and 4-bit weights alike (bias subtracted).
- **Rows rescaled (decided).** `share[q, k] = A[q, k] c[k] / T[q]`, `T[q] = sum_j A[q, j] c[j]`, so every row sums
  to 1 again (`camera.value_weighted_attention`). `T[q]` is the total size of the pieces the row wrote (can
  exceed the size of their vector sum).
- **Whole pipeline (decided).** With the toggle on, the shares replace raw attention for every card: lag
  profile, baseline, surprise and camera. Card titles say "(value-weighted)".
- **Placement and default (decided).** Its own control group, first: "Attention source (all cards)".
  Default: raw attention.
- **Hover readout (decided).** In value-weighted mode: raw A, contribution size, weighted share, B', S, and the
  row's total size.
- **Tests.** Notebook section on a separate synthetic map with a planted "no-op lookup" (stronger attention,
  tiny value vector): raw -> camera picks it; value-weighted -> camera picks the real lookup. Smoke-test
  check 6: the per-head contribution vectors, weighted by attention and summed over keys and heads, rebuild
  the layer's real attention output.

## Token ranking scan (decided, implemented)

A card per prompt ranking the KEY tokens the camera lands on, over every layer x head.

- **Scope (decided):** every layer x every head, run in Python with all the current settings (attention source,
  kernel, evidence, top-N, pattern end, search mode incl. the step in row mode), regardless of playback.
- **What counts (decided):** the key token of each box centre; every box counts once (follows top-N).
- **Rankings (decided):** by position, with a toggle to merge positions with the same token text. Columns: rank,
  token, position(s), input/output, boxes, share; top 20 with "show all".
- **When it runs (decided):** a "Scan all layers and heads" button (one scan covers every prompt), run as a
  background job with a progress bar (`backend/tylerscope/scan.py`, `POST /api/runs/{id}/scan`,
  `GET /api/scans/{job}`). Changing any setting afterwards marks the ranking "out of date".
- Fresh layer captures made by the scan are not added to the layer cache, so a scan doesn't evict the layers
  being viewed.

## Open questions

None at the moment.
