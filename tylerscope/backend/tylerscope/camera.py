"""The attention camera: find the most SURPRISING attention pattern in one head's map.

This module holds every calculation behind the attention, baseline and surprise cards. The web app
and notebooks/01_attention_camera_walkthrough.ipynb both import it, and the notebook re-does each
step inline and asserts it matches these functions. The design and every decision behind it are in
docs/attention_camera_design.md.

Scope: one run works on ONE attention map (one prompt, one layer, one head, every row).

Pipeline (each step is one function below):
    1. A[q, k]           the raw attention map (row = query, column = key, causal)
    2. lag_view          L[q, lag] = A[q, q - lag]: fixed-distance stripes become columns
       lag_profile       p[lag] = the head's average attention at each distance (pooled tail)
    3. baseline          B'[q, k]: what position alone predicts (sink-preserving lambda blend)
    4. surprise          S[q, k] = max(0, A * log(A / B')): attention the habits don't explain
    5. kernel_response   oriented kernels (column / diagonal / row span) average S along a line
       pick_cameras      top-N non-overlapping best responses = the camera boxes
"""

# First we'll import math for ceil (minimum-taps rule) and log in the documentation examples.
import math
# dataclass gives us small typed records for settings and results.
from dataclasses import dataclass, field, asdict

# numpy does all the array work.
import numpy as np

# A lag needs at least this many rows behind its average before we trust it as a "habit".
# Fixed for now (see the design doc, "Thin lags").
MIN_ROWS_PER_LAG = 20
# Smallest value a baseline cell may take inside the log, to avoid dividing by zero when lambda = 0.
BASELINE_FLOOR = 1e-12
# The three kernel shapes, in the order the frontend lists them.
KERNEL_KINDS = ["column", "diagonal", "row_span"]


@dataclass
class CameraSettings:
    """Every adjustable setting of the camera, with the defaults from the design doc."""

    # Baseline group: how much even attention to blend into the baseline (caps surprise, avoids /0).
    lam: float = 0.01
    # Camera group: number of taps in each kernel (odd, so there is a centre tap).
    kernel_length: int = 5
    # Camera group: minimum valid taps = ceil(kernel_length * proportion); 0 means "any evidence counts".
    min_tap_proportion: float = 0.6
    # Camera group: "column", "diagonal", "row_span", or "any" (best across all three).
    kernel_type: str = "any"
    # Camera group: True searches only generation rows, False also searches prompt rows.
    generated_rows_only: bool = True
    # Camera group: "map" searches all allowed rows; "row" searches only the selected step's row.
    search_mode: str = "map"
    # Camera group: how many non-overlapping camera boxes to return (1 to 5).
    top_n: int = 1
    # Camera group: a pattern "ends" where the winning kernel's response drops below this fraction of the
    # pick's score. Used to block the whole pattern, so each extra box is a truly distinct pattern.
    pattern_end_fraction: float = 0.25


@dataclass
class LagProfile:
    """The head's distance habits, plus the bookkeeping that shows how trustworthy each lag is."""

    # p[lag]: the average attention at each distance (pooled value for untrusted lags).
    values: np.ndarray
    # How many rows were averaged for each lag (before pooling).
    rows_per_lag: np.ndarray
    # True where the lag had enough rows to use its own average.
    trusted: np.ndarray
    # The single shared value used for every untrusted lag (None if every lag was trusted).
    pooled_value: float | None


@dataclass
class CameraPick:
    """One camera box: where the pattern is, what shape it is, and how strong / well-supported it is."""

    # Rank among the picks (1 = strongest).
    rank: int
    # Kernel that produced this pick: "column", "diagonal" or "row_span".
    kind: str
    # Query row of the kernel's centre.
    q: int
    # Key column of the kernel's centre.
    k: int
    # The kernel's masked average at this centre (pattern strength).
    score: float
    # How many of the kernel's taps were valid here (confidence).
    valid_taps: int
    # Bounding box of the valid taps, for drawing: [q_min, q_max, k_min, k_max] (inclusive).
    box: list
    # Extent of the whole pattern the pick belongs to (the kernel centres followed along the kernel's
    # direction until the response fell below pattern_end_fraction of the score): [q_min, q_max, k_min, k_max].
    extent: list


@dataclass
class CameraResult:
    """Everything the cards need for one attention map."""

    # The baseline B' (same shape as A).
    baseline: np.ndarray
    # The surprise map S (same shape as A).
    surprise: np.ndarray
    # The head's distance habits.
    lag_profile: LagProfile
    # The camera boxes, strongest first.
    picks: list
    # The minimum number of valid taps actually used (after the ceil rule).
    min_taps: int
    # The rows the camera was allowed to search: [first, last] (inclusive).
    search_rows: list
    # Colour range shared by the attention and baseline cards (max over non-sink visible cells).
    main_max: float
    # Colour range for the surprise card.
    surprise_max: float


# ======================================================================================
# Step 1: helpers about the raw map
# ======================================================================================


def visible_mask(seq_len: int) -> np.ndarray:
    """Return a (seq_len, seq_len) boolean mask that is True where k <= q (the visible, causal cells)."""
    # np.tril keeps the lower triangle (diagonal included) and zeroes everything above it.
    return np.tril(np.ones((seq_len, seq_len), dtype=bool))


def generation_rows(n_prompt_tokens: int, seq_len: int) -> list:
    """Return [first, last] of the rows that predicted a generated token.

    Generated token t was predicted from row n_prompt_tokens - 1 + t, so the generation rows run
    from n_prompt_tokens - 1 up to seq_len - 2 (the final row predicted nothing that was kept).
    """
    # First generation row: the last prompt token, which predicted generated token 0.
    first_row = n_prompt_tokens - 1
    # Last generation row: the second-to-last position overall.
    last_row = seq_len - 2
    # If nothing was generated, fall back to the last row so the range is never empty.
    if last_row < first_row:
        # A one-row range at the end of the sequence.
        return [seq_len - 1, seq_len - 1]
    # Return the inclusive range.
    return [first_row, last_row]


# ======================================================================================
# Optional first step: value-weighted attention (the "attention source" toggle)
# ======================================================================================


def value_weighted_attention(attention: np.ndarray, contribution_sizes: np.ndarray):
    """Turn attention into each key's share of what the row actually wrote. Returns (shares, row_totals).

    Takes in an (N, N) attention map for one head and that head's contribution sizes, one per key
    (c[k] = ||v_k W_O^h||, how big a vector token k writes through this head per unit of attention).

        weighted[q, k] = A[q, k] * c[k]          how much key k adds at query q's position
        row_total[q]   = sum_k weighted[q, k]    total size of the pieces row q wrote
        share[q, k]    = weighted[q, k] / row_total[q]

    Every row of `shares` sums to 1 again, so the whole camera pipeline (lag profile, baseline, surprise,
    kernels) runs on it unchanged. A token that attracts attention but carries almost nothing (a "no-op"
    sink or separator) gets a small share. row_total is the sum of the pieces' sizes, which can be larger
    than the size of their vector sum (vectors pointing different ways partly cancel).
    """
    # Scale every column k by its contribution size (masked future cells stay 0 because A is 0 there).
    weighted = attention * contribution_sizes[np.newaxis, :]
    # Total size of the pieces each row wrote.
    row_totals = weighted.sum(axis=1)
    # Start from the raw attention, which is what a row keeps if it wrote nothing at all (total 0).
    shares = attention.copy()
    # Rows that wrote something get rescaled to sum to 1.
    wrote_something = row_totals > 0
    # Divide each such row by its own total.
    shares[wrote_something] = weighted[wrote_something] / row_totals[wrote_something, np.newaxis]
    # Return both.
    return shares, row_totals


def attention_for_source(raw_attention: np.ndarray, contribution_sizes: np.ndarray, value_weighted: bool):
    """Pick the map every card (and the scan) is built from. Returns (attention, row_totals or None).

    Raw mode returns the attention unchanged; value-weighted mode returns each key's share of what the row
    wrote (value_weighted_attention). Shared by the camera endpoint and the token-ranking scan, so both
    always follow the same "attention source" toggle.
    """
    # Value-weighted: shares replace raw attention for the whole pipeline.
    if value_weighted:
        # Shares and the rows' totals.
        return value_weighted_attention(raw_attention, contribution_sizes)
    # Raw: the attention itself; row totals only exist in value-weighted mode.
    return raw_attention, None


# ======================================================================================
# Step 2: the lag view and the lag profile
# ======================================================================================


def lag_view(attention: np.ndarray) -> np.ndarray:
    """Re-index A by distance: L[q, lag] = A[q, q - lag]. Cells with lag > q stay 0.

    Takes in an (N, N) causal attention map; returns an (N, N) lag map. It's a one-to-one reshuffle:
    the row is kept, and each row is flipped so column 0 is "myself", column 1 is "one back", etc.
    """
    # Number of tokens in the sequence.
    seq_len = attention.shape[0]
    # Start from an all-zero map; cells a row can't reach (lag > q) stay zero.
    lag_map = np.zeros_like(attention)
    # Fill in one row at a time, because each row is a simple reversal.
    for q in range(seq_len):
        # A[q, q::-1] reads keys q, q-1, ..., 0, i.e. lags 0, 1, ..., q, so it lands in columns 0..q.
        lag_map[q, : q + 1] = attention[q, q::-1]
    # Return the re-indexed map.
    return lag_map


def lag_profile(attention: np.ndarray, min_rows: int = MIN_ROWS_PER_LAG) -> LagProfile:
    """Average attention at each distance, skipping the sink, with a pooled tail for thin lags.

    Takes in an (N, N) causal attention map and the minimum rows a lag needs to be trusted.
    Returns a LagProfile. Lags with fewer than min_rows rows behind them all share one value: the
    average of every non-sink cell at those lags, so a single lookup can't become a "habit".
    """
    # Number of tokens in the sequence.
    seq_len = attention.shape[0]
    # p[lag] for every possible lag 0..N-1.
    values = np.zeros(seq_len)
    # How many rows contributed to each lag.
    rows_per_lag = np.zeros(seq_len, dtype=int)
    # Collect every non-sink cell at untrusted lags here, to pool them afterwards.
    pooled_cells = []

    # Visit each distance and gather the cells that look exactly that far back.
    for lag in range(seq_len):
        # np.diagonal(A, offset=-lag) returns A[lag + i, i] for i = 0, 1, ...: all cells with q - k = lag.
        cells_at_lag = np.diagonal(attention, offset=-lag)
        # The first of those cells has k = 0 (the sink), which has its own term, so drop it.
        cells_at_lag = cells_at_lag[1:]
        # Record how many rows are behind this lag's average.
        rows_per_lag[lag] = cells_at_lag.shape[0]
        # Trusted lags use their own average.
        if rows_per_lag[lag] >= min_rows:
            # The head's typical attention at this distance.
            values[lag] = cells_at_lag.mean()
        # Untrusted lags go into the pool instead.
        else:
            # Keep this lag's cells for the shared average.
            pooled_cells.append(cells_at_lag)

    # Mark which lags used their own average.
    trusted = rows_per_lag >= min_rows
    # Assume no pooling was needed until we find pooled cells.
    pooled_value = None
    # Join the untrusted lags' cells into one long array (may be empty).
    all_pooled = np.concatenate(pooled_cells) if pooled_cells else np.array([])
    # If any untrusted cells exist, give every untrusted lag their shared average.
    if all_pooled.shape[0] > 0:
        # One shared value for the whole thin tail.
        pooled_value = float(all_pooled.mean())
        # Write it into every untrusted lag.
        values[~trusted] = pooled_value

    # Package everything up.
    return LagProfile(values=values, rows_per_lag=rows_per_lag, trusted=trusted, pooled_value=pooled_value)


# ======================================================================================
# Step 3: the baseline B' (sink-preserving lambda blend)
# ======================================================================================


def baseline(attention: np.ndarray, profile_values: np.ndarray, lam: float) -> np.ndarray:
    """Build B': what this head would do at every cell if it only cared about position.

    For each row q:
        B'[q, 0] = A[q, 0]                                            (sink copied: zero surprise)
        B'[q, k] = (1 - lam) * lag_spread[k] + lam * (1 - A[q, 0]) / q   for k = 1..q
    where lag_spread[k] = p[q - k] * (1 - A[q, 0]) / sum_j p[q - j]  (the lag habits scaled to fill
    the row's non-sink attention). Every row still sums to 1.
    """
    # Number of tokens in the sequence.
    seq_len = attention.shape[0]
    # Start from zeros; masked future cells stay zero.
    expected = np.zeros_like(attention)
    # The sink column is copied straight from the real map (Tyler's per-row sink version).
    expected[:, 0] = attention[:, 0]

    # Build the non-sink part of each row. Row 0 has no non-sink keys, so start at row 1.
    for q in range(1, seq_len):
        # How much attention this row actually spread over keys 1..q.
        non_sink_share = 1.0 - attention[q, 0]
        # Habit values for keys 1..q: their lags are q-1, q-2, ..., 0, which is p[q-1::-1].
        habits_for_row = profile_values[q - 1 :: -1]
        # Total habit weight in this row, used to rescale the habits into a distribution.
        habit_total = habits_for_row.sum()
        # Scale the habits so they fill exactly the row's non-sink share.
        if habit_total > 0:
            # Proportional to the habits.
            lag_spread = habits_for_row * non_sink_share / habit_total
        # If every habit value is zero (only possible on degenerate maps), spread evenly instead.
        else:
            # Even spread over the q non-sink keys.
            lag_spread = np.full(q, non_sink_share / q)
        # Even attention over the q non-sink keys, the "benefit of the doubt" part.
        even_spread = np.full(q, non_sink_share / q)
        # Blend the two: (1 - lambda) habits + lambda even.
        expected[q, 1 : q + 1] = (1.0 - lam) * lag_spread + lam * even_spread

    # Return B'.
    return expected


# ======================================================================================
# Step 4: surprise
# ======================================================================================


def surprise(attention: np.ndarray, expected: np.ndarray) -> np.ndarray:
    """S[q, k] = max(0, A * log(A / B')) on visible cells with A > 0; 0 everywhere else.

    Each cell's share of the row's KL divergence from the baseline, keeping only "more than expected".
    """
    # Start from zeros, which is also the answer for masked cells and cells with zero attention.
    surprise_map = np.zeros_like(attention)
    # Only visible cells with some attention can be surprising (A = 0 contributes 0 to KL).
    has_attention = visible_mask(attention.shape[0]) & (attention > 0)
    # Floor the baseline inside the log so a zero baseline (only possible with lambda = 0) can't divide by zero.
    safe_expected = np.maximum(expected, BASELINE_FLOOR)
    # The weighted log ratio at the cells that can be surprising.
    weighted_log_ratio = attention[has_attention] * np.log(attention[has_attention] / safe_expected[has_attention])
    # Keep only "more than expected": negative values become 0.
    surprise_map[has_attention] = np.maximum(weighted_log_ratio, 0.0)
    # Return S.
    return surprise_map


# The unit step along each kernel's line, used to follow a pattern beyond the kernel's own taps.
KERNEL_DIRECTIONS = {"column": (1, 0), "diagonal": (1, 1), "row_span": (0, 1)}


# ======================================================================================
# Step 5: oriented kernels and the camera
# ======================================================================================


def kernel_offsets(kind: str, kernel_length: int) -> list:
    """Return the (dq, dk) tap offsets of a kernel, centre included, e.g. column length 5 -> (-2,0)..(2,0)."""
    # Kernels must be odd so they have a centre tap.
    if kernel_length % 2 == 0 or kernel_length < 1:
        # Refuse even lengths loudly instead of silently picking an off-centre tap.
        raise ValueError(f"kernel_length must be a positive odd number, got {kernel_length}")
    # How many taps on each side of the centre.
    half = kernel_length // 2
    # Collect the offsets here.
    offsets = []
    # Walk from one end of the line to the other.
    for step in range(-half, half + 1):
        # Column: same key, consecutive queries (many queries -> one key, a lookup).
        if kind == "column":
            # Move down the rows only.
            offsets.append((step, 0))
        # Diagonal: consecutive queries looking the same distance back (a stripe).
        elif kind == "diagonal":
            # Move down-right.
            offsets.append((step, step))
        # Row span: one query attending to a run of neighbouring keys (a phrase or a number).
        elif kind == "row_span":
            # Move along the row only.
            offsets.append((0, step))
        # Anything else is a typo in the caller.
        else:
            # Fail clearly.
            raise ValueError(f"unknown kernel kind {kind!r}; expected one of {KERNEL_KINDS}")
    # Return the list of offsets.
    return offsets


def min_valid_taps(kernel_length: int, proportion: float) -> int:
    """Return ceil(kernel_length * proportion), at least 1 ("0 = any evidence counts").

    The product is rounded to 9 decimals first, because floating point can land just above a whole
    number: a proportion of 12 * 0.05 is 0.6000000000000001, and 5 times that is 3.0000000000000004,
    whose ceiling would wrongly be 4.
    """
    # Round away floating-point noise before taking the ceiling.
    raw_taps = round(kernel_length * proportion, 9)
    # The centre tap is always valid, so the minimum can never usefully be below 1.
    return max(1, math.ceil(raw_taps))


def kernel_response(surprise_map: np.ndarray, kind: str, kernel_length: int, min_taps: int):
    """Slide one kernel over S and return (response, valid_count), both (N, N).

    response[q, k] = average of S over the taps that land on visible cells, at every visible centre
    with at least min_taps valid taps (0 elsewhere). valid_count[q, k] = how many taps were valid.
    Invalid taps (off the map or in the masked future) are skipped, not counted as zero, so patterns
    next to the diagonal aren't penalised.
    """
    # Number of tokens in the sequence.
    seq_len = surprise_map.shape[0]
    # Row index and column index of every cell, as two (N, N) grids.
    centre_q, centre_k = np.indices((seq_len, seq_len))
    # Only visible cells can be a kernel centre.
    centre_visible = centre_k <= centre_q
    # Running sum of S over valid taps, per centre.
    tap_sum = np.zeros((seq_len, seq_len))
    # Running count of valid taps, per centre.
    valid_count = np.zeros((seq_len, seq_len), dtype=int)

    # Handle one tap position at a time, for every centre at once.
    for dq, dk in kernel_offsets(kind, kernel_length):
        # Where this tap lands for every centre.
        tap_q = centre_q + dq
        # Same for the key column.
        tap_k = centre_k + dk
        # A tap is valid if it's on the map and in the visible triangle (k <= q), and its centre is visible.
        tap_valid = centre_visible & (tap_q >= 0) & (tap_q < seq_len) & (tap_k >= 0) & (tap_k <= tap_q)
        # Clip the indices into range so the lookup below never fails (invalid taps are masked out anyway).
        safe_q = np.clip(tap_q, 0, seq_len - 1)
        # Same for columns.
        safe_k = np.clip(tap_k, 0, seq_len - 1)
        # Add S at this tap wherever the tap is valid.
        tap_sum += np.where(tap_valid, surprise_map[safe_q, safe_k], 0.0)
        # Count the valid taps.
        valid_count += tap_valid.astype(int)

    # Start with all-zero responses.
    response = np.zeros((seq_len, seq_len))
    # Centres with enough evidence get their masked average.
    enough_taps = centre_visible & (valid_count >= min_taps)
    # Average = sum over valid taps / number of valid taps.
    response[enough_taps] = tap_sum[enough_taps] / valid_count[enough_taps]
    # Return both maps.
    return response, valid_count


def follow_pattern(response: np.ndarray, kind: str, start_q: int, start_k: int, pattern_end_fraction: float) -> list:
    """Return the kernel centres that belong to the same pattern as (start_q, start_k).

    Walks from the start cell in both directions along the kernel's line (KERNEL_DIRECTIONS), one cell
    at a time, keeping cells whose response is above 0 and at least pattern_end_fraction x the start
    cell's response. Stops in each direction at the first cell that fails, at the edge of the visible
    triangle, or at key 0 (boxes are never centred on the sink, so patterns don't extend onto it either).
    Returns a list of (q, k) cells, starting cell included.
    """
    # Number of tokens in the sequence.
    seq_len = response.shape[0]
    # One step along the line.
    step_q, step_k = KERNEL_DIRECTIONS[kind]
    # The response below which the pattern counts as over.
    threshold = pattern_end_fraction * response[start_q, start_k]
    # The start cell always belongs to its own pattern.
    pattern_cells = [(start_q, start_k)]
    # Walk forwards (+1) and backwards (-1) along the line.
    for direction in (1, -1):
        # Start one step away from the start cell.
        cell_q, cell_k = start_q + direction * step_q, start_k + direction * step_k
        # Keep going while the cell is on the map, visible, and still part of the pattern.
        while 0 <= cell_q < seq_len and 1 <= cell_k <= cell_q and response[cell_q, cell_k] > 0 and response[cell_q, cell_k] >= threshold:
            # This cell is part of the pattern.
            pattern_cells.append((cell_q, cell_k))
            # Take another step.
            cell_q, cell_k = cell_q + direction * step_q, cell_k + direction * step_k
    # Return every cell found.
    return pattern_cells


def pick_cameras(
    responses: dict,
    valid_counts: dict,
    kernel_type: str,
    kernel_length: int,
    search_rows: list,
    top_n: int,
    pattern_end_fraction: float = 0.25,
) -> list:
    """Return up to top_n CameraPicks, strongest first, each on a distinct pattern.

    Takes in the response and valid-count maps for each kernel kind, which kinds may compete
    ("any" = all three), the kernel length, the [first, last] rows the centre may sit in, how many
    picks to make, and where a pattern "ends".

    Blocking (decided: follow the pattern). After each pick we walk from its centre in both directions
    along the winning kernel's line (down/up a column, along a diagonal, along a row) for as long as
    that kernel's response stays above pattern_end_fraction x the pick's score. Every cell on that walk
    gets a kernel_length x kernel_length square blocked around it, so the blocked area is a strip as
    long as the pattern itself. A lookup longer than the kernel is therefore boxed once, while a
    separate burst further along the same line (after the response has dropped) can still get its own box.
    """
    # Which kernel kinds compete for the camera.
    kinds = KERNEL_KINDS if kernel_type == "any" else [kernel_type]
    # Stack the competing responses: shape (number of kinds, N, N).
    stacked = np.stack([responses[kind] for kind in kinds])
    # At each cell, which competing kind responded most strongly.
    best_kind_idx = stacked.argmax(axis=0)
    # And that strongest response.
    best_score = stacked.max(axis=0)
    # Number of tokens in the sequence.
    seq_len = best_score.shape[0]

    # Cells the camera may choose: start with "not allowed" everywhere.
    candidate_score = np.full((seq_len, seq_len), -np.inf)
    # Allow only centres in the searched rows.
    first_row, last_row = search_rows
    # Copy the scores for the allowed rows.
    candidate_score[first_row : last_row + 1, :] = best_score[first_row : last_row + 1, :]
    # Never pick masked future cells.
    candidate_score[~visible_mask(seq_len)] = -np.inf
    # Never centre a box on key 0 (the sink). Its own surprise is 0 by construction, so a box centred there
    # could only be reporting its neighbours' surprise, crediting the sink for a pattern that isn't about it.
    candidate_score[:, 0] = -np.inf

    # Collect the picks here.
    picks = []
    # Half-width of the blocked square around each pick.
    half = kernel_length // 2
    # Make up to top_n picks.
    for rank in range(1, top_n + 1):
        # Flat index of the best remaining cell.
        flat_idx = int(np.argmax(candidate_score))
        # Turn it back into (row, column).
        q, k = divmod(flat_idx, seq_len)
        # Stop if nothing surprising is left (all blocked, or the best response is zero).
        if not np.isfinite(candidate_score[q, k]) or candidate_score[q, k] <= 0:
            # No more meaningful picks.
            break
        # Which kernel kind won at this cell.
        kind = kinds[best_kind_idx[q, k]]
        # Work out the valid taps of the winning kernel, for the drawing box.
        tap_rows = []
        # Their columns.
        tap_cols = []
        # Walk the kernel's taps around this centre.
        for dq, dk in kernel_offsets(kind, kernel_length):
            # Where the tap lands.
            tq, tk = q + dq, k + dk
            # Keep only taps on the map and in the visible triangle.
            if 0 <= tq < seq_len and 0 <= tk <= tq:
                # Remember the row.
                tap_rows.append(tq)
                # Remember the column.
                tap_cols.append(tk)
        # Follow the pattern along the winning kernel's line, collecting the centres that belong to it.
        pattern_cells = follow_pattern(responses[kind], kind, q, k, pattern_end_fraction)
        # Rows of the pattern's centres.
        pattern_rows = [cell[0] for cell in pattern_cells]
        # Columns of the pattern's centres.
        pattern_cols = [cell[1] for cell in pattern_cells]
        # Record the pick.
        picks.append(CameraPick(
            rank=rank,
            kind=kind,
            q=int(q),
            k=int(k),
            score=float(best_score[q, k]),
            valid_taps=int(valid_counts[kind][q, k]),
            # Bounding box of the valid taps: [q_min, q_max, k_min, k_max].
            box=[min(tap_rows), max(tap_rows), min(tap_cols), max(tap_cols)],
            # Extent of the whole pattern: [q_min, q_max, k_min, k_max] of the followed centres.
            extent=[min(pattern_rows), max(pattern_rows), min(pattern_cols), max(pattern_cols)],
        ))
        # Block a kernel_length x kernel_length square around every centre of the pattern (a strip
        # along the kernel's direction, as long as the pattern), so later picks are distinct patterns.
        for cell_q, cell_k in pattern_cells:
            # The square around this centre (clipped at the top/left edge; numpy clips the bottom/right).
            candidate_score[max(0, cell_q - half) : cell_q + half + 1, max(0, cell_k - half) : cell_k + half + 1] = -np.inf

    # Return the picks, strongest first.
    return picks


# ======================================================================================
# Everything together
# ======================================================================================


def run_camera(
    attention: np.ndarray,
    n_prompt_tokens: int,
    settings: CameraSettings,
    selected_row: int | None = None,
) -> CameraResult:
    """Run the whole pipeline on one attention map and return everything the three cards need.

    Takes in the (N, N) map for one head, the prompt length (to find the generation rows), the
    settings, and (for search_mode "row") the selected row.
    """
    # Number of tokens in the sequence.
    seq_len = attention.shape[0]
    # Step 2: the head's distance habits.
    profile = lag_profile(attention)
    # Step 3: the position-only expectation.
    expected = baseline(attention, profile.values, settings.lam)
    # Step 4: where the real map beats that expectation.
    surprise_map = surprise(attention, expected)

    # Step 5a: the minimum evidence each kernel centre needs.
    min_taps = min_valid_taps(settings.kernel_length, settings.min_tap_proportion)
    # Response maps per kernel kind.
    responses = {}
    # Valid-tap counts per kernel kind.
    valid_counts = {}
    # Run every kernel kind (cheap), so "any" and single-kind modes share the same code path.
    for kind in KERNEL_KINDS:
        # Slide this kernel over S.
        responses[kind], valid_counts[kind] = kernel_response(surprise_map, kind, settings.kernel_length, min_taps)

    # Step 5b: decide which rows the camera may search.
    if settings.search_mode == "row" and selected_row is not None:
        # Row mode: just the selected step's row (clamped into the map).
        row = int(min(max(selected_row, 0), seq_len - 1))
        # A one-row range.
        search_rows = [row, row]
    # Map mode, generation rows only.
    elif settings.generated_rows_only:
        # Rows that predicted a generated token.
        search_rows = generation_rows(n_prompt_tokens, seq_len)
    # Map mode, every row.
    else:
        # The whole sequence.
        search_rows = [0, seq_len - 1]
    # Step 5c: the camera boxes.
    picks = pick_cameras(
        responses,
        valid_counts,
        settings.kernel_type,
        settings.kernel_length,
        search_rows,
        settings.top_n,
        settings.pattern_end_fraction,  # where a pattern "ends", for blocking whole patterns
    )

    # Colour ranges (Python decides them so the browser only draws).
    non_sink_visible = visible_mask(seq_len).copy()
    # Exclude the sink column from the main colour range.
    non_sink_visible[:, 0] = False
    # Shared max for A and B' over non-sink visible cells (guard against an empty map).
    main_max = float(max(attention[non_sink_visible].max(initial=0.0), expected[non_sink_visible].max(initial=0.0))) or 1.0
    # Surprise card max (guard against an all-zero map).
    surprise_max = float(surprise_map.max()) or 1.0

    # Package the result.
    return CameraResult(
        baseline=expected,
        surprise=surprise_map,
        lag_profile=profile,
        picks=picks,
        min_taps=min_taps,
        search_rows=search_rows,
        main_max=main_max,
        surprise_max=surprise_max,
    )
