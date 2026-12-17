# tylerscope

The modular, visual and testable version of the encoding probe from
[updated_summer_manual_foward](../updated_summer_manual_foward). The question is the same: give one
model differently encoded prompts and compare what happens inside. tylerscope has two halves:

* **The web app** (`backend/` + `frontend/`) is for **looking**. Type up to three prompts,
  generate from the same model, then browse what every layer and head did.
* **The notebooks** (`notebooks/`) are for **testing**. They turn "this looks interesting" into
  claims that can fail: a signal is real, the model uses it, these components produce it.

## Beyond pictures: mining for circuits

Attention maps are a good place to start looking, but they can't say whether a pattern matters
to the model's answer. Each claim in the circuit pipeline has to pass a test that could have
gone the other way:

| Stage | Question | How it's tested | Where | Status |
|---|---|---|---|---|
| 1. Matched pairs | Can we isolate one thing? | Twin prompts identical except for one controlled difference | `scripts/make_number_pairs.py` | done |
| 2. Direction | Is there a direction for it? | Average of twin differences per layer, scored on held-out pairs against a scrambled-label control | `notebooks/02`, `03` | done |
| 2b. Convergence | Is meaning shared across formats? | Do the two versions of the same content line up once format is removed? | | next |
| 3. Steering | Does the model use it? | Add the direction mid-forward-pass and watch the answer change, against random directions and a coherence check | `notebooks/04` | done |
| 4. Circuit | Which components produce it? | Direct attribution to heads and MLPs, then activation patching | | next |

The pilot is **digits vs number words** ("There are 7 cups" vs "There are seven cups"), because
the right answer is known and easy to check. Results on Llama 3.2 1B:

* **Notebook 03:** a single direction separates held-out digit and word sentences at every layer
  (99% at layer 0, a dip to 73% around layer 10, 94% at layer 13). It clears the best of 20
  scrambled-label directions everywhere. The difference is small, 8–13% of the vector's length,
  and the direction gets rewritten from layer to layer.
* **Notebook 04:** adding it at layers ~4–14 changes the answer's format while keeping the number
  right ("fourteen apples" → "14 apples"). Word → digit flips reach 100% at layers 9–14, and
  random directions of the same length do little. Layer 0 is readable but barely steers:
  **readable isn't the same as used.**

Each notebook checks its own maths first (on fake data with a known answer, or against a slower
method) before running on the model, and records its interpretation next to the plots.

### Running the notebooks

Run them in order with the backend's environment as the kernel. Each one names its model at the
top (default `mlx-community/Llama-3.2-1B-Instruct-4bit`).

1. `python scripts/make_number_pairs.py` writes `data/number_pairs.jsonl` (300 pairs).
2. `02_topic_direction_capture` records the last token's residual stream after every layer and
   saves it to `data/` (git-ignored, recreated on each run).
3. `03_topic_direction_separation` builds and tests the direction, then saves it.
4. `04_topic_direction_steering` steers with it (about 3 minutes on the 1B).

`01_attention_camera_walkthrough` documents the maths behind the web app's attention camera.

## Roadmap

1. **Finish the pilot:** meaning convergence (2b) and the circuit (4).
2. **Move it into the web app:** separation, steering and circuit results as interactive cards,
   computed in Python like everything else.
3. **Apply it to COS:** matched prompts that differ only in COS symbols vs the plain words they
   encode, to test whether the model attaches meaning to the symbols and which circuit does it.
   The HTML tags stay in **both** versions: they're essential to how the COS setup separates its
   data, and keeping them identical in each twin means the only difference left is symbols vs
   words. The COS encoder and its pair generator stay private, so that data isn't in this
   repository.

## The web app

### How it fits together

```
browser (React, localhost:5173)
   │  /api/...   (Vite forwards these to the backend)
   ▼
FastAPI server (localhost:8000)          backend/tylerscope/app.py
   ├── engine.py   mlx_lm generates; mlxterp captures layers; a steering hook adds vectors mid-pass
   ├── camera.py   the attention camera's maths
   ├── scan.py     background sweep over every layer and head (token ranking)
   ├── runs.py     keeps runs + the 8 most recently viewed layers in memory
   └── visuals.py  stubs for the panels still to come
```

**Generate first, then browse.** Each prompt is generated once (greedy, so it's reproducible).
When you look at a layer, the backend runs ONE forward pass over prompt + answer. Attention is
causal, so row *t* of that map is exactly what the model computed at position *t* while
generating; the step slider just picks a row. (The summer code re-ran the whole sequence at
every step to get the same thing.)

**Step → row.** Generated token *t* was predicted from position `n_prompt_tokens - 1 + t`.

All computation lives in Python; the frontend only draws what the backend sends and relays the
settings.

### What's built

| Visual | Status | Files |
|---|---|---|
| Attention camera: attention, baseline and surprise cards, with raw or value-weighted attention, a magnifying lens, and playback through heads | **built** | maths: `backend/tylerscope/camera.py`; cards: `frontend/src/components/CameraCards.tsx`; design: `docs/attention_camera_design.md`; walkthrough: `notebooks/01_attention_camera_walkthrough.ipynb` |
| Token ranking: which tokens the camera locks onto across every layer and head | **built** | `backend/tylerscope/scan.py`, `frontend/src/components/TokenRankingCard.tsx` |
| Separation, steering and circuit cards | next | from notebooks 03–04 onward |
| Attention vs MLP flow | stub | `frontend/src/components/MlpPanel.tsx` |
| Head comparison across prompts | stub | `frontend/src/components/HeadComparePanel.tsx` + `backend/tylerscope/visuals.py::compare_heads` |

### Running it

Needs Python 3.11+ and Node 20+ (`brew install node` if `node --version` fails).

**1. Backend** (terminal 1):

```bash
cd backend
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
uvicorn tylerscope.app:app --reload --port 8000
```

To work on the UI without loading a model, install `requirements-fake.txt` instead and start
with `TYLERSCOPE_FAKE=1 uvicorn tylerscope.app:app --reload --port 8000`.

**2. Frontend** (terminal 2):

```bash
cd frontend
npm install
npm run dev
```

Open http://localhost:5173.

### Before trusting a model: verify it

mlxterp's docs show attention capture on Llama but don't say how it handles other architectures,
so every model starts as `untested` in `backend/tylerscope/models.py`.

```bash
# Shapes + sanity checks (rows sum to 1, causal, one map per query head, outputs rebuilt from weights)
python scripts/smoke_test_mlxterp.py --model mlx-community/Llama-3.2-1B-Instruct-4bit

# Llama-3.2-3B only: compare mlxterp against the hand-written attnscope forward pass
python scripts/verify_against_attnscope.py
```

When a model passes, change its status to `verified`. Verified so far: Llama-3.2-3B-Instruct,
Llama-3.2-1B-Instruct-4bit, and Qwen2.5-1.5B-Instruct-4bit.

### Adding a model

Add a `ModelSpec` to `SUPPORTED_MODELS` in `backend/tylerscope/models.py`, then run the smoke test.

### Memory

Each viewed layer is cached. For Llama-3.2-3B with a 600-token sequence that's roughly 35 MB of
attention plus 22 MB of activations per layer per prompt; the cache keeps 8 (`MAX_LAYERS_CACHED`
in `runs.py`). Generation is capped at 300 tokens per prompt.
