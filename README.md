# Tyler Garfield: Mechanistic Interpretability Work

One question runs through this repository: **does the way information is written into a prompt
change what a language model attends to, and how it represents that information inside?** I study
it by comparing the same model's attention heads and residual stream across differently encoded
prompts, running locally on Apple Silicon with [MLX](https://github.com/ml-explore/mlx).

For why I'm working on this, see
[Why mechanistic interpretability](updated_summer_manual_foward/README.md#why-mechanistic-interpretability).

## How the work is organised

The repository holds two stages of the same probe:

1. **[`updated_summer_manual_foward/`](updated_summer_manual_foward/): where it started.** In summer
   2026 I re-implemented Llama-3.2-3B's forward pass by hand to expose every attention head, then
   compared three encodings of the same data (COS, DICT, and a CONTROL story). It includes the
   results, the figures, and checks that the cleaned-up code reproduces the original.
2. **[`tylerscope/`](tylerscope/): the same probe, made modular, visual, and testable.** It has two
   halves. A local web app lets you give one model up to three prompts and browse every layer and
   head interactively. Its hook-based capture ([mlxterp](https://github.com/coairesearch/mlxterp))
   is checked against the hand-written forward pass, so more than one model can be used. A series
   of notebooks then goes past looking: they test whether a pattern inside the model is something
   the model actually *uses*.

Each folder has its own README with setup and run instructions.

## From pictures to circuits

The summer work produced striking attention maps, but a picture of where a model looks doesn't
show what it computes, or whether that computation matters to its answer. The current focus is
learning to go from visuals to **evidence**: find a signal inside the model, show it's real on
data it wasn't built from, show the model uses it, and then find the parts of the model that
produce it. That last step is a circuit.

The method is being worked out first on a case where the answer can be checked: **digits vs
number words** ("There are 7 cups" vs "There are seven cups"). On Llama 3.2 1B so far:

* **A direction exists.** One direction in the residual stream separates held-out digit and word
  sentences at every layer (up to 99% accuracy), clearly above a scrambled-label control.
* **Readable isn't the same as used.** Adding the direction mid-forward-pass changes the format of
  the model's answer ("fourteen" → "14") while keeping the number right, but only from about
  layer 4 to 14. At layer 0, where the direction is easiest to read, it does almost nothing.

## Next

1. **Finish the notebooks:** a meaning-convergence test (do "7" and "seven" end up represented
   alike?) and the circuit itself: which attention heads and MLPs write the direction, checked
   with activation patching.
2. **Bring it into the web app,** so separation, steering and circuit results are interactive
   cards rather than notebook plots.
3. **Turn the same pipeline on the COS encoding:** does the model attach *meaning* to the COS
   symbols the way it does to the words they stand for, and is there a circuit that does it? The
   COS encoder itself stays private, so that part of the data isn't in this repository.

![COS vs DICT vs CONTROL, layer by layer](updated_summer_manual_foward/figures/final/cos_dict_control_by_layer.gif)
