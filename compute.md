# grokking-silence — validation record

## Claim classification (JOB.md VALIDATION GATE)

**Established (cited, checked live via WebSearch/WebFetch this run):**
- "Grokking" as a named phenomenon (delayed generalization long after
  training accuracy saturates) — Power, Burda, Edwards, Babuschkin, Misra,
  "Grokking: Generalization Beyond Overfitting on Small Algorithmic
  Datasets", arXiv:2201.02177 (2022).
- The mechanistic account of *what* a grokked network computes for modular
  addition (a Fourier-basis / rotation trick) — Nanda, Chan, Lieberum,
  Smith, Steinhardt, "Progress measures for grokking via mechanistic
  interpretability", arXiv:2301.05217 (2023). This explains the
  destination, not why training keeps moving after reaching zero loss.
- Two-layer nets can grok modular arithmetic with an analytic feature-map
  solution — Gromov, "Grokking modular arithmetic", arXiv:2301.02679
  (2023). This is the architectural lineage for the network below.
- As of this run (checked 2026-08-02), the mechanism is still actively
  contested: Ootani, "Grokking Is Conditional and Fragile: A
  Fully-Tractable, Multi-Seed Study at 12K Parameters", arXiv:2607.05104
  (submitted July 2026), finds grokking to be a conditional, fragile phase
  transition gated by training-set coverage. Multiple competing 2025
  accounts (neural collapse, rank minimization, flatness) remain unsettled
  against each other — no single explanation has closed the question.

**Verified (computed in-session, artifact attached):**
- `grok.py` — pure-numpy, no ML framework. Task: predict (a+b) mod 47 from
  one-hot(a), one-hot(b). Shared embedding table (47x64) -> sum -> quadratic
  nonlinearity -> linear readout -> softmax / cross-entropy. AdamW
  (decoupled weight decay, wd=0.02, lr=0.01), full-batch, 35% of the 2,209
  possible (a,b) pairs held out for training, remaining 65% held out as
  test.
- `grok_log.json` — full per-20-epoch train/test loss and accuracy log for
  the actual run (20,000 epochs, ~37s wall clock, single seed).
- Measured result this run: train accuracy reaches 100% at epoch 60; test
  accuracy is 41.2% at epoch 1,000, 81.9% at epoch 7,500, and crosses 90%
  at epoch 19,700 — roughly 328x the epoch count it took to memorize the
  training set. Training loss is ~0 for the entire 19,640-epoch gap.
- Note on shape: this run's generalization curve is a long, steady climb
  rather than a razor-sharp cliff — both shapes are documented in the
  literature depending on hyperparameters (weight decay, train fraction,
  seed). Reported here exactly as observed, not smoothed toward the
  more dramatic "sudden leap" framing some papers show.
- One debugging note worth keeping honest: the first version of this
  script applied weight decay by adding it into the gradient before Adam's
  per-parameter normalization ("Adam + L2"). That silently decayed every
  weight to zero before training ever got traction, because Adam's
  normalization inflates a tiny, real weight-decay gradient to the same
  step size as a large task gradient. Switching to decoupled weight decay
  (true AdamW, per Loshchilov & Hutter 2019) fixed it. Left as a comment in
  `grok.py`.

**Hypothesis (owner's framing, explicitly not fact):**
- The read offered in the draft — that most zero-training-loss solutions
  are memorization and a small minority are the general algorithm, and
  weight decay spends the 19,640 "silent" epochs searching from the
  nearest zero-loss point toward the rare good one — is the owner's own
  synthesis, stated as a guess in the draft copy, not a proven claim.

## Files
- `grok.py` — training script (numpy only)
- `grok_log.json` — full accuracy/loss log (every 20 epochs)
- `grok_ds.json` — downsampled log used to build the visual
- `visual.html` — animated ask+evidence visual (self-contained, no network calls)
