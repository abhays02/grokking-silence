<!-- flight-log-visuals:start -->
<p align="center"><img src="docs/flight-log/flight-log-motion.gif" width="720" alt="Grokking Silence — Flight-Log project identity" /></p>
<p align="center"><img src="docs/flight-log/flight-log-workflow.gif" width="720" alt="Documented workflow: Train → Measure → Replay" /></p>
<!-- flight-log-visuals:end -->

# grokking-silence

A neural network memorizes its training set in 60 epochs, then keeps training
for 19,640 more — training loss already zero — and only then learns the rule.

This is the smallest reproduction of grokking I could build: a two-layer
network with quadratic activation learning addition mod 47, AdamW, weight
decay 0.02, trained on 35% of all pairs. Architecture follows Gromov,
"Grokking modular arithmetic" (arXiv:2301.02679).

## What happened

| epoch | train accuracy | test accuracy |
|---|---|---|
| 60 | 100% | ~2% (chance) |
| 1,000 | 100% | 41% |
| 7,500 | 100% | 82% |
| 19,700 | 100% | 90%+ |

## Files

- `grok.py` — the full experiment, no dependencies beyond numpy
- `grok_log.json` — raw accuracy/loss log from the run behind every number above
- `grok_ds.json` — the exact train/test split used
- `visual.html` — self-contained animated replay of the run (open in a browser)
- `compute.md` — claim-by-claim classification: established / verified / hypothesis

## Run it

    python grok.py

Background: Power et al., arXiv:2201.02177 (names the phenomenon);
Nanda et al., arXiv:2301.05217 (reverse-engineers what the network finds);
Ootani, arXiv:2607.05104 (why it is still not settled).
Why gradient descent keeps moving at zero training loss is an open question.
