# Concurrent cymbal diagnostic

The draft decoder can select one metal articulation per candidate. For an attack containing a crash and a hat, counting any metal onset as a success hides the missing voice. This diagnostic separates those questions. It is not connected to the render path.

## Protocol

Use time-aligned stereo float arrays at 48 kHz and events in integer milliseconds. Each row has an onset, MIDI note and velocity. The positive labels are crash 49 and any supported hat, including the draft's note 21. Other cymbals act as negative examples for these two labels. This experiment does not classify the full kit.

```python
import numpy as np
from automatic.layer_probe import examples, fit, probe, evaluate

# Each training item is a recording and the MIDI used to render it.
parts = [examples(audio, notes) for audio, notes in training]
model = fit(np.vstack([x for x, y in parts]), np.vstack([y for x, y in parts]))

# The test performance and every variation of it stay out of training.
predicted = probe(held_out_audio, detected_draft, model)
report = evaluate(held_out_reference, predicted, threshold=0.8)
```

The feature extractor measures band energy, stereo width, pan and decay around each onset. It excludes incomplete windows at the edges. Two regularized logistic models assign separate scores. Their outputs are not calibrated confidence estimates.

Group metal notes within 15 ms of the first attack. For each metric match times one-to-one within 30 ms. The metal count includes all candidates with a complete window. The crash count requires a high crash score. The pair count requires both scores to reach the threshold. Compute precision from matched over predicted and recall from matched over reference. An empty denominator has no defined percentage.

## Interpretation

Split by performance before creating audio variations. Report counts for each song as well as pooled counts. Repeated variations share the same underlying strokes, so do not treat them as independent examples. Compare predictions from actual draft times with a separate run at known times to measure how much the onset detector limits the result.

The single-kit experiment recovered many paired hits on held-out renders. Applying those same models to the original stems produced substantial disagreement with the existing transcriptions. Neither the original MIDI draft nor the cleaned stem establishes ground truth. Keep the scores outside automatic editing until a separate kit and independently annotated source recordings support transfer.
