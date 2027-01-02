# Guarded offline reconstruction

Opt in after the M58 offline SD3 stage. This branch does not change legacy defaults, the native plug-in or the listening baseline. No original audio is pasted into a reconstruction.

```python
from tools.automatic import guarded_pipeline
audio, accepted = guarded_pipeline.run(
    dest, source, m58, fixed_kick_snare, events, pads,
    checks=clips, bank=layers, bounce=render_shells, scale=kit_gain,
)
```

All arrays are aligned stereo float at 48 kHz. Supply a new directory, the original drum track, M58 render, M56 fixed kick/snare bus at the same gain, M58 integer [ms, note, velocity] rows, and detected pad times in ms. The private checks list holds (description, start_ms, end_ms) intervals. Those intervals only enter evaluation. They never influence local detection, fitting or ranking. An empty list provides whole-song checks only.

## Candidate path

- M59 computes whole-track band, stereo, envelope, rise and low-band errors plus four families of onset fingerprints. The same checks run on private listening fixtures. A deterioration over 1e-6 in any aggregate rejects the entire candidate. Reject invalid audio and unexpected changes outside selected blocks. Report per-family metrics only for hits with a full measurement window. Fingerprints measure a mixed signal near a hit, not isolated stems.
- M60 estimates 650 ms mid/side band envelopes from recurring event labels using iterative residual updates, requiring at least three examples. A mapped voice is a hypothesis, not verified physical identity. Small groups and changing kits can bias the estimates.
- M61 compares accumulated tails, an individual attack, timing alternatives and a competing voice using constrained fits. Independent attack review uses short stereo spectral rises. Only the support for the existing strike affects the audio. Neither estimator inserts, deletes or moves notes.
- M62 fits bounded smooth high-band corrections to the bus after subtracting the fixed kick and snare. Gain begins above 6.3 kHz. It follows learned cymbal contributions, reduces influence near toms and pads, and vetoes local dynamics regressions. One-second blocks compare two strengths with leaving the audio alone. It requires a mean fingerprint improvement of 0.02 and no individual fingerprint loss above 1e-6 in the measured window. The residual bus can include other instruments. Perfect source separation is not assumed.

Matched.wav contains the original M58 render on a failed gate. Check checks.json before using it. The original events remain in events.json. analysis.json records decisions, counts, timing and overlap evidence. MIDI alone does not include audio processing.

## Experimental paths and limits

Supply optional layers as note to velocity to stereo sample mappings and a callback that renders an entire shell event list. The callback must use consistent latency and return an unscaled aligned float array. Supply the positive gain used for this kit. M63–M65 test calibrated sample attack offsets, local pulse agreement, velocity-layer and level fits, and the existing residual roll search. Compare control and trial bounces locally and reject clipping or regressions. experimental.json is diagnostic only. Changes in round-robin samples can affect attribution. No new roll strokes passed on the test tracks.

For M66, kit_review.compare accepts the source, candidate, aligned all-shell bus at mix gain, rows, kit labels, layers, pads and checks. It evaluates existing per-phase EQ and envelope matching across the kit. A separately bounced shell bus is an approximation. This does not control SD3 room microphones, tuning or compression. M67–M68 compare real renders, bound corrections and fall back under disagreement. The optional experiments never modify the accepted output. This is a bounded search, not open-ended optimization.

## Private results

Three automatic M58 maps retained all 4,149 events. The listening reference was verified independently and excluded from fitting. 162 of 734 evaluated blocks passed. All nine whole-track scores and all applicable scores at 24 passage checks passed relative to M58. Sixteen checks had some sample changes. Intervals can overlap. No inference of perceptual equivalence follows from these checks.

| Track | M51 onset error | M58 | M62 | Changed blocks |
| --- | ---: | ---: | ---: | ---: |
| 1 | 1.915 | 1.363 | 1.330 | 76 |
| 2 | 1.665 | 1.277 | 1.258 | 32 |
| 3 | 2.278 | 1.676 | 1.654 | 54 |

M51 still has lower full-track high-band error. The timing and velocity experiment regressed on tracks 1 and 2 and clipped on track 3. The full-kit trial worsened seven passage checks despite passing overall averages. Both were excluded.

For M69 run overlap_validation.run(bank, seed, independent=flag) on the private kit with 48 kHz one-second samples for 36, 38, 42 and 49. Five held-out seeds 77201 through 77205 measured timing within 10 ms after displacing annotations by 60 ms. Under compression the template method recovered 32/85 shifted hits and independent review recovered 57/85. Independent review kept 133/180 correctly timed hits within tolerance and flagged only 25/40 absent strikes as weak. These are diagnostic tests using known sample events. Unseen song validation and blinded listener judgments remain open. No real-song ground truth is implied.
