# Cymbal review

Offline diagnostics for aligned stereo drum stems. Install NumPy, SciPy and mido and run from this directory with Python 3.10+.

```sh
python -m unittest -v
python review.py source.wav kit.wav draft.mid --preclean cleaned.wav > alerts.json
python benchmark.py expected.json alerts.json
```

Use at least one second of stereo WAV at 32 kHz or above with matching start and duration. Supply synchronous MIDI on channel 10. Check the METAL mapping in review.py against the kit. Notes 21, 24, 25 and 60 are kit-specific. Keep all media and analysis output private.

## How to read alerts

- Short or long sustain compares the first 30 ms to a later 55–155 ms window, stopping before a subsequent cymbal. The signs of the dB gaps refer to source minus render after independent treble normalization.
- A late accent is a candidate for review when stereo width returns after a snare without a corresponding increase in centered attack energy.
- Missing and extra strikes are checked only for closely matching recordings. When the median difference in shared active treble exceeds 2.5 dB, the detector uses stricter duration checks and reports prolonged gaps by their midpoint. A gap does not establish a strike time.
- The optional cleaned track must agree on the direction of a difference. It shares the same recording and cannot independently establish ground truth.

This flags articulation length, not an exact replacement MIDI pitch. Overlapping crashes, quiet ride work, short gaps, kit changes, and cymbal wash can obscure transients. No events are automatically inserted or removed.

## Validation

Supply two JSON lists. Each expected event needs ms (integer milliseconds), kind (exact alert label) and optionally note (original MIDI lane for grouping). The scorer pairs each event once within 40 ms and reports unmatched alerts separately. Use independently selected note changes for evaluation and compare an unchanged recording against itself. Reverse comparisons test excess events on the same edits and should be reported separately.
