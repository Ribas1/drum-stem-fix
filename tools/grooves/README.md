# Repeated groove review

This offline tool ranks evidence for possible omissions in an existing drum draft. It never writes notes, quantizes the recording or substitutes one performance for another.

Use Python 3.10+ with mido, NumPy and SciPy. Run from this directory.

```sh
python -m unittest -v
python context.py source.wav render.wav draft.mid --preclean clean.wav > review.json
python evaluate.py omissions.json review.json audio_alerts.json
```

Use aligned stereo files of the same duration, at least 32 kHz, and channel 10 MIDI. If preclean is omitted the source serves both roles. Verify the pitch groups for custom kits. Keep audio, MIDI, and event-level output local.

## Interpretation

An attack must rise in both inputs and exceed the kit render in its normalized band. A note in the same family within 55 ms vetoes the proposal. This intentionally limits sensitivity to fast doubles. Matching masks the central 75 ms on either side before comparing surrounding drum-family timing across three scales. The 20 ms search step is internal and does not change timestamps. The search considers rests and requires agreement in at least two nonoverlapping reference windows, with at least 75% of selected peers voting for the lane.

A supported result is a review priority. Other statuses indicate weak relative energy, a possible tom overlap or kick decay. Similarity is a cosine score, not a probability. Unique fills, kit changes, centered toms, repeated omissions, very short recordings and large tempo shifts can defeat the method. A lack of findings does not validate the whole performance.

For controlled evaluation use JSON lists of objects with ms in milliseconds and lane set to kick, snare, tom or cymbal. The review output additionally supplies status. The scorer pairs same-family alerts once within 40 ms and reports overlap with independent audio alerts. Measure added recall separately from corroboration. Do not treat repeats of the same performance as cross-song validation.
