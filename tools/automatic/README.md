# Automatic offline transcription and articulation review

Use Python 3.10+, mido, NumPy and SciPy. Run from the tools directory.

```sh
python -m unittest automatic.test_performance automatic.test_voices
```

This package supplies analysis stages. The local host supplies neural onset
prediction, instrument samples, kit mapping, rendering and export. It does
not execute inside an audio callback.

## Pipeline

Call pipeline.run(source, dest, transcribe, stereo_draft, bounce, finish).
The destination must be new. Stages run in the following order.

1. transcribe(source, draft) writes Original-Drums.wav, Preclean-Drums.wav
   and SD3.mid in draft. Use aligned stereo 48 kHz PCM16 and channel 10.
2. stereo_draft(dest) calls onsets.recover on that source and draft event
   list and exports initial.mid and initial.wav with the same duration.
3. The coordinator computes acoustic and repeated-pattern evidence and a
   performance draft. Times in reports and note triples are milliseconds.
4. finish(dest, rows, curves, evidence) calls voices.resolve using a calibrated
   kit, the two recordings and optionally joint shell models. Save alternatives
   and gesture reports. Return the final (ms, note, velocity) list.
5. bounce(dest, events) exports MIDI and synthesizes a new kit bounce. Apply
   sustain.restore to normalized stereo floats using isolated high-passed
   post-attack kit tails indexed by pitch. Apply any mix processing separately.
   Audio sustain and EQ are not encoded in MIDI.

Calibrate voices.fit with (note, stereo clip) examples. Each clip starts at
the attack and contains 400 ms at 48 kHz. Supply kick and snare samples as
well to voices.overlap_models. Include multiple velocities per articulation.
Verify the host note map, particularly the extended hat notes 24 and 25.
Do not infer label accuracy from the presence of a mapped MIDI note.

## Limitations

This is a proposal engine. No regular beat grid is imposed. Recurrent doubles
can be intentional. The planner can mistake them for extraction artifacts.
Inspect the saved decision deltas. Confidence is a distance heuristic.
Chokes prevent artificial tail extension. Gesture tags retain separate
note strokes. Dense overlap, unknown kits, heavy bleed, repeated crash wash
and tom tuning changes all require independent listening validation.

For testing, withhold distinct samples from calibration. Report best-label
and accepted-label results separately. Include simultaneous strikes and
negative examples with no added cymbal. Neither preclean agreement nor
matching a reviewed draft is an independent measure of transcription accuracy.
Keep source audio, sample banks, weights, event lists and renders private.
