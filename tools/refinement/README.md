# Performance refinement

Run offline from the tools directory with Python 3.10+, NumPy, SciPy and mido.
The sibling grooves package supplies masked repeat matching. Use aligned stereo
48 kHz WAVs, a matching kit bounce and a synchronous channel 10 MIDI draft.

```sh
python -m refinement.review source.wav clean.wav kit.wav draft.mid > review.json
python -m unittest refinement.test_review
```

All times are milliseconds. Review scans the entire recording. Soft snare
proposals require votes from recurring neighborhoods, local kick overlap, a
deficit in the kit and a distinct body and noise attack in both source views.
This supplements the existing detector only in repeated passages. Kick
decisions distinguish renewed attacks, likely ringing and uncertainty.
No kick is added or deleted. Existing doubles are reported for inspection.

Closed hats (42) are assessed over 355 ms in two treble bands. Early and late
levels estimate short, intermediate or long sustain. The labels describe
acoustic behavior, not a measured pedal position. Intervening strikes, explicit
pedal closures, weak onsets or conflicting evidence limit proposals. A sustained
crash or bleed can still mimic a long hat. The method is conservative around
fills and does not resolve every overlap.

Use plan.proposals with a list of review results and a corresponding list of
drafts. Each draft is a list of (ms, note, velocity) tuples. Only pool alternate
transcriptions of the same aligned recording. A snare suggestion can transfer
if all drafts have a kick and no nearby snare or tom. Hat substitutions need
agreement at the same time. Audition suggestions before selecting them.
plan.apply returns a separate event list. Supply the actual kit pitches for
'partly open' and 'open'. Retain original ticks for untouched notes when
exporting. A MIDI articulation change cannot encode an exact audio decay curve.

Thresholds are engineering heuristics. Measure on unseen material before
assuming generalization. Keep recordings, drafts and reports private.
