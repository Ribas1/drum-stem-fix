# Private evaluation protocol

## Freeze the comparison

Keep a private manifest of source fingerprints, origin, sample rate, kit
profile, section labels, tool revisions and settings. Split by complete song
before tuning. Keep alternate renders and excerpts together. Reserve unseen
songs for a final locked run. If tuning resumes, retire those songs from the
holdout. Never report a development result as an independent estimate.

Run python3 -B -m unittest discover -v. The public controls use synthetic
values. The gain estimator needs four paired attacks, ignores silence and
caps the median inverse offset at 3 dB. It neither renders nor guarantees
headroom. For M2 inject known gain curves into clean stems and measure
residual dB, sample peaks, transient contrast and unmodified controls.

## Development reference

An external private prototype was rerun on one stereo PCM16 48 kHz stem.
The MIDI and gain renders reproduced byte for byte. It uses 10 ms hops,
low-band energy and flux for kicks, mid-band rise with bass rejection for
snares, then compares strong isolated hits in 12 second windows. Both
instruments agreed on drift in 7 of 23 windows. Gain ranged from -2.91 to
0 dB. This sparse agreement argues for showing uncertainty in the UI.

| Voice | Predicted | Reference | Paired | Extra | Missed | Median absolute ms |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Kick | 600 | 575 | 533 | 67 | 42 | 4.69 |
| Snare | 261 | 217 | 215 | 46 | 2 | 4.17 |

Reference MIDI is provisional. Match separately by voice in elapsed time,
earliest feasible one-to-one pairing within 30 ms inclusive. Report counts,
precision (paired / predicted), recall (paired / reference), median and
95th percentile absolute errors per song. Mark zero denominators unavailable.
The public controls test scoring logic, not the private detector.

## Comparators and listening

Run SD3 Tracker locally on the identical dry source and range. Log version,
preset, detection settings, mapping and human edit time. Score untouched
exports first and edited exports separately. Confirm annotations by ear,
especially overlaps. No new Tracker or neural model score is claimed here.

Screen code, weights and data independently. The upstream
[ADTOF project](https://github.com/MZehren/ADTOF/blob/master/README.md)
declares CC BY-NC-SA 4.0 for repository content. Exclude it from the build.
Do not infer permission for separate downloads or ports. Record exact
revision, provenance and permitted uses before evaluating any model.
The current baseline uses only the Python standard library.

Randomise concealed A/B order with a recorded seed. Match overall playback
level without normalising individual sections. Include identical pairs,
stable sections, quiet hits, fills and transitions. Listen solo and in mix.
Score consistency, punch, cymbal damage, pumping and preference including
ties. Reveal identities only after recording judgements. Investigate any
regression before adopting defaults. Keep recordings and logs local.

## Paired corruption check

Run `make build/test-recording` followed by
`build/test-recording "/path/to/stereo.wav"`. Each non-overlapping eight
second passage is followed in memory by two copies with a known change.
Set the clean passage as reference. Measure the middle six seconds of the
first altered copy at 70% with every repair enabled. Level tests compare
mid energy and width tests compare side energy. The clean control also
checks both sample planes. Changes smaller than 0.01 dB are ignored in
counts. The +2 dB side test probes the deliberate dead zone.

Skip partial passages, sparse reference sections and, for side tests,
references with very little stereo energy. Report sample counts. Repeated
copies are a diagnostic for sign, magnitude and false positives. Success
does not establish performance on natural changes or held-out recordings.

## Paced AU playback

Run `make test` then
`build/test-unit build/StemFix.component/Contents/MacOS/StemFix --stress "/path/to/stereo.wav" 600`.
The last argument is wall-clock seconds. Use a short recording, up to 10
minutes, because the harness preloads float PCM. It cycles block sizes
between passes, changes options, checks finite output and tests hard bypass
for exact samples. It never opens a sound device. Only aggregate values go
to stdout. An over-budget count means elapsed render time exceeded that
buffer's duration on this process. Scheduling interruptions can contribute.
A zero count does not guarantee glitch-free playback in a loaded DAW.
