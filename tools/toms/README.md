# Stereo tom review

Run offline with Python 3.10+, NumPy, SciPy and mido. From this directory use

```sh
python -m unittest -v
python benchmark.py intact.wav complete.mid --folds 3
python tom.py source.wav draft.mid --preclean cleaned.wav > suggestions.json
```

Use a stereo drum stem and aligned Type 0 or 1 MIDI on channel 10. Run the benchmark with the intact transcription to withhold alternate hits per lane. Folds without enough examples report no calibrated lane. The optional precleaned file must have the same timeline. The command only reads the inputs. Keep recordings, suggestions and learned profiles out of version control.

## What it measures

The analysis uses stereo difference to reduce centered kick energy, estimates a ringing pitch for each MIDI tom lane from at least three aligned examples and searches for additional attacks. A simultaneous kick does not veto a tom. Two higher bands provide independent evidence of a stick attack during fast repeats. The implementation uses 5 ms frames and a 60–220 Hz pitch range. The margin is peak dB above a lane threshold, not a probability.

The output includes each usable pitch profile and review candidates with elapsed milliseconds and MIDI note. Corroboration means a second pass on cleaned audio found the same lane within 25 ms. Review unconfirmed candidates manually. An empty profile means insufficient evidence. Mono, centered toms, sparse lanes, changing tunings and close fills remain challenging. Limit inputs to drum-only tracks.

## Regression protocol

Withhold disjoint groups of aligned notes from a draft. Keep the intact reference audio. Calibrate only on remaining notes and match each proposal once to a removed note of the same lane within 40 ms. Count extras separately. Repeat with the unmodified draft and with a tom-free negative render using the full kit profile. Repeating the same notes on another kit measures sensitivity to sound changes, not independent song accuracy.
