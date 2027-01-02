# M70–M79 · Source-guided drum processing preview

M51 is the immutable listening baseline. The new stage accepts the previously verified automatic mix and fixed kick/snare bus. It never uses listener votes, song identifiers or historical audio as reconstruction inputs.

## Run locally

From the repository root, with the existing offline Python environment and a fresh output directory, run

```sh
python -m tools.automatic.adaptive_pipeline output original.wav accepted.wav fixed.wav events.json --checks checks.json --pads pads.json --native
```

All audio must be aligned 48 kHz float stereo or the corresponding integer PCM. Use the fixed bus at its original mix gain. Events are [ms,note,velocity]. Checks are [label,start_ms,end_ms] and pads are integer ms. Both are optional. An empty checklist only checks the entire recording. A failed gate returns the previous audio and records the reason. A successful gate does not imply listener approval. Layer diagnostics use adaptive_pipeline.run with a calibrated note-to-velocity-to-sample dictionary and note-to-family labels.

## Listening and attribution

M70 replays the accepted phase_match edits with an optional capture callback receiving family, slice and audio delta. Summing captured drum and metal contributions recovered the whole-kit trial in the three earlier excerpts within 2e-6. experiment.isolate transfers spectral colour and level contours separately. The saved crash was available for the first song. Subtracting the earlier shell estimate on the other songs leaves a residual that may contain drum energy. Those are diagnostic hybrids only. M58 omits the later M62 processing.

M71 compares matched signals and tallies preferences without fitting weights. We evaluated the exact level-matched drum PCM in the five-way player, including the fades. The onset spectral error was lowest for the whole-kit trial in all three windows, contradicting the listener’s preferred take on the first two. Three windows from three recordings do not establish which feature causes a preference. No preference model is deployed.

Use room_export.export with private 5.6-second takes, matching accompaniment and mix ratios. Serve only the export directory on loopback. Review rows have extra controls. Blind order and votes remain in memory. The player equalizes RMS, not integrated loudness.

## Detection benchmark

M72–M73 use known_performance.cases with seeds 703100 through 703108 and 84 seconds per seed. Render the events through the private kit. Normalize the peak to 0.82. For indices modulo three of one or two use 0.67 tanh(3.2 x). For the third condition apply a third-order 12.6 kHz low pass, 13 percent delayed copy at 2790 frames and Gaussian noise at 0.001 RMS. Labels stay outside inference. The last three seeds are a separate evaluation partition using the same kit. These are stress tests, not estimates of transcription quality on the user's music.

Match once within 25 ms and the same family. Across 5,537 attacks the draft F1 was 0.5287, stereo recovery 0.5054, the post-groove map 0.5282, and the proposed detector on that map 0.5317. In a separate M57 comparison using calibrated sample playback for the bounce callback, F1 changed from 0.5290 to 0.5326. Exact note agreement among matched hits fell from 95.17 to 94.45 percent. Timing error increased from 1.63 to 1.66 ms. M75–M76 remain review-only. They identify new spectral attacks and estimate competing voices after removing shell energy. No event edits were promoted.

## Adaptive processing

M74 and M77 compare unchanged audio against bounded colour, dynamics and decay alternatives using the original and the existing mix minus the fixed bus. A shared stereo transform avoids recomputing the analysis for each hypothesis. Test block-level errors, both one-second dynamics windows, individual fingerprints, competing high-band and stereo measurements, clipping and protected intervals. A later whole-track and local comparison can reject the entire candidate. No copying of source waveform, sample replacement or microphone automation is involved.

| Recording | Previous onset error | Adaptive | Changed blocks |
| --- | ---: | ---: | ---: |
| 1 | 1.330 | 1.300 | 19 |
| 2 | 1.258 | 1.244 | 11 |
| 3 | 1.654 | 1.634 | 23 |

All 24 local checks and three full-track gates passed. The two earlier preferred M51 windows are unchanged from M62. Protection against a regression relative to M62 does not establish a win over M51. The three 48 kHz renders took about 11–16 seconds each for the adaptive stage with precomputed buses.

M78 evaluated two other complete recordings without tuning or per-recording locks. One is an alternate recording of a known song. Both use fresh automatic transcription and split SD3 bounces followed by guarded_mix and adaptive_mix, without historical M58 bounces. Full-track errors fell from 6.171 to 6.104 and 15.384 to 15.146. These small improvements leave substantial error. No verified ground-truth MIDI exists for those recordings.

## M79 · Native audio

The preview is a separate Audio Unit with subtype SfPr. It needs the local StemFix 0.5.1 source directory and macOS toolchain. No install or replacement is performed.

```sh
python tools/automatic/native79/build.py "$SOURCE_DIR" build
xcrun clang++ -std=c++20 -O3 -fobjc-arc -framework Cocoa -framework AudioToolbox tools/automatic/native79/Check.mm -o build/check
build/check build/StemFixPrepared.component/Contents/MacOS/StemFixPrepared output/Matched.sfr
```

The cache contains private original and rendered PCM. Do not commit or distribute it. The view loads it off the render thread. A 48 kHz host must supply matching noninterleaved stereo floats and a valid transport sample position with the original stem at zero. A mismatched block, bypass, stopped transport or unsupported rate leaves the input untouched. The project does not persist the cache across sessions. This is native playback of an offline analysis, not real-time transcription.

The factory harness exercised all 44,236,800 frames of the three recordings, seeking, mismatch and bypass. No Logic session or installation was tested.
