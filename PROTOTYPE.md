# Stem Fix 0.4.1 · Apple Silicon preview

The same local analysis runs in a stereo AUv2 effect and a standalone Mac app.
In Logic, analyse playback directly. For standalone use, open a drum stem. WAV is the tested format. The file reader
accepts one or two channels and standard rates divisible by 100 from 16 to
192 kHz, for up to 30 minutes. Use the original PCM file rather than a lossy
copy with possible encoder padding.

## Try it without installation

1. Launch StemFix.app and open or drop a drum WAV. The analysis needs no playback.
2. Click the waveform or a table row. The green background marks the reference.
   Pick a representative section with similar playing and click Use as reference.
   At least four kick-like and three snare-like attacks are needed.
3. Read the gain in dB. The default is 70% of the estimated correction. Try a
   lower setting for intentional crescendos. Copy report sends a tab-separated
   summary to the clipboard. Undo restores one previous setting.
4. Export WAV to a new name. Import it at the exact same start in Logic, turn
   Flex off, and alternate solo between the two tracks. Avoid playing them
   together or applying the insert to the repaired file.

## Use the insert

Save your project and quit Logic. Double-click Install-Stem-Fix.command beside
StemFix.component. The installer backs up a signed Stem Fix 0.1.0, 0.2.0, 0.3.0 or 0.4.0 in a Backup
folder beside the installer, installs the component and runs auval. Keep the
validation log. To revert, quit Logic, move the new StemFix.component out of
~/Library/Audio/Plug-Ins/Components and put the backup there.

1. Insert **Audio FX → Audio Units → Session Drummer → Stem Fix → Stereo**
   on the drum track. Place it first to measure the dry sound. The insert
   hears everything upstream, including edits and earlier effects.
2. Disable Cycle, position the playhead at the start of the passage and click
   **Analyse track**. Press Play in Logic. Let it run continuously, ideally
   for several eight-second sections. The insert passes the input through
   unchanged and stores measurements only. The first playing buffer sets the
   start position. The maximum is 30 minutes.
3. Stop playback. If the editor still says Listening, click **Finish**.
   Cancel discards the pass. Looping or seeking during a pass can invalidate
   it. Check the reference section and select another if needed.
4. Replay the same passage. Switch from **Original** to **Repair**. Use
   Match level for comparison and turn it off before bouncing in Logic.
   Outside the analysed range or without host position the signal stays dry.
   Times in the report are relative to the captured start.

The project stores the analysis with the plug-in settings. Repeat the pass
after moving or editing regions or changing upstream processing. Use the
standalone app for file export or if the host cannot provide transport data.

## Interpret the results

Each eight-second section compares median attack levels against the reference.
The waveform is a peak overview. The mint curve shows proposed level changes.
Orange bars are listening cues for timbre or stereo shifts. K / S counts are
estimates from low and body-band resonances. They are not a transcription.
The width metric measures side energy across the whole section. Cymbal wash,
fills, room sound and intentional changes in dynamics can all affect it.

Gain requires both families to move in the same direction, remain within
2 dB of one another and average at least 0.75 dB of change. Correction is
limited to 3 dB before strength and uses smooth transitions up to 650 ms.
Boosts respect measured sample peaks with 1 dB headroom. There is no true
peak limiter. Check levels if Logic feeds the plug-in a louder signal.
Tone and Width default to off. Both require a usable neighbouring section
with a similar shift. Tone adjusts the centre signal at 320 Hz and 3.3 kHz
by up to 1.5 dB. Width adjusts the side signal by up to 2 dB. The shared
Strength slider scales all corrections. EQ and M/S badges show proposed
moves. Copy report includes the signed trims. These are section estimates
and can affect other instruments and cymbals. Match level approximates the
level curve only. Check tone and stereo changes by ear, including in mono.
Timing and kit selection are unchanged.

## Reproduce locally

With Xcode selected and Python 3.12+ available, run `make all test`.
The native tests call the compiled factory directly, including editor
discovery, callbacks, bypass, timing and preset restoration. They do not
replace Apple validation or a live Logic session. To package locally run
`make package`. Builds are ad-hoc signed for local testing, not notarised.

Use `build/test-unit build/StemFix.component/Contents/MacOS/StemFix input.wav new-output.wav`
for a private round-trip test. Use a fresh destination. Audio stays local.

### Tail preview

Enable Tail to reduce long bass decay near 65 Hz in sections where the
low-frequency tail is persistently stronger than the reference. On detected
low attacks the trim stays off for 40 ms, ramps in and releases by 230 ms.
The maximum is 3 dB at full strength. Fast overlapping hits and sustained
bass leakage can fool the detector. Compare on headphones. EQ and Tail act
on the centre component of the whole stem, without isolating instruments.

Automatic reference selection scores kick-like and snare-like levels
separately against the medians of populated sections. It favours earlier
grooves with enough observations. A sparse passage cannot serve as the
automatic reference when usable sections exist. Select any suitable row
to override it. Saved maps keep their reference until the next scan.

### Kick and Snare preview

Kick and Snare are independent, optional centre-band controls. A section
must show a persistent difference in hit levels, and whole-section gain
must be inactive. The K and S indicators identify eligible sections.
The detector follows relative energy near 65 and 190 Hz and limits each
move to 1.5 dB at full strength. Overlapping instruments, bass bleed and
toms can change the result. These controls do not separate the kit.

### Preserve an intentional change

Select an eight-second section and click **Keep original**. The protected
area turns amber and its repair moves are disabled. **Allow repair** restores
the automatic proposal. The reference already has no repair moves. Undo
restores the previous selection settings. Live changes ramp for 10 ms.
Match level can still attenuate an entire audition, so turn it off before
bouncing. A new analysis clears all protected areas. The insert reads older
settings, but projects saved with the new section mask require the new build.

Select a row to see the input sample peak, correlation and proposed trims
in dB. A low-headroom cue starts at -1 dBFS. A sample at or above 0 dBFS
deserves inspection but cannot prove clipping. Check mono indicates negative
correlation below -0.1 in an active section. These warnings remain visible
in the copied report for protected areas. There is no automatic de-clipping.

For new analyses the gain correction also stops at twice the smaller
of the kick-like and snare-like deviations. This bounds the estimated
error of each family under a common level change. Tone, stereo, tail
and band-specific changes can affect subsequent measurements.
