# Stem Fix 0.1 · Apple Silicon preview

The same local analysis runs in a stereo AUv2 effect and a standalone Mac app.
Use a full, unedited drum stem. WAV is the tested format. The file reader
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

Save your project before restarting Logic. With the component and installer
in the same folder, double-click Install-Stem-Fix.command. The installer
copies only the component into the current user's Components folder and
runs auval. It refuses to overwrite a different build. A validation log
appears in that same installer folder. To uninstall, close Logic and move
only StemFix.component out of ~/Library/Audio/Plug-Ins/Components.

In a test project, put the original stereo file at the project start and
choose **Audio FX → Audio Units → Session Drummer → Stem Fix → Stereo**.
Use the custom editor. Click Open stem and select the same file. The insert
does not capture audio or read your project. Keep the region untrimmed and
unstretched. Put the insert first, before any processing or gain changes.

Start in Original. Verify the host position against the waveform. If the
file starts later, enter its start in seconds on the host timeline and
press Return. Switch to Repair, then compare Original and Repair with Match
level on. Matching estimates whole-file energy and only attenuates the
louder path. Turn matching off before bouncing. Export WAV always applies
the proposed correction to the file, independent of audition and offset.

When the host supplies no transport position the effect stays dry. Use
the standalone workflow if the host blocks the file picker, displays a
generic UI, fails validation or shows an offset you cannot reconcile.
The analysis map is stored with plug-in state. Reopen the source to export
after closing the editor. Reanalyse after editing the region.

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
The prototype leaves tone, width, timing and kit selection alone.

## Reproduce locally

With Xcode selected and Python 3.12+ available, run `make all test`.
The native tests call the compiled factory directly, including editor
discovery, callbacks, bypass, timing and preset restoration. They do not
replace Apple validation or a live Logic session. To package locally run
`make package`. Builds are ad-hoc signed for local testing, not notarised.

Use `build/test-unit build/StemFix.component/Contents/MacOS/StemFix input.wav new-output.wav`
for a private round-trip test. Use a fresh destination. Audio stays local.
