# Acquisition and playback decision

The [0.2 insert](PROTOTYPE.md) now measures playback directly. The original file workflow follows.

Use a dry, aligned WAV for the first repair build. Retain the supplied
project start frame, project rate and exact requested duration separately.
Require confirmation of the range when a bounce includes an extra tail.
Reject wrong rates or short files. Never silently stretch, normalise or
trim to the first hit. If capture is interrupted, discard the job and
offer aligned import. After a region edit, invalidate stale analysis.

A live insert sees only rendered buffers. Capture avoids a manual export
but costs a full pass and needs continuous host positions. The offline
Capture model rejects gaps, duplicate blocks, cycle wraps, overruns and
cancelled jobs. Use bounded queues into a worker, never Python, disk IO
or inference on the render thread. Overflow invalidates the take.

Prior Session Drummer export tests preserved markers at both rates but
produced longer files. Its fixed MIDI FX reached SD3 in Logic. Neither
result validates Stem Fix as a host plug-in.

## MIDI delivery

Start with editable Standard MIDI File import onto an SD3 instrument
track at the same origin. Use the actual project tempo map. Convert each
relative sample once, accumulate exact beat fractions, then round to
960 PPQ. Reject unmodelled ramps until approximation error is bounded.
Keep the original frames for timing checks. A separate MIDI FX is an
option if region import cannot meet the workflow.

## Local verification

Run python3 -B -m unittest discover -v. Generated WAV markers and simulated
64, 128 and 512 frame buffers must agree at 44.1 and 48 kHz, including a
short last block. Tests also cover a step tempo change and cancellation.

M3 host checks remain open. In a disposable project compare imported and
captured markers with a nonzero origin, interrupt with seek, cycle and
stop, then bounce and reopen. Require zero frame displacement in bypass.
At M8 import a MIDI pattern across a tempo change and check onset ticks
within one tick, overlapping hits and SD3 articulations by ear.
