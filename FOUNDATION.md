# Stem Fix feasibility tools

Use CPython 3.12 or newer on macOS. From a clean checkout run
`python3 -B -m unittest discover -v` and `python3 -B probe.py /path/to/stem.wav`.
The baseline needs no package install, DAW, hosted runner or sibling checkout.
The Python runner is an offline reference for a future native Audio Unit.

The probe measures integer PCM at 44.1 or 48 kHz. RMS uses all channels
and includes silence. A null RMS means digital silence. Sample peak is
not true peak. The first nonzero frame can be noise, so never use it to
trim or infer a project offset. Only aggregate values go to stdout.

## Session Drummer reuse audit

| Prior experiment | Decision |
|---|---|
| Logic export markers and stem validation | Retain integer frames, declared origins and marker checks. Accept a single drum stem and flag silence instead of applying multitrack rejection rules. |
| Fixed Drums MIDI FX | Reuse transport tests and callback constraints. A MIDI generator cannot serve as our audio insert. Use a distinct AU identity. |
| Musical timeline | Retain explicit tempo maps, note ordering and profile checks. Never infer the project tempo from an imported MIDI header. |
| Guitar composition and humanisation | Exclude generation, inferred fills and random timing. Preserve recorded events. |
| Experimental gain and onset scripts | Keep the prior run as development evidence only. Recheck on independent songs before tuning defaults. |

Keep recordings, reference annotations, Logic projects, renders and model
weights outside the checkout. Use in-memory fixtures. Review the staged
file list and run tests locally for each issue. No hosted CI.
