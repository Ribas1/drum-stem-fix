"""Offline model of a capture job and a step-tempo MIDI handoff."""
from fractions import Fraction


class Capture:
    def __init__(self, origin, frames):
        if not isinstance(origin, int) or not isinstance(frames, int) or frames <= 0:
            raise ValueError("invalid range")
        self.origin = self.cursor = origin
        self.end = origin + frames
        self.active = True

    def cancel(self):
        self.active = False

    def accept(self, position, frames):
        """Return the buffer offset relative to the requested project range."""
        if (not self.active or not isinstance(position, int) or position != self.cursor
                or not isinstance(frames, int) or frames <= 0 or position + frames > self.end):
            self.cancel()
            raise ValueError("invalidate interrupted or misaligned capture")
        self.cursor += frames
        return position - self.origin

    def finish(self):
        valid = self.active and self.cursor == self.end
        self.cancel()
        if not valid:
            raise ValueError("discard incomplete take")
        return self.origin, self.end


def tick(frame, rate, tempo, ppq=960):
    """Frame relative to export start. Tempo pairs are (frame, microseconds/quarter)."""
    if (not isinstance(frame, int) or frame < 0 or rate not in (44100, 48000)
            or not isinstance(ppq, int) or not 1 <= ppq <= 32767
            or not tempo or tempo[0][0] != 0):
        raise ValueError("invalid clock")
    previous = -1
    for start, usec in tempo:
        if (not isinstance(start, int) or start <= previous or
                not isinstance(usec, int) or not 1 <= usec <= 0xffffff):
            raise ValueError("invalid tempo")
        previous = start
    elapsed = Fraction()
    for i, (start, usec) in enumerate(tempo):
        end = tempo[i + 1][0] if i + 1 < len(tempo) else frame
        elapsed += Fraction(max(0, min(frame, end) - start) * ppq * 1000000, rate * usec)
    return round(elapsed)
