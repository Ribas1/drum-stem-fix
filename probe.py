"""Read-only, bounded-memory PCM probe. Python 3.12+."""
import json
import math
import sys
import wave
from dataclasses import asdict, dataclass


@dataclass(frozen=True)
class Report:
    rate: int
    channels: int
    frames: int
    peak: float
    rms_dbfs: float | None
    first_nonzero: int | None


def inspect(source):
    with wave.open(source, "rb") as wav:
        channels, width, rate, count, _, _ = wav.getparams()
        if channels not in (1, 2) or width not in (2, 3):
            raise ValueError("expected mono or stereo PCM16/24")
        if rate not in (44100, 48000) or not count:
            raise ValueError("unsupported rate or empty stem")
        scale = 1 << (width * 8 - 1)
        total = peak = frame = 0
        first = None
        while frame < count:
            size = min(count - frame, 4096)
            block = wav.readframes(size)
            if len(block) != size * channels * width:
                raise ValueError("truncated stem")
            for pos in range(0, len(block), width):
                value = int.from_bytes(block[pos:pos + width], "little", signed=True)
                if value and first is None:
                    first = frame + pos // (channels * width)
                peak = max(peak, abs(value))
                total += value * value
            frame += size
        if wav.readframes(1):
            raise ValueError("partial PCM frame")
        power = total / (count * channels * scale * scale)
        return Report(rate, channels, count, peak / scale,
                      10 * math.log10(power) if power else None, first)


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit("usage: python3 probe.py STEM.wav")
    try:
        print(json.dumps(asdict(inspect(sys.argv[1]))))
    except (OSError, EOFError, wave.Error, ValueError):
        sys.exit("Unreadable or unsupported PCM stem")
