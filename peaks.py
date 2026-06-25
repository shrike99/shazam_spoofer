"""
peaks.py
--------
This is the ground truth module. It goes straight at the code path
shazamio's recognize() actually calls - the compiled Rust extension
(shazamio_core) - instead of the pure-Python reimplementation that lives
in shazamio/algorithm.py.

That distinction turned out to matter more than expected:
  - algorithm.py has a dead branch (`elif 5500 < hz <= 5500`, which can
    never fire) so it never reports anything in the 3500-5500Hz band -
    something like 38% of a typical track's peaks. The Rust version
    reports that band all the time. The first pass at this project got
    "100%" fingerprint reproduction against algorithm.py and then zero
    live matches, which is how this bug got found.
  - The real client doesn't read from the start of a file. It centers a
    fixed ~10s window in the middle of whatever duration it's given.
    Found this by muting chunks of a test file and watching which mutes
    actually wiped the resulting signature. analysis_window() below just
    encodes that.

recognize() never uploads raw audio anywhere - it builds a signature
locally first and only that blob goes to Shazam's servers. This module
grabs that exact blob (through the same Recognizer class recognize()
itself uses) and decodes it with shazamio's own parser, so everything
reported here is bit for bit what would actually go out over the wire.
"""
from __future__ import annotations

import asyncio
import base64
from dataclasses import dataclass

import shazamio_core
from shazamio.signature import DecodedMessage, FrequencyBand

SEGMENT_DURATION_S = 10.0  # shazamio_core.Recognizer's window length

# Two recognize() calls on near-identical audio won't report bit-identical
# floats back - a peak might come back at 440.1Hz one time and 440.3Hz the
# next. These are the buckets peak_keys() snaps into so jitter like that
# still counts as "the same peak": 2 bins wide in frequency, 50ms in time.
DEFAULT_HZ_TOLERANCE = 2 * (16000 / 2048)
DEFAULT_TIME_TOLERANCE_S = 0.05


@dataclass(frozen=True)
class Peak:
    """One (time, frequency) coordinate from a real signature."""
    band: FrequencyBand  # which of the 5 frequency bands it landed in
    sec: float           # relative to the start of the analyzed window, not file time
    hz: float             # quantized to the STFT's bin width (7.8125Hz at this FFT size)
    mag: float            # the encoder's own loudness measure, unused for placement


# Real client centers a fixed window in the middle of the file rather
# than starting from 0 - this just gives you the [start, end] of it.
def analysis_window(duration_s: float, segment_s: float = SEGMENT_DURATION_S) -> tuple[float, float]:
    start = max(0.0, duration_s / 2.0 - segment_s / 2.0)  # clamp so short files don't get a negative start
    return start, start + segment_s


# Pulls the base64 blob out of a recognize_path() result and turns it
# into the list of Peaks everything downstream expects.
def _decode_signature(sig) -> list[Peak]:
    raw = base64.b64decode(sig.signature.uri.split(',', 1)[1])  # strip the data-URI prefix, decode the rest
    msg = DecodedMessage.decode_from_binary(raw)  # parse the binary signature format
    return [
        Peak(band=band, sec=p.get_seconds(), hz=p.get_frequency_hz(), mag=p.peak_magnitude)
        for band, plist in msg.frequency_band_to_sound_peaks.items()  # peaks come grouped by band
        for p in plist
    ]


async def get_peaks_async(path: str, segment_duration_seconds: float | None = None) -> list[Peak]:
    options = None
    if segment_duration_seconds is not None:
        # only override the window length if the caller actually asked to - otherwise let the Rust side use its own default
        options = shazamio_core.SearchParams(segment_duration_seconds=segment_duration_seconds)
    rec = shazamio_core.Recognizer()  # the real fingerprinting engine
    sig = await rec.recognize_path(value=path, options=options)  # build the signature for this file, no network call
    return _decode_signature(sig)


def get_peaks(path: str, **kwargs) -> list[Peak]:
    return asyncio.run(get_peaks_async(path, **kwargs))  # sync wrapper for callers that aren't async


# Same thing as get_peaks_async but for a whole list of files at once,
# fired concurrently instead of one after another. Calling this five
# times in a row to look at five carrier chunks means five separate
# event loop spin-ups and five recognize_path() calls that just sit
# there waiting on each other for no reason - gather() lets the Rust side
# actually overlap that work.
async def get_peaks_batch_async(paths: list[str], segment_duration_seconds: float | None = None) -> list[list[Peak]]:
    options = None
    if segment_duration_seconds is not None:
        options = shazamio_core.SearchParams(segment_duration_seconds=segment_duration_seconds)

    async def _one(path: str) -> list[Peak]:
        rec = shazamio_core.Recognizer()  # one per task, didn't want to bet on Recognizer being safe to share
        sig = await rec.recognize_path(value=path, options=options)
        return _decode_signature(sig)

    return await asyncio.gather(*(_one(p) for p in paths))  # run every file's recognize_path() concurrently


def get_peaks_batch(paths: list[str], **kwargs) -> list[list[Peak]]:
    if not paths:
        return []  # asyncio.run on an empty gather() is just wasted overhead
    return asyncio.run(get_peaks_batch_async(paths, **kwargs))


def peak_keys(peaks: list[Peak], hz_tol: float = DEFAULT_HZ_TOLERANCE,
              time_tol: float = DEFAULT_TIME_TOLERANCE_S) -> set[tuple]:
    # round each peak's (hz, sec) into a tolerance bucket so near-identical peaks compare equal
    return {(p.band, round(p.hz / hz_tol), round(p.sec / time_tol)) for p in peaks}


def overlap(a_peaks: list[Peak], ref_peaks: list[Peak], **tol_kwargs) -> tuple[int, int]:
    a_keys = peak_keys(a_peaks, **tol_kwargs)
    r_keys = peak_keys(ref_peaks, **tol_kwargs)
    if not a_keys:
        return 0, 0  # avoid reporting 0/0 as if it were a perfect match
    return len(a_keys & r_keys), len(a_keys)  # (how many of a's peaks are also in ref, total peaks in a)


if __name__ == '__main__':
    import sys  # for the CLI arg
    from collections import Counter  # to tally peaks per band
    from pydub import AudioSegment  # just to read duration here, no decoding needed beyond that

    path = sys.argv[1]  # file to inspect, passed on the command line
    dur = AudioSegment.from_file(path).duration_seconds
    w0, w1 = analysis_window(dur)  # where the real client would center its window for this file
    peaks = get_peaks(path)  # the actual real fingerprint peaks
    print(f"{path}: duration {dur:.2f}s, real client analyzes [{w0:.2f}s, {w1:.2f}s]")
    print(f"  {len(peaks)} peaks")
    for band, n in sorted(Counter(p.band for p in peaks).items(), key=lambda x: str(x[0])):
        print(f"    {band}: {n}")  # per-band breakdown, e.g. to sanity-check the 3500-5500Hz band isn't empty
