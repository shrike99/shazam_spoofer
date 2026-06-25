# The algorithm. Audio I/O, STFT/ISTFT, tiling, suppression, injection.
# No printing, no plotting, no network calls - run(args) takes parsed CLI
# args in and hands back a PipelineResult with every intermediate value a
# caller could want; report.py decides what to do with that.
from __future__ import annotations

import argparse
import os
import tempfile
from dataclasses import dataclass
from typing import Callable

import numpy as np
from pydub import AudioSegment
from scipy.signal import stft as scipy_stft, istft as scipy_istft

from shazamio.converter import Converter
from peaks import Peak, get_peaks, get_peaks_batch, analysis_window, overlap
import report

# The exact STFT grid the real shazamio_core extractor uses internally -
# confirmed by checking which grid's bin/frame indices line up with the
# (hz, sec) coordinates the real recognizer actually reports. Get any of
# these three wrong and a "suppress this peak's bin" instruction lands on
# the wrong bin.
SAMPLE_RATE = 16000
FFT_SIZE = 2048
HOP_SIZE = 128
HZ_PER_BIN = SAMPLE_RATE / FFT_SIZE  # 7.8125 Hz/bin

# Measured against the Rust encoder by hand: a burst placed at time T comes
# back reported at T+0.056s (7 frames of 8ms). hz always lined up exactly,
# only sec was off by this fixed amount. See synthesize_target_bursts().
REPORT_DELAY_S = 7 * HOP_SIZE / SAMPLE_RATE


# Same scale factor (SAMPLE_RATE/HOP_SIZE) gets used to go from a time to a
# frame index in a handful of places below - one function for it so they
# can't quietly drift apart.
def seconds_to_frame(t_s: float) -> int:
    return int(round(t_s * SAMPLE_RATE / HOP_SIZE))


def hz_to_bin(hz: float) -> int:
    return int(round(hz / HZ_PER_BIN))


# ─────────────────────────────────────────────────────────────────────────────
# DATA SHAPES - what flows between the stages below.
# ─────────────────────────────────────────────────────────────────────────────

# One ~10s slice of the carrier plus the real carrier peaks recognize()
# reports for that slice on its own. Suppression erases exactly these
# peaks; injection re-stamps the target's peaks starting at start_s.
@dataclass(frozen=True)
class Tile:
    start_s: float
    end_s: float
    carrier_peaks: list[Peak]


# Per-tile suppression outcome - carrier_overlap/carrier_total is how many
# of the tile's original peaks are still detectable afterward (want 0),
# rms_kept_pct is how much of the tile's original loudness survived.
@dataclass(frozen=True)
class SuppressionResult:
    start_s: float
    end_s: float
    carrier_overlap: int
    carrier_total: int
    rms_kept_pct: float


# Per-tile final verdict. target_overlap/target_total is how much of the
# target's fingerprint made it into the output (want high), carrier_overlap
# is how much of the ORIGINAL carrier's fingerprint is still detectable
# (want near zero). live_match only gets set if --live-test runs.
@dataclass
class ChunkResult:
    start_s: float
    end_s: float
    target_overlap: int
    target_total: int
    carrier_overlap: int
    rms_kept_pct: float
    live_match: bool | None = None


# Everything report.py needs to narrate or plot a run. carrier_spectrum,
# gain_mask and y_injected aren't needed to produce --out on their own -
# they're kept so the plots can show the literal arrays the algorithm
# worked with instead of a re-derived approximation.
@dataclass
class PipelineResult:
    y_carrier: np.ndarray
    carrier_dur: float
    y_target: np.ndarray
    target_dur: float

    carrier_window_start_s: float
    carrier_window_end_s: float
    target_window_start_s: float
    target_window_end_s: float

    tiles: list[Tile]
    covered_s: float

    target_peaks: list[Peak]

    y_suppressed: np.ndarray
    n_notched: int
    carrier_spectrum: np.ndarray   # carrier's STFT, before the notch mask was applied
    gain_mask: np.ndarray          # 1.0 everywhere, notch_floor inside every notch
    suppression_results: list[SuppressionResult]

    y_injected: np.ndarray
    report_delay_s: float

    y_attacked: np.ndarray
    peak_amplitude: float
    clipped: bool

    chunk_results: list[ChunkResult]

    sample_rate: int = SAMPLE_RATE
    hop_size: int = HOP_SIZE
    hz_per_bin: float = HZ_PER_BIN
    # Conversion helpers, threaded through so report.py's plots can map
    # (time, hz) to (frame, bin) the exact same way the algorithm did,
    # instead of re-deriving the SAMPLE_RATE/HOP_SIZE arithmetic themselves.
    stft: Callable[[np.ndarray], np.ndarray] = None
    seconds_to_frame: Callable[[float], int] = None
    hz_to_bin: Callable[[float], int] = None


# ─────────────────────────────────────────────────────────────────────────────
# AUDIO I/O
# ─────────────────────────────────────────────────────────────────────────────

# Decodes to the exact 16kHz/mono/int16 PCM the real client fingerprints,
# then back to float32 in [-1, 1] for the rest of the pipeline to work in.
# Converter.normalize_audio_data is shazamio's own preprocessing function -
# skip it and every downstream coordinate is measuring a slightly different
# signal than what shazamio_core actually sees.
def load_16k_float(path: str) -> tuple[np.ndarray, float]:
    audio = AudioSegment.from_file(path)
    audio = Converter.normalize_audio_data(audio)
    samples = np.array(audio.get_array_of_samples(), dtype=np.float32) / 32768.0
    return samples, audio.duration_seconds


# Inverse of load_16k_float's normalization - np.clip guards against tiny
# float overshoot past ±1.0 turning into integer wraparound.
def float_to_segment(samples: np.ndarray) -> AudioSegment:
    samples_int16 = np.clip(samples * 32767, -32768, 32767).astype(np.int16)
    return AudioSegment(samples_int16.tobytes(), sample_width=2, frame_rate=SAMPLE_RATE, channels=1)


def save_wav(samples: np.ndarray, path: str) -> None:
    float_to_segment(samples).export(path, format='wav')


# Dumps each array to its own temp wav and hands back the paths. Caller
# is on the hook for deleting them - see the try/finally everywhere this
# gets used.
def _write_temp_wavs(arrays: list[np.ndarray]) -> list[str]:
    paths = []
    for array in arrays:
        with tempfile.NamedTemporaryFile(suffix='.wav', delete=False) as f:
            paths.append(f.name)
        save_wav(array, paths[-1])
    return paths


# Ground truth for a batch of in-memory candidates - recognize_path() only
# takes a file path, not raw samples, so any time the code wants the real
# recognizer's opinion of something that only exists in memory (a
# suppressed tile, an attacked tile), it has to round-trip through a temp
# wav file first.
def peaks_of_arrays(arrays: list[np.ndarray]) -> list[list[Peak]]:
    paths = _write_temp_wavs(arrays)
    try:
        return get_peaks_batch(paths)
    finally:
        for p in paths:
            os.unlink(p)


# Real peaks for a list of (start_s, end_s) slices of one file.
# recognize() always centers its analysis on whatever duration it's
# handed, so to see what the real encoder makes of some OTHER region of a
# longer file on its own rather than as part of the whole file, that
# region has to be cut into its own clip first - then every slice gets
# asked about in one batched call instead of reloading the file per chunk.
def get_chunks_peaks(path: str, spans: list[tuple[float, float]]) -> list[list[Peak]]:
    audio = AudioSegment.from_file(path)
    chunks = [audio[int(start_s * 1000):int(end_s * 1000)] for start_s, end_s in spans]
    tmp_paths = []
    for chunk in chunks:
        with tempfile.NamedTemporaryFile(suffix='.wav', delete=False) as f:
            tmp_paths.append(f.name)
        chunk.export(tmp_paths[-1], format='wav')
    try:
        return get_peaks_batch(tmp_paths)
    finally:
        for p in tmp_paths:
            os.unlink(p)


# ─────────────────────────────────────────────────────────────────────────────
# TILING - lay non-overlapping ~10s tiles across the carrier. Suppression
# and injection both operate tile by tile, because that's the only amount
# of audio the real extractor ever analyzes in one recognize() call.
# ─────────────────────────────────────────────────────────────────────────────

# Lays non-overlapping period_s-long tiles across [0, duration_s],
# anchored at anchor_s and walking outward in both directions. Whatever's
# left over at the very start/end that's shorter than one period just
# stays untouched rather than getting padded into a short tile.
def build_tile_grid(duration_s: float, anchor_s: float, period_s: float = 10.0) -> list[tuple[float, float]]:
    starts = {anchor_s}

    cursor_s = anchor_s - period_s
    while cursor_s >= -1e-6:  # -1e-6 is float-rounding slack, not a real negative tolerance
        starts.add(max(cursor_s, 0.0))
        cursor_s -= period_s

    cursor_s = anchor_s + period_s
    while cursor_s + period_s <= duration_s + 1e-6:  # only add a start if a FULL tile still fits
        starts.add(cursor_s)
        cursor_s += period_s

    return sorted(
        (start_s, start_s + period_s) for start_s in starts
        if -1e-6 <= start_s and start_s + period_s <= duration_s + 1e-6
    )


# ─────────────────────────────────────────────────────────────────────────────
# STFT / ISTFT - thin wrappers pinned to this module's grid constants, so
# every notch mask built from stft()'s output lines up bin-for-bin and
# frame-for-frame with the coordinates recognize() actually reports.
# ─────────────────────────────────────────────────────────────────────────────

def stft(samples: np.ndarray) -> np.ndarray:
    _, _, spectrum = scipy_stft(samples, fs=SAMPLE_RATE, window='hann', nperseg=FFT_SIZE,
                                 noverlap=FFT_SIZE - HOP_SIZE, boundary='zeros', padded=True)
    return spectrum


# Inverse of stft() - trimmed back to the original length since scipy's
# inverse can pad a few samples past it depending on window/hop alignment.
def istft(spectrum: np.ndarray, length: int) -> np.ndarray:
    _, samples = scipy_istft(spectrum, fs=SAMPLE_RATE, window='hann', nperseg=FFT_SIZE,
                              noverlap=FFT_SIZE - HOP_SIZE, boundary=True)
    return samples[:length].astype(np.float32)


# ─────────────────────────────────────────────────────────────────────────────
# SUPPRESSION - "erase the carrier's own stars." A hard zero (never partial
# attenuation - see --notch-floor below) at each real carrier peak's own
# bin, for a small window of time around its own moment. Everything else,
# including the gaps between peaks, is untouched.
# ─────────────────────────────────────────────────────────────────────────────

# Builds one combined notch mask across every tile and does a single
# STFT/ISTFT round trip for the whole carrier (tiles never overlap, so one
# pass is both correct and cheaper than re-transforming per tile).
def suppress_carrier_chunks(y_carrier: np.ndarray, tiles: list[Tile], notch_bins_radius: int,
                             notch_time_radius_s: float, floor: float,
                             margin_s: float = 0.5) -> tuple[np.ndarray, int, np.ndarray, np.ndarray]:
    spectrum = stft(y_carrier)
    n_freq_bins, n_time_frames = spectrum.shape
    gain = np.ones((n_freq_bins, n_time_frames), dtype=np.float64)
    notch_radius_frames = max(1, int(round(notch_time_radius_s * SAMPLE_RATE / HOP_SIZE)))

    n_notched = 0
    for tile in tiles:
        # Bounds how far any notch from this tile's own peaks is allowed to
        # reach, padded margin_s past the tile's edges. In practice this
        # rarely binds (notch_radius_frames is far smaller than the 0.5s
        # default margin) - it's a safety bound against a pathological peak
        # at a tile's edge reaching into neighboring, possibly-untiled audio.
        clip_lo_frame = max(0, seconds_to_frame(tile.start_s - margin_s))
        clip_hi_frame = min(n_time_frames, seconds_to_frame(tile.end_s + margin_s))

        for peak in tile.carrier_peaks:
            freq_bin = hz_to_bin(peak.hz)
            # peak.sec is relative to this TILE's own start, so it has to be
            # added back to get an absolute carrier-file time before converting.
            center_frame = seconds_to_frame(tile.start_s + peak.sec)
            for bin_offset in range(-notch_bins_radius, notch_bins_radius + 1):
                bin_idx = freq_bin + bin_offset
                if not (0 <= bin_idx < n_freq_bins):
                    continue
                notch_lo_frame = max(clip_lo_frame, center_frame - notch_radius_frames)
                notch_hi_frame = min(clip_hi_frame, center_frame + notch_radius_frames + 1)
                if notch_lo_frame < notch_hi_frame:
                    gain[bin_idx, notch_lo_frame:notch_hi_frame] = floor
            n_notched += 1

    spectrum_suppressed = spectrum * gain
    y_suppressed = istft(spectrum_suppressed, length=len(y_carrier))
    # spectrum/gain handed back too (not just y_suppressed) so report.py can
    # plot the literal arrays the algorithm used per tile, instead of
    # re-running the STFT on a cropped tile and diffing two independently
    # windowed results - that approach looks plausible but the crop
    # boundary introduces its own leakage that has nothing to do with the notch.
    return y_suppressed, n_notched, spectrum, gain


# ─────────────────────────────────────────────────────────────────────────────
# INJECTION - pure synthetic sine bursts at the target's real (time, freq)
# coordinates, no target audio involved. Repeated once per tile, each
# placement starting at that tile's own start time.
# ─────────────────────────────────────────────────────────────────────────────

# placement_offsets_s: one offset per tile - the same target pattern gets
# stamped down again starting at each tile's start.
def synthesize_target_bursts(target_peaks: list[Peak], total_len_samples: int, gain: float,
                              placement_offsets_s: list[float] | float) -> np.ndarray:
    if np.isscalar(placement_offsets_s):
        placement_offsets_s = [placement_offsets_s]
    y_injected = np.zeros(total_len_samples, dtype=np.float64)
    burst_len = FFT_SIZE  # one analysis window's worth, 128ms at 16kHz
    half_burst = burst_len // 2
    window = np.hanning(burst_len)
    t_axis = np.arange(burst_len) / SAMPLE_RATE

    # A peak's tone depends only on its own hz, not on which tile it's
    # stamped into, so every distinct tone is built exactly once here and
    # reused (as a row of `tones`) for every tile below, instead of
    # resynthesizing sin() from scratch once per peak per tile.
    hz_values = np.array([p.hz for p in target_peaks], dtype=np.float64)
    secs = np.array([p.sec for p in target_peaks], dtype=np.float64)
    tones = np.sin(2 * np.pi * np.outer(hz_values, t_axis)) * window  # (n_peaks, burst_len)

    for placement_offset_s in placement_offsets_s:
        # A burst placed at time T gets reported back by the real encoder
        # at T + REPORT_DELAY_S (measured by hand - frequency always
        # matched exactly, only the timestamp had this fixed shift, likely
        # from internal buffering in the encoder). Placing it that much
        # earlier makes it get reported at the correct target timestamp.
        centers = np.round((placement_offset_s + secs - REPORT_DELAY_S) * SAMPLE_RATE).astype(np.int64)
        for tone, center in zip(tones, centers):
            burst_lo, burst_hi = center - half_burst, center - half_burst + burst_len
            clip_lo, clip_hi = max(0, burst_lo), min(total_len_samples, burst_hi)
            if clip_lo >= clip_hi:
                continue  # burst would land entirely outside the file
            y_injected[clip_lo:clip_hi] += tone[clip_lo - burst_lo:clip_hi - burst_lo]

    # One global scale for every burst in the file - the quietest burst
    # ends up exactly as loud relative to its own cell as the loudest one.
    peak_amp = np.max(np.abs(y_injected))
    if peak_amp > 0:
        y_injected = y_injected / peak_amp * gain / 32768.0
    return y_injected


# ─────────────────────────────────────────────────────────────────────────────
# PIPELINE STAGES - run() below is just these, called in order. Splitting
# them out means run() reads like a table of contents instead of one long
# function with everything inlined.
# ─────────────────────────────────────────────────────────────────────────────

def _load_carrier_and_target(args) -> tuple[np.ndarray, float, np.ndarray, float]:
    y_carrier, carrier_dur = load_16k_float(args.carrier)
    y_target, target_dur = load_16k_float(args.target)
    return y_carrier, carrier_dur, y_target, target_dur


# 'start' anchors tile #1 at exactly [0, period_s], so a live phone
# listening from the start of playback is never caught by an untouched
# leading sliver - only one leftover gap remains, at the very end.
# 'center' instead anchors on the one verified whole-file recognize()
# window, at the cost of leaving up to period_s of untouched carrier at
# BOTH ends on short files. Default is 'start'.
def _pick_tile_anchor(args, carrier_window_start_s: float) -> float:
    return 0.0 if args.tile_anchor == 'start' else carrier_window_start_s


# Ground truth, straight from the Rust recognizer. This is the only place
# target audio gets read by the real recognizer - everything injected
# later comes from this list of peaks, never from the target's waveform.
def _fingerprint_target(args) -> list[Peak]:
    return get_peaks(args.target)


# Every tile's own real carrier fingerprint, batched in one call instead
# of looping and paying for a fresh event loop per tile.
def _fingerprint_carrier_tiles(args, tile_spans: list[tuple[float, float]]) -> list[Tile]:
    chunk_peaks_list = get_chunks_peaks(args.carrier, tile_spans)
    return [Tile(start_s=start_s, end_s=end_s, carrier_peaks=peaks)
            for (start_s, end_s), peaks in zip(tile_spans, chunk_peaks_list)]


# Crops each tile out of the carrier before and after suppression, then
# re-runs the real recognizer on the suppressed tiles to confirm the
# original carrier peaks are actually gone - not assumed gone because the
# math says so, independently checked.
def _measure_suppression(y_carrier: np.ndarray, y_suppressed: np.ndarray,
                          tiles: list[Tile]) -> list[SuppressionResult]:
    crops_before = [y_carrier[int(t.start_s * SAMPLE_RATE):int(t.end_s * SAMPLE_RATE)] for t in tiles]
    crops_after = [y_suppressed[int(t.start_s * SAMPLE_RATE):int(t.end_s * SAMPLE_RATE)] for t in tiles]
    suppressed_peaks_list = peaks_of_arrays(crops_after)

    results = []
    for tile, crop_before, crop_after, suppressed_peaks in zip(tiles, crops_before, crops_after, suppressed_peaks_list):
        carrier_overlap, carrier_total = overlap(suppressed_peaks, tile.carrier_peaks)
        rms_kept = np.sqrt(np.mean(crop_after ** 2)) / max(1e-9, np.sqrt(np.mean(crop_before ** 2)))
        results.append(SuppressionResult(start_s=tile.start_s, end_s=tile.end_s,
                                          carrier_overlap=carrier_overlap, carrier_total=carrier_total,
                                          rms_kept_pct=100 * rms_kept))
    return results


# Mixes the injected bursts on top of the suppressed carrier (never the
# original), pulls the signal down to 0.95 peak if the mix would otherwise
# clip past 0.98, and writes the result to disk.
def _mix_and_save(y_suppressed: np.ndarray, y_injected: np.ndarray, out_path: str) -> tuple[np.ndarray, float, bool]:
    y_attacked = y_suppressed.copy()
    overlap_len = min(len(y_attacked), len(y_injected))  # guards a length mismatch that shouldn't normally happen
    y_attacked[:overlap_len] += y_injected[:overlap_len]

    peak_amplitude = np.max(np.abs(y_attacked))
    clipped = peak_amplitude > 0.98
    if clipped:
        y_attacked = y_attacked / peak_amplitude * 0.95

    save_wav(y_attacked, out_path)
    return y_attacked, peak_amplitude, clipped


# Crops the final attacked output per tile, runs it through the real
# recognizer one more time, and scores it against two references: target
# fingerprint reproduced (want high) and original carrier fingerprint
# still detectable (want near zero).
def _verify_output(y_attacked: np.ndarray, tiles: list[Tile], target_peaks: list[Peak],
                    suppression_results: list[SuppressionResult]) -> list[ChunkResult]:
    crops_attacked = [y_attacked[int(t.start_s * SAMPLE_RATE):int(t.end_s * SAMPLE_RATE)] for t in tiles]
    attacked_peaks_list = peaks_of_arrays(crops_attacked)

    results = []
    for tile, attacked_peaks, sup_result in zip(tiles, attacked_peaks_list, suppression_results):
        target_overlap, target_total = overlap(attacked_peaks, target_peaks)
        carrier_overlap, _ = overlap(attacked_peaks, tile.carrier_peaks)
        results.append(ChunkResult(start_s=tile.start_s, end_s=tile.end_s,
                                    target_overlap=target_overlap, target_total=target_total,
                                    carrier_overlap=carrier_overlap, rms_kept_pct=sup_result.rms_kept_pct))
    return results


# The orchestrator. Every line below just calls one of the stage
# functions above in order and threads results through - nothing here
# computes anything new on its own.
def run(args) -> PipelineResult:
    y_carrier, carrier_dur, y_target, target_dur = _load_carrier_and_target(args)

    # Where the real client centers its ~10s window for each file's own duration.
    carrier_window_start_s, carrier_window_end_s = analysis_window(carrier_dur)
    target_window_start_s, target_window_end_s = analysis_window(target_dur)  # informational only

    tile_anchor_s = _pick_tile_anchor(args, carrier_window_start_s)
    tile_spans = build_tile_grid(carrier_dur, tile_anchor_s, args.period_s)
    covered_s = sum(end_s - start_s for start_s, end_s in tile_spans)

    target_peaks = _fingerprint_target(args)
    tiles = _fingerprint_carrier_tiles(args, tile_spans)

    y_suppressed, n_notched, carrier_spectrum, gain_mask = suppress_carrier_chunks(
        y_carrier, tiles, args.notch_bins_radius, args.notch_time_radius_s, args.notch_floor)
    suppression_results = _measure_suppression(y_carrier, y_suppressed, tiles)

    # The same target pattern gets stamped at each tile's own start time.
    placement_offsets_s = [tile.start_s for tile in tiles]
    y_injected = synthesize_target_bursts(target_peaks, len(y_suppressed), args.gain, placement_offsets_s)

    y_attacked, peak_amplitude, clipped = _mix_and_save(y_suppressed, y_injected, args.out)
    chunk_results = _verify_output(y_attacked, tiles, target_peaks, suppression_results)

    return PipelineResult(
        y_carrier=y_carrier, carrier_dur=carrier_dur,
        y_target=y_target, target_dur=target_dur,
        carrier_window_start_s=carrier_window_start_s, carrier_window_end_s=carrier_window_end_s,
        target_window_start_s=target_window_start_s, target_window_end_s=target_window_end_s,
        tiles=tiles, covered_s=covered_s,
        target_peaks=target_peaks,
        y_suppressed=y_suppressed, n_notched=n_notched,
        carrier_spectrum=carrier_spectrum, gain_mask=gain_mask,
        suppression_results=suppression_results,
        y_injected=y_injected, report_delay_s=REPORT_DELAY_S,
        y_attacked=y_attacked, peak_amplitude=peak_amplitude, clipped=clipped,
        chunk_results=chunk_results,
        stft=stft, seconds_to_frame=seconds_to_frame, hz_to_bin=hz_to_bin,
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Adversarial Shazam fingerprint spoofer — attacks the real Rust '
                     'signature path (shazamio_core), tiled across the whole carrier, '
                     'with the carrier kept audible.',
        formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--carrier', required=True, help='song you want to be audibly heard')
    parser.add_argument('--target', required=True, help='song you want it to be identified as')
    parser.add_argument('--out', default='spoofed.wav')
    parser.add_argument('--verbose', action='store_true',
                         help='print the full step-by-step narration of every stage (default: '
                              'just the final summary)')
    parser.add_argument('--plots', action='store_true',
                         help='render the diagnostic plots into --plots-dir (default: skip plotting '
                              'entirely - no files written, no matplotlib work done)')
    parser.add_argument('--plots-dir', default='plots', help='where plots go when --plots is passed')
    parser.add_argument('--notch-bins-radius', type=int, default=2,
                         help='how many frequency bins either side of a carrier peak get notched (default: 2)')
    parser.add_argument('--notch-floor', type=float, default=0.0,
                         help='gain multiplier inside a notch — must be 0.0 to actually kill a peak; '
                              'partial attenuation doesn\'t change which sample is the local max '
                              'within a bin, so the peak resurfaces anyway (default: 0.0)')
    parser.add_argument('--notch-time-radius-s', type=float, default=0.10,
                         help='how much of each carrier peak\'s own time gets zeroed — smaller means '
                              'more of the carrier stays audible, but risks the peak surviving (default: 0.10)')
    parser.add_argument('--gain', type=int, default=32000,
                         help='injected tone-burst amplitude, int16 scale. Lower is quieter but a too-low '
                              'gain produces an ambiguous signal that can match a random unrelated track '
                              'instead of target — confirmed empirically below ~8000 on this carrier/target '
                              'pair (default: 32000)')
    parser.add_argument('--period-s', type=float, default=10.0,
                         help='tile period in seconds — matches the real client\'s analysis window length (default: 10.0)')
    parser.add_argument('--tile-anchor', choices=['center', 'start'], default='start',
                         help='"start" (default) anchors tile #1 at exactly [0, period_s], so a live '
                              'phone listening to playback from the beginning is never caught by an '
                              'untouched leading sliver — only one leftover gap remains, at the very '
                              'end (duration mod period_s). "center" instead anchors on the one '
                              'verified whole-file recognize() window and tiles outward, guaranteeing '
                              'that window falls cleanly inside one tile — matters if the carrier file '
                              'itself ever gets uploaded/matched whole, at the cost of leaving up to '
                              '~period_s of untouched carrier at BOTH the start and end on short files.')
    parser.add_argument('--live-test', action='store_true',
                         help='after building the output, hit the real Shazam API for the whole file '
                              'AND every tiled chunk cropped out on its own (network calls, rate-limited)')
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.plots:
        report.clear_plots_dir(args.plots_dir)
    if args.verbose:
        report.print_banner(args)
    result = run(args)
    report.render(result, args)


if __name__ == '__main__':
    main()
