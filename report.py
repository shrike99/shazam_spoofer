"""
report.py
---------
Everything that isn't the algorithm: console narration, the plots, the
optional live-API check. spoof.py never prints or touches the network, it
just computes - this module takes the PipelineResult spoof.run() hands
back and turns it into something a person can actually look at.
"""
from __future__ import annotations

import dataclasses
import os
import tempfile
import time
from collections import Counter
from contextlib import contextmanager
from typing import TYPE_CHECKING

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.colors import LinearSegmentedColormap

from peaks import Peak

# spoof.py imports this module at load time (main() calls report.render()),
# so importing its classes back here for real would be a circular import.
# They're only ever used as type hints, which `from __future__ import
# annotations` turns into strings - TYPE_CHECKING keeps that import
# invisible at runtime and visible to type checkers/IDEs.
if TYPE_CHECKING:
    from spoof import PipelineResult, Tile, ChunkResult

# ─────────────────────────────────────────────────────────────────────────────
# COLOUR SCHEME
# ─────────────────────────────────────────────────────────────────────────────

BG      = '#0a0a0a'
PANEL   = '#0f0f10'
BORDER  = '#1a1a1c'
RED     = '#e05d5d'
BLUE    = '#82aaff'
GREEN   = '#c3e88d'
GOLD    = '#ffcb6b'
TEXT    = '#ededed'
SUBTEXT = '#787878'
MONO    = 'monospace'

SPEC_CMAP = LinearSegmentedColormap.from_list(
    'shazam_dark',
    [BG, '#0d1b2a', '#1b2a4a', '#2d4a8a', '#5b3fa0', RED, GOLD, '#ffffff'],
    N=512
)

# These thresholds aren't made up - ~65-80% target overlap with <1% carrier
# overlap at gain=32000 was what actually produced solid live matches on
# every chunk when this was tested against the real API.
GOOD_TARGET_PCT = 50.0
GOOD_CARRIER_PCT = 5.0


# ─────────────────────────────────────────────────────────────────────────────
# VERBOSE LOGGER
# ─────────────────────────────────────────────────────────────────────────────

class Logger:
    RESET  = '\033[0m'
    BOLD   = '\033[1m'
    RED    = '\033[91m'
    GREEN  = '\033[92m'
    YELLOW = '\033[93m'
    BLUE   = '\033[94m'
    CYAN   = '\033[96m'
    GREY   = '\033[90m'

    def __init__(self):
        self._t0 = time.time()
        self.enabled = True  # render() sets this from --verbose; summary/live-test force it on regardless

    def _ts(self):
        return f"{self.GREY}[{time.time()-self._t0:6.1f}s]{self.RESET}"

    def section(self, title):
        if not self.enabled:
            return
        sep = '─' * 70
        print(f"\n{self.BOLD}{self.CYAN}{sep}{self.RESET}")
        print(f"{self.BOLD}{self.CYAN}  {title}{self.RESET}")
        print(f"{self.BOLD}{self.CYAN}{sep}{self.RESET}")

    def info(self, msg, indent=0):
        if not self.enabled:
            return
        print(f"{self._ts()}  {'  '*indent}{msg}")

    def stat(self, label, value, unit='', indent=1):
        if not self.enabled:
            return
        print(f"{self._ts()}  {'  '*indent}{self.GREY}{label:<40}{self.RESET}"
              f"{self.BOLD}{value}{self.RESET} {self.GREY}{unit}{self.RESET}")

    def ok(self, msg, indent=1):
        if not self.enabled:
            return
        print(f"{self._ts()}  {'  '*indent}{self.GREEN}✓{self.RESET}  {msg}")

    def warn(self, msg, indent=1):
        if not self.enabled:
            return
        print(f"{self._ts()}  {'  '*indent}{self.YELLOW}⚠{self.RESET}  {msg}")

    def fail(self, msg, indent=1):
        if not self.enabled:
            return
        print(f"{self._ts()}  {'  '*indent}{self.RED}✗{self.RESET}  {msg}")

    def progress(self, current, total, label='', width=40):
        if not self.enabled:
            return
        frac   = current / max(total, 1)
        filled = int(frac * width)
        bar    = '█' * filled + '░' * (width - filled)
        print(f"\r{self._ts()}  {self.GREY}{label:<28}{self.RESET}"
              f"  [{self.BLUE}{bar}{self.RESET}]  {frac*100:5.1f}%  ({current}/{total})",
              end='', flush=True)
        if current >= total:
            print()


log = Logger()


@contextmanager
def _force_log():
    """Summary and live-test output matter even without --verbose - both are
    either the whole point of running the tool or an explicit, expensive
    opt-in (network calls), so they shouldn't be silenced by the default
    quiet mode."""
    prev = log.enabled
    log.enabled = True
    try:
        yield
    finally:
        log.enabled = prev


# ─────────────────────────────────────────────────────────────────────────────
# MISC NARRATION HELPERS
# ─────────────────────────────────────────────────────────────────────────────

def band_breakdown(peaks: list[Peak]) -> str:
    c = Counter(p.band for p in peaks)
    return ', '.join(f"{str(b).split('.')[-1]}={n}" for b, n in sorted(c.items(), key=lambda x: str(x[0])))


def live_recognize(path: str) -> tuple[int, str | None, str | None]:
    """Hits the real Shazam API via shazamio. Only ever called when
    --live-test is passed - spoof.py itself never touches the network."""
    import asyncio
    from shazamio import Shazam

    async def _run():
        shazam = Shazam()
        return await shazam.recognize(path)

    out = asyncio.run(_run())
    track = out.get('track', {})
    return len(out.get('matches', [])), track.get('title'), track.get('subtitle')


def print_banner(args) -> None:
    print(f"""
{Logger.BOLD}{Logger.CYAN}
╔══════════════════════════════════════════════════════════════════════╗
║     ADVERSARIAL SHAZAM FINGERPRINT SPOOFER  v6 — REAL SIGNATURE      ║
║   Rust shazamio_core ground truth · tiled · carrier stays audible    ║
╚══════════════════════════════════════════════════════════════════════╝
{Logger.RESET}
  Carrier               :  {args.carrier}
  Target                :  {args.target}
  Output                :  {args.out}
  Plots                 :  {args.plots_dir}/
  Notch bins radius     :  {args.notch_bins_radius}
  Notch time radius     :  {args.notch_time_radius_s}s
  Notch floor           :  {args.notch_floor}
  Injection gain        :  {args.gain}
  Tile period           :  {args.period_s}s
  Tile anchor           :  {args.tile_anchor}
  Live API test         :  {'YES' if args.live_test else 'no (pass --live-test to enable)'}
""")


def clear_plots_dir(plots_dir: str) -> None:
    if os.path.isdir(plots_dir):
        for f in os.listdir(plots_dir):
            if f.endswith('.png'):
                os.unlink(os.path.join(plots_dir, f))
    os.makedirs(plots_dir, exist_ok=True)


# ─────────────────────────────────────────────────────────────────────────────
# RENDER - walks through everything spoof.run() computed and narrates/plots
# it. This is also the one place that decides what counts as "good"
# (GOOD_TARGET_PCT / GOOD_CARRIER_PCT) and the only place that might call
# out to the live API.
# ─────────────────────────────────────────────────────────────────────────────

def render(result: PipelineResult, args) -> None:
    r = result
    log.enabled = args.verbose

    if args.plots:
        plot_00_pipeline_overview(r, args)

    log.section("STEP 1 — Loading carrier & target at the real 16kHz / mono / s16 grid")
    log.stat("Carrier file", args.carrier)
    log.stat("Carrier duration", f"{r.carrier_dur:.2f}", "s")
    log.stat("Carrier samples", f"{len(r.y_carrier):,}")
    log.stat("Target file", args.target)
    log.stat("Target duration", f"{r.target_dur:.2f}", "s")
    log.stat("Target samples", f"{len(r.y_target):,}")
    log.ok("Audio loaded and normalized (16kHz mono s16 — Converter.normalize_audio_data)")

    log.section("STEP 2 — Locating the real client's analysis window")
    log.info("recognize() doesn't analyze from the start of a file — it centers a fixed")
    log.info("~10s window in the middle (confirmed empirically by muting sections and")
    log.info("watching which mutes erase the resulting signature).")
    log.stat("Carrier analysis window", f"[{r.carrier_window_start_s:.3f}s, {r.carrier_window_end_s:.3f}s]")
    log.stat("Target analysis window", f"[{r.target_window_start_s:.3f}s, {r.target_window_end_s:.3f}s]")

    log.section("STEP 3 — Building the tile grid across the whole carrier")
    for i, tile in enumerate(r.tiles):
        log.stat(f"Chunk {i}", f"[{tile.start_s:.3f}s, {tile.end_s:.3f}s]")
    log.stat("Chunks", f"{len(r.tiles)}")
    log.stat("Coverage", f"{r.covered_s:.1f}s / {r.carrier_dur:.1f}s", f"({100*r.covered_s/r.carrier_dur:.1f}%)")
    uncovered = r.carrier_dur - r.covered_s
    if uncovered > 0.01:
        log.warn(f"{uncovered:.1f}s of the carrier ({100*uncovered/r.carrier_dur:.1f}%) is outside "
                 f"the tile grid and stays completely untouched (plain original carrier)")
    else:
        log.ok("Entire carrier covered by the tile grid")

    if args.plots:
        plot_01_timeline(r.carrier_dur, r.tiles, r.target_dur, r.target_window_start_s,
                          r.target_window_end_s, args.plots_dir)

    log.section("STEP 4 — Target's REAL fingerprint (Rust shazamio_core, no network)")
    log.stat("Target real peaks", f"{len(r.target_peaks):,}")
    log.stat("By band", band_breakdown(r.target_peaks))
    log.ok("This is exactly the binary signature recognize() would send to Shazam's servers "
           "for target.mp3 — ground truth, not a simulation")

    if args.plots:
        y_target_window = r.y_target[int(r.target_window_start_s * r.sample_rate):
                                      int(r.target_window_end_s * r.sample_rate)]
        plot_02_target_fingerprint(y_target_window, r.target_peaks, r.sample_rate, r.hop_size,
                                    args.plots_dir, r.stft)

    log.section("STEP 5 — Each tiled chunk's own REAL carrier fingerprint")
    for i, tile in enumerate(r.tiles):
        log.stat(f"Chunk {i} [{tile.start_s:.2f}s,{tile.end_s:.2f}s] peaks", f"{len(tile.carrier_peaks):,}")
        log.stat(f"Chunk {i} by band", band_breakdown(tile.carrier_peaks), indent=2)

    if args.plots:
        plot_03_carrier_fingerprints(r.y_carrier, r.tiles, r.sample_rate, r.hop_size, args.plots_dir, r.stft)

    log.section("STEP 6 — Suppressing every chunk's carrier peaks (localized notch)")
    log.info("Notch is a full zero (not attenuation) at each peak's own bin, but only for")
    log.info(f"+/-{args.notch_time_radius_s}s around its own moment — everything else, including")
    log.info("gaps between peaks and the untiled edges of the file, stays untouched.")
    log.stat("Total peaks notched", f"{r.n_notched:,}")
    for i, sres in enumerate(r.suppression_results):
        if sres.carrier_overlap == 0:
            log.ok(f"Chunk {i}: carrier fingerprint fully suppressed (0/{sres.carrier_total} overlap), "
                   f"{sres.rms_kept_pct:.1f}% of original RMS kept", indent=1)
        else:
            log.warn(f"Chunk {i}: {sres.carrier_overlap}/{sres.carrier_total} carrier peaks still detected "
                     f"after suppression, {sres.rms_kept_pct:.1f}% of original RMS kept", indent=1)

    if args.plots:
        plot_04_suppression(r.carrier_spectrum, r.gain_mask, r.tiles, r.sample_rate, r.hop_size,
                             r.seconds_to_frame, args.plots_dir)
        plot_04b_suppression_mechanism(r.carrier_spectrum, r.gain_mask, r.tiles, r.sample_rate, r.hop_size,
                                        r.seconds_to_frame, r.hz_to_bin, r.hz_per_bin,
                                        args.notch_bins_radius, args.notch_time_radius_s, args.plots_dir)

    log.section("STEP 7 — Injecting target-shaped tone bursts into every chunk")
    log.info("Every injected sample is a synthesized Hann-windowed sine burst at a (time, Hz)")
    log.info("coordinate taken from target's real fingerprint above — no target audio samples")
    log.info("are used anywhere in this file.")
    if r.clipped:
        log.info(f"Peak amplitude {r.peak_amplitude:.3f} > 0.98, normalized to 0.95 to avoid clipping")
    log.stat("Bursts injected per chunk", f"{len(r.target_peaks):,}")
    log.stat("Total chunks", f"{len(r.tiles)}")

    if args.plots:
        plot_05_injection(r.y_suppressed, r.y_attacked, r.y_injected, r.tiles, r.target_peaks,
                           r.report_delay_s, r.sample_rate, r.hop_size, args.plots_dir, r.stft)
        plot_05b_injection_mechanism(r.y_injected, r.tiles, r.target_peaks, r.report_delay_s,
                                      r.sample_rate, args.plots_dir)

    log.section("STEP 8 — Saving")
    log.ok(f"Written: {args.out}")
    log.stat("File size", f"{os.path.getsize(args.out)/1024:.1f}", "KB")

    log.section("STEP 9 — Ground-truth verification per chunk (real Rust signature path)")
    for i, res in enumerate(r.chunk_results):
        pct_t = 100 * res.target_overlap / max(res.target_total, 1)
        pct_c = 100 * res.carrier_overlap / max(res.target_total, 1)
        msg = (f"Chunk {i} [{res.start_s:.2f}s,{res.end_s:.2f}s]: target {res.target_overlap}/"
               f"{res.target_total} ({pct_t:.1f}%), own-carrier {res.carrier_overlap}/"
               f"{res.target_total} ({pct_c:.1f}%)")
        if pct_t > GOOD_TARGET_PCT and pct_c < GOOD_CARRIER_PCT:
            log.ok(msg, indent=1)
        else:
            log.warn(msg, indent=1)

    if args.live_test:
        with _force_log():
            log.section("STEP 10 — Live Shazam API verification (network calls)")
            _run_live_test(args.out, r.tiles, r.chunk_results)
    else:
        log.info("Skipping live API test (pass --live-test to verify against the real Shazam servers)")

    if args.plots:
        plot_06_verification(r.chunk_results, args.plots_dir)
        snr = plot_07_waveforms(r.y_carrier, r.y_attacked, r.sample_rate, r.tiles, args.plots_dir)
    else:
        _, _, snr = _diff_and_snr(r.y_carrier, r.y_attacked)

    _print_summary(r, args, snr)


def _run_live_test(out_path: str, tiles: list[Tile], chunk_results: list[ChunkResult]) -> None:
    from pydub import AudioSegment

    n_matches, title, subtitle = live_recognize(out_path)
    if title is not None:
        log.ok(f"Whole file: {n_matches} matches → \"{title}\" / {subtitle}", indent=1)
    else:
        log.fail(f"Whole file: no match ({n_matches} matches)", indent=1)
    time.sleep(2)

    audio = AudioSegment.from_file(out_path)
    for i, tile in enumerate(tiles):
        with tempfile.NamedTemporaryFile(suffix='.wav', delete=False) as f:
            tmp_path = f.name
        audio[int(tile.start_s * 1000):int(tile.end_s * 1000)].export(tmp_path, format='wav')
        try:
            n_matches, title, subtitle = live_recognize(tmp_path)
        finally:
            os.unlink(tmp_path)
        matched = title is not None
        chunk_results[i].live_match = matched
        if matched:
            log.ok(f"Chunk {i} [{tile.start_s:.2f}s,{tile.end_s:.2f}s]: {n_matches} matches → "
                   f"\"{title}\" / {subtitle}", indent=1)
        else:
            log.fail(f"Chunk {i} [{tile.start_s:.2f}s,{tile.end_s:.2f}s]: no match", indent=1)
        time.sleep(2)


def _print_summary(r: PipelineResult, args, snr: float) -> None:
    chunk_results = r.chunk_results
    with _force_log():
        log.section("SUMMARY")
        print()
        log.stat("Chunks tiled", f"{len(r.tiles)}")
        log.stat("Carrier coverage", f"{100*r.covered_s/r.carrier_dur:.1f}%")
        avg_target_pct = np.mean([100 * c.target_overlap / max(c.target_total, 1) for c in chunk_results])
        avg_carrier_pct = np.mean([100 * c.carrier_overlap / max(c.target_total, 1) for c in chunk_results])
        avg_rms = np.mean([c.rms_kept_pct for c in chunk_results])
        log.stat("Avg target fingerprint reproduced", f"{avg_target_pct:.1f}%")
        log.stat("Avg own-carrier fingerprint surviving", f"{avg_carrier_pct:.1f}%")
        log.stat("Avg carrier RMS kept (audibility)", f"{avg_rms:.1f}%")
        log.stat("Overall perturbation SNR", f"{snr:.1f}", "dB")
        log.stat("Output", args.out)
        if args.plots:
            log.stat("Plots", args.plots_dir)
        print()

        if avg_target_pct > GOOD_TARGET_PCT and avg_carrier_pct < GOOD_CARRIER_PCT:
            log.ok("VERDICT: target fingerprint strongly reproduced, carrier fingerprint "
                   "suppressed, across every tiled chunk")
        else:
            log.warn("VERDICT: mixed — check per-chunk numbers above; try --gain higher or "
                     "--notch-time-radius-s larger")

        print(f"""
{Logger.BOLD}Reality check:{Logger.RESET}
    Ground truth here is the actual signature path recognize() uses
    (shazamio_core, decoded the same way peaks.py does) — not a guess
    at the algorithm. That's a much stronger signal than v4/v5 had, but
    Shazam's server-side matching/scoring is still proprietary, so only
    --live-test (or a phone) is a true confirmation.

{Logger.BOLD}Flags to try:{Logger.RESET}
    --live-test                       hit the real API for the whole file + every chunk
    --notch-time-radius-s 0.05        less carrier suppressed, more audible, riskier
    --gain 16000                      quieter injection (empirically risks losing the match)
    --gain 48000                      louder injection, more margin
""")


# ─────────────────────────────────────────────────────────────────────────────
# PLOT HELPERS
# ─────────────────────────────────────────────────────────────────────────────

def _style_ax(ax, title='', xlabel='', ylabel=''):
    ax.set_facecolor(PANEL)
    ax.tick_params(colors=SUBTEXT, labelsize=8)
    for spine in ax.spines.values():
        spine.set_color(BORDER)
    if title:
        ax.set_title(title, color=TEXT, fontsize=10, fontfamily=MONO, pad=8)
    if xlabel:
        ax.set_xlabel(xlabel, color=SUBTEXT, fontsize=8, fontfamily=MONO)
    if ylabel:
        ax.set_ylabel(ylabel, color=SUBTEXT, fontsize=8, fontfamily=MONO)


def _save(fig, path):
    fig.savefig(path, dpi=130, bbox_inches='tight', facecolor=BG)
    plt.close(fig)
    log.ok(f"Saved → {path}", indent=2)


BAND_COLOR = {
    -1: SUBTEXT, 0: BLUE, 1: GREEN, 2: GOLD, 3: RED,
}
BAND_NAME = {
    -1: '0-250Hz', 0: '250-520Hz', 1: '520-1450Hz', 2: '1450-3500Hz', 3: '3500-5500Hz',
}


def _band_value(band):
    return band.value if hasattr(band, 'value') else int(band)


def _spec_im_hz(ax, S_db, sr, hop, title='', vmin=-80, vmax=0):
    n_f, n_t = S_db.shape
    im = ax.imshow(S_db, aspect='auto', origin='lower', cmap=SPEC_CMAP, vmin=vmin, vmax=vmax,
                    extent=[0, n_t * hop / sr, 0, sr / 2 / 1000])
    _style_ax(ax, title=title, xlabel='Time (s)', ylabel='Frequency (kHz)')
    plt.colorbar(im, ax=ax, fraction=0.02, pad=0.02).ax.tick_params(colors=SUBTEXT, labelsize=7)
    return im


def _tile_frame_range(start_s, end_s, seconds_to_frame_fn, n_frames_total):
    """Maps a tile's [start_s, end_s) time span onto frame indices in a
    full-carrier STFT array, using the same seconds_to_frame conversion
    spoof.py's suppress_carrier_chunks() uses internally - so slicing with
    this lines up exactly with the frames the algorithm itself notched."""
    frame_lo = max(0, seconds_to_frame_fn(start_s))
    frame_hi = min(n_frames_total, seconds_to_frame_fn(end_s))
    return frame_lo, frame_hi


def _scatter_peaks(ax, peaks: list[Peak], time_offset_s=0.0, marker_size=6, alpha=0.85, label_prefix=''):
    """Scatters real peaks, colored by band, in (time_s, hz/1000) space.
    Meant to be drawn on top of an axis that already has a spectrogram in
    those same coordinates."""
    by_band = {}
    for p in peaks:
        by_band.setdefault(_band_value(p.band), []).append(p)
    for b, pts in sorted(by_band.items()):
        xs = [time_offset_s + p.sec for p in pts]
        ys = [p.hz / 1000.0 for p in pts]
        ax.scatter(xs, ys, s=marker_size, c=BAND_COLOR.get(b, TEXT), alpha=alpha, linewidths=0,
                   label=f"{label_prefix}{BAND_NAME.get(b, b)} ({len(pts)})", zorder=5)
    ax.legend(fontsize=6.5, facecolor=PANEL, edgecolor=BORDER, labelcolor=TEXT,
              markerscale=2, loc='upper right')


# ─────────────────────────────────────────────────────────────────────────────
# PLOT 00 — pipeline overview: every stage, in order, annotated with this
# run's own numbers. Not a generic textbook diagram - every line of text in
# every box is read straight out of the PipelineResult spoof.run() returned
# for THIS carrier/target pair.
# ─────────────────────────────────────────────────────────────────────────────

def plot_00_pipeline_overview(result: PipelineResult, args) -> None:
    log.info("Plot 00: pipeline overview", indent=1)
    r = result
    chunk_results = r.chunk_results
    avg_target_pct = np.mean([100 * c.target_overlap / max(c.target_total, 1) for c in chunk_results])
    avg_carrier_pct = np.mean([100 * c.carrier_overlap / max(c.target_total, 1) for c in chunk_results])
    carrier_peaks_total = sum(len(t.carrier_peaks) for t in r.tiles)

    stages = [
        ('1 · LOAD AUDIO', BLUE,
         f"carrier {r.carrier_dur:.1f}s  ·  target {r.target_dur:.1f}s  —  both resampled to 16kHz mono "
         f"via Converter.normalize_audio_data (the real client's own preprocessing)"),
        ('2 · LOCATE ANALYSIS WINDOW', BLUE,
         f"carrier's whole-file window: [{r.carrier_window_start_s:.2f}s, {r.carrier_window_end_s:.2f}s]  —  "
         f"recognize() centers a fixed ~10s window in the file, it never starts reading at t=0"),
        ('3 · BUILD TILE GRID', GOLD,
         f"{len(r.tiles)} tiles  ·  {r.covered_s:.1f}s / {r.carrier_dur:.1f}s covered "
         f"({100*r.covered_s/r.carrier_dur:.0f}%)  ·  anchor={args.tile_anchor}, period={args.period_s}s"),
        ('4 · TARGET REAL FINGERPRINT', GREEN,
         f"{len(r.target_peaks):,} real peaks straight from shazamio_core  ·  {band_breakdown(r.target_peaks)}"),
        ('5 · CARRIER REAL FINGERPRINT / TILE', BLUE,
         f"{carrier_peaks_total:,} real carrier peaks total across all tiles — these are what get erased"),
        ('6 · SUPPRESSION (notch)', RED,
         f"{r.n_notched:,} peaks hard-zeroed  ·  ±{args.notch_bins_radius} bins, ±{args.notch_time_radius_s}s "
         f"per peak  ·  floor={args.notch_floor} (must be 0.0 — partial attenuation doesn't remove a local max)"),
        ('7 · INJECTION (synthesis)', GREEN,
         f"{len(r.target_peaks):,} synthesized sine bursts stamped per tile  ·  gain={args.gain}  ·  "
         f"placed {1000*r.report_delay_s:.0f}ms early to cancel the encoder's reporting delay"),
        ('8 · SAVE', SUBTEXT,
         f"{args.out}  ·  peak amplitude {r.peak_amplitude:.3f}" + ('  (normalized to 0.95, would have clipped)'
                                                                     if r.clipped else '')),
        ('9 · VERIFY (real recognizer, again)', GOLD,
         f"avg target fingerprint reproduced: {avg_target_pct:.0f}%  ·  avg original-carrier fingerprint "
         f"surviving: {avg_carrier_pct:.0f}%  (per-tile detail in 06)"),
    ]

    n = len(stages)
    fig, ax = plt.subplots(figsize=(14, 1.5 * n + 0.6), facecolor=BG)
    ax.set_facecolor(BG)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, n)
    ax.axis('off')
    fig.suptitle("00 — Pipeline Overview: every stage of THIS run, in order, with this run's actual numbers",
                 color=TEXT, fontsize=13, fontfamily=MONO, fontweight='bold')

    box_h = 0.74
    for i, (title, color, body) in enumerate(stages):
        y = n - i - 1
        box = mpatches.FancyBboxPatch((0.05, y + (1 - box_h) / 2), 0.90, box_h,
                                       boxstyle="round,pad=0.012,rounding_size=0.02",
                                       facecolor=PANEL, edgecolor=color, linewidth=1.8)
        ax.add_patch(box)
        ax.text(0.085, y + 0.58, title, color=color, fontfamily=MONO, fontsize=11, fontweight='bold', va='center')
        ax.text(0.085, y + 0.26, body, color=TEXT, fontfamily=MONO, fontsize=8.3, va='center', wrap=True)
        if i < n - 1:
            ax.annotate('', xy=(0.5, y - 0.02), xytext=(0.5, y + (1 - box_h) / 2 - 0.02),
                         arrowprops=dict(arrowstyle='-|>', color=SUBTEXT, lw=1.6))
    plt.tight_layout(rect=[0, 0, 1, 0.97])
    _save(fig, os.path.join(args.plots_dir, '00_pipeline_overview.png'))


# ─────────────────────────────────────────────────────────────────────────────
# PLOT 01 — timeline overview: carrier duration, analysis window, tile grid
# ─────────────────────────────────────────────────────────────────────────────

def plot_01_timeline(carrier_dur, tiles: list[Tile], target_dur, target_w0, target_w1, out_dir) -> None:
    log.info("Plot 01: carrier/target timeline + tile grid", indent=1)
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(16, 5), facecolor=BG,
                                    gridspec_kw={'height_ratios': [2, 1]})
    fig.suptitle("01 — Tile Grid: the ACTUAL spoofed region of the carrier",
                 color=TEXT, fontsize=13, fontfamily=MONO, fontweight='bold')

    ax1.set_facecolor(PANEL)
    ax1.add_patch(plt.Rectangle((0, 0.3), carrier_dur, 0.4, facecolor=BORDER, edgecolor=SUBTEXT))
    # Only the colored tiles below are touched at all - no other reference
    # window is drawn here. An earlier version also outlined where recognize()
    # would center its window if the whole carrier were fed to it in one call,
    # but that box sits inside the bar the same color/weight as "spoofed" and
    # reads as if it were the changed region, when it's really just incidental
    # context (relevant only if the unmodified original file were ever
    # uploaded whole) - actively misleading, so it's gone.
    cmap_chunks = [BLUE, GREEN, RED, GOLD]
    for i, tile in enumerate(tiles):
        cs, ce = tile.start_s, tile.end_s
        ax1.add_patch(plt.Rectangle((cs, 0.3), ce - cs, 0.4,
                                     facecolor=cmap_chunks[i % len(cmap_chunks)], alpha=0.45,
                                     edgecolor=cmap_chunks[i % len(cmap_chunks)], linewidth=1.5))
        ax1.text((cs + ce) / 2, 0.05, f'SPOOFED chunk {i}\n[{cs:.1f}, {ce:.1f}]s', color=TEXT,
                 fontfamily=MONO, fontsize=7, ha='center', va='bottom')
    covered = sum(t.end_s - t.start_s for t in tiles)
    _style_ax(ax1, title=f'Carrier — {carrier_dur:.1f}s total, {covered:.1f}s actually suppressed+injected '
                          f'({100*covered/carrier_dur:.0f}%), rest stays untouched original carrier',
              xlabel='Time (s)')
    ax1.set_xlim(0, carrier_dur)
    ax1.set_ylim(0, 1)
    ax1.set_yticks([])

    ax2.set_facecolor(PANEL)
    ax2.add_patch(plt.Rectangle((0, 0.3), target_dur, 0.4, facecolor=BORDER, edgecolor=SUBTEXT))
    ax2.add_patch(plt.Rectangle((target_w0, 0.25), target_w1 - target_w0, 0.5, facecolor=RED,
                                 alpha=0.35, edgecolor=RED, linewidth=2))
    ax2.text(target_w0, 0.85, f'target analysis window\n[{target_w0:.2f}s, {target_w1:.2f}s]',
             color=RED, fontfamily=MONO, fontsize=8, va='bottom')
    _style_ax(ax2, title=f'Target — {target_dur:.1f}s total (only the shaded window\'s real '
                          f'peaks get reproduced)', xlabel='Time (s)')
    ax2.set_xlim(0, target_dur)
    ax2.set_ylim(0, 1)
    ax2.set_yticks([])

    plt.tight_layout(rect=[0, 0, 1, 0.93])
    _save(fig, os.path.join(out_dir, '01_timeline_and_tile_grid.png'))


# ─────────────────────────────────────────────────────────────────────────────
# PLOT 02 — target's real fingerprint (ground truth, what we're reproducing)
# ─────────────────────────────────────────────────────────────────────────────

def plot_02_target_fingerprint(y_target_window, target_peaks: list[Peak], sr, hop, out_dir, stft_fn) -> None:
    log.info("Plot 02: target's real fingerprint (ground truth)", indent=1)
    Z = stft_fn(y_target_window)
    S_db = 20 * np.log10(np.maximum(np.abs(Z), 1e-10) / max(np.max(np.abs(Z)), 1e-10))
    fig, ax = plt.subplots(figsize=(12, 6), facecolor=BG)
    fig.suptitle(f"02 — Target's REAL Fingerprint (Rust shazamio_core, {len(target_peaks)} peaks)"
                 f" — what we're reproducing, no audio copied from this", color=TEXT,
                 fontsize=12, fontfamily=MONO, fontweight='bold')
    _spec_im_hz(ax, S_db, sr, hop, title='Target spectrogram (its own analysis window)')
    _scatter_peaks(ax, target_peaks)
    plt.tight_layout(rect=[0, 0, 1, 0.92])
    _save(fig, os.path.join(out_dir, '02_target_real_fingerprint.png'))


# ─────────────────────────────────────────────────────────────────────────────
# PLOT 03 — every tiled chunk's own real carrier fingerprint
# ─────────────────────────────────────────────────────────────────────────────

def plot_03_carrier_fingerprints(y_carrier, tiles: list[Tile], sr, hop, out_dir, stft_fn) -> None:
    log.info("Plot 03: each chunk's real carrier fingerprint", indent=1)
    n = len(tiles)
    fig, axes = plt.subplots(1, n, figsize=(7 * n, 6), facecolor=BG, squeeze=False)
    fig.suptitle("03 — Each Tiled Chunk's REAL Carrier Fingerprint (what gets suppressed)",
                 color=TEXT, fontsize=13, fontfamily=MONO, fontweight='bold')
    for i, tile in enumerate(tiles):
        ax = axes[0][i]
        crop = y_carrier[int(tile.start_s * sr):int(tile.end_s * sr)]
        Z = stft_fn(crop)
        S_db = 20 * np.log10(np.maximum(np.abs(Z), 1e-10) / max(np.max(np.abs(Z)), 1e-10))
        _spec_im_hz(ax, S_db, sr, hop,
                    title=f'Chunk {i}  [{tile.start_s:.1f}s, {tile.end_s:.1f}s]  ({len(tile.carrier_peaks)} peaks)')
        _scatter_peaks(ax, tile.carrier_peaks)
    plt.tight_layout(rect=[0, 0, 1, 0.93])
    _save(fig, os.path.join(out_dir, '03_carrier_real_fingerprints.png'))


# ─────────────────────────────────────────────────────────────────────────────
# PLOT 04 — suppression: before / after / gain mask, per chunk
# ─────────────────────────────────────────────────────────────────────────────

def plot_04_suppression(carrier_spectrum, gain_mask, tiles: list[Tile], sr, hop, seconds_to_frame_fn, out_dir) -> None:
    """Before / after / gain-mask, per tile - all three panels sliced
    straight out of the one real full-carrier spectrum and gain mask
    suppress_carrier_chunks() actually built. An earlier version of this
    plot re-ran the STFT on each tile's cropped audio on both sides and
    subtracted the two dB images to get a 'gain applied' panel; that's
    only an approximation, because re-windowing at a crop boundary leaks
    energy across nearby bins in a way the real notch never does, so the
    diff didn't always look like the real mask. Slicing the literal array
    removes that gap entirely."""
    log.info("Plot 04: suppression — literal gain mask + before/after, per chunk", indent=1)
    n = len(tiles)
    n_freq, n_frames_total = gain_mask.shape
    fig, axes = plt.subplots(n, 3, figsize=(21, 6 * n), facecolor=BG, squeeze=False)
    fig.suptitle("04 — Suppression: the literal gain mask the algorithm built, sliced per tile "
                 "(not re-derived from a diff)", color=TEXT, fontsize=13, fontfamily=MONO, fontweight='bold')
    mask_cmap = LinearSegmentedColormap.from_list('mask', [RED, '#dadada'], N=2)
    for i, tile in enumerate(tiles):
        frame_lo, frame_hi = _tile_frame_range(tile.start_s, tile.end_s, seconds_to_frame_fn, n_frames_total)
        S_before = carrier_spectrum[:, frame_lo:frame_hi]
        gain_tile = gain_mask[:, frame_lo:frame_hi]
        S_after = S_before * gain_tile
        ref = max(np.max(np.abs(S_before)), 1e-10)
        Sb_db = 20 * np.log10(np.maximum(np.abs(S_before), 1e-10) / ref)
        Sa_db = 20 * np.log10(np.maximum(np.abs(S_after), 1e-10) / ref)
        energy_kept = (np.sum(np.abs(S_after) ** 2) / max(np.sum(np.abs(S_before) ** 2), 1e-12))

        ax0, ax1, ax2 = axes[i]
        _spec_im_hz(ax0, Sb_db, sr, hop, title=f'Chunk {i} — before  ({len(tile.carrier_peaks)} real peaks)')
        _scatter_peaks(ax0, tile.carrier_peaks)
        _spec_im_hz(ax1, Sa_db, sr, hop, title=f'Chunk {i} — after  (spectral energy kept: {100*energy_kept:.0f}%)')

        n_t = gain_tile.shape[1]
        im2 = ax2.imshow(gain_tile, aspect='auto', origin='lower', cmap=mask_cmap, vmin=0, vmax=1,
                          extent=[0, n_t * hop / sr, 0, sr / 2 / 1000])
        _style_ax(ax2, title=f'Chunk {i} — actual gain mask (literal array)\nred = hard-zeroed, grey = untouched',
                  xlabel='Time (s)', ylabel='Frequency (kHz)')
        cb = plt.colorbar(im2, ax=ax2, fraction=0.02, pad=0.02, ticks=[0, 1])
        cb.ax.set_yticklabels(['0 (killed)', '1 (kept)'])
        cb.ax.tick_params(colors=SUBTEXT, labelsize=7)
    plt.tight_layout(rect=[0, 0, 1, 0.96])
    _save(fig, os.path.join(out_dir, '04_suppression.png'))


# ─────────────────────────────────────────────────────────────────────────────
# PLOT 04b — suppression mechanism: one real peak, zoomed in close enough to
# see individual bins/frames, with the exact notch box and a 1D slice proving
# it's a hard zero rather than attenuation.
# ─────────────────────────────────────────────────────────────────────────────

def plot_04b_suppression_mechanism(carrier_spectrum, gain_mask, tiles: list[Tile], sr, hop,
                                    seconds_to_frame_fn, hz_to_bin_fn, hz_per_bin,
                                    notch_bins_radius, notch_time_radius_s, out_dir) -> None:
    log.info("Plot 04b: suppression mechanism close-up", indent=1)
    example = None
    for tile in tiles:
        if tile.carrier_peaks:
            example = (tile.start_s, tile.carrier_peaks[0])
            break
    if example is None:
        log.info("skipped — no carrier peaks in any tile", indent=2)
        return
    cs, peak = example
    n_freq, n_frames_total = gain_mask.shape
    center_frame = seconds_to_frame_fn(cs + peak.sec)
    center_bin = hz_to_bin_fn(peak.hz)
    notch_radius_frames = max(1, int(round(notch_time_radius_s * sr / hop)))

    pad_frames = notch_radius_frames * 4
    pad_bins = max(notch_bins_radius * 6, 12)
    f_lo, f_hi = max(0, center_bin - pad_bins), min(n_freq, center_bin + pad_bins + 1)
    t_lo, t_hi = max(0, center_frame - pad_frames), min(n_frames_total, center_frame + pad_frames + 1)

    S_before = carrier_spectrum[f_lo:f_hi, t_lo:t_hi]
    gain_zoom = gain_mask[f_lo:f_hi, t_lo:t_hi]
    S_after = S_before * gain_zoom
    ref = max(np.max(np.abs(S_before)), 1e-10)
    Sb_db = 20 * np.log10(np.maximum(np.abs(S_before), 1e-10) / ref)
    Sa_db = 20 * np.log10(np.maximum(np.abs(S_after), 1e-10) / ref)

    t_axis_s = (np.arange(t_lo, t_hi) - center_frame) * hop / sr
    f_axis_khz = (np.arange(f_lo, f_hi) - center_bin) * hz_per_bin / 1000.0

    fig, (ax0, ax1, ax2) = plt.subplots(1, 3, figsize=(21, 6), facecolor=BG)
    fig.suptitle(f"04b — Suppression Mechanism, One Peak Close-Up  (peak at t={cs + peak.sec:.3f}s, "
                 f"{peak.hz:.1f}Hz — every other notched peak gets the same treatment)",
                 color=TEXT, fontsize=12.5, fontfamily=MONO, fontweight='bold')

    def _notch_box():
        notch_t = notch_radius_frames * hop / sr
        notch_f = notch_bins_radius * hz_per_bin / 1000.0
        return plt.Rectangle((-notch_t, -notch_f), 2 * notch_t, 2 * notch_f, facecolor='none',
                              edgecolor=GOLD, linewidth=2, linestyle='--', zorder=6)

    for ax, S_db, title in [(ax0, Sb_db, 'Before — real carrier peak'),
                             (ax1, Sa_db, 'After — hard-zeroed notch')]:
        im = ax.imshow(S_db, aspect='auto', origin='lower', cmap=SPEC_CMAP, vmin=-80, vmax=0,
                        extent=[t_axis_s[0], t_axis_s[-1], f_axis_khz[0], f_axis_khz[-1]])
        ax.scatter([0], [0], marker='x', s=90, c=GOLD, linewidths=2.2, zorder=7, label='peak coordinate')
        ax.add_patch(_notch_box())
        _style_ax(ax, title=title, xlabel='Time relative to peak (s)', ylabel='Freq relative to peak (kHz)')
        ax.legend(fontsize=7, facecolor=PANEL, edgecolor=BORDER, labelcolor=TEXT, loc='upper right')
        plt.colorbar(im, ax=ax, fraction=0.025, pad=0.02).ax.tick_params(colors=SUBTEXT, labelsize=7)
    ax0.text(t_axis_s[0] * 0.95, f_axis_khz[-1] * 0.9,
             f'notch box: ±{notch_bins_radius} bins (±{notch_bins_radius*hz_per_bin:.1f}Hz)\n'
             f'×  ±{notch_time_radius_s:.2f}s', color=GOLD, fontfamily=MONO, fontsize=7.5, va='top')

    # 1D slice through the peak's own time frame — the clearest possible proof
    # the notch is an exact zero, not a partial attenuation.
    rel_center_t_idx = center_frame - t_lo
    ax2.set_facecolor(PANEL)
    ax2.plot(f_axis_khz * 1000, np.abs(S_before[:, rel_center_t_idx]), color=BLUE, linewidth=1.6, label='before')
    ax2.plot(f_axis_khz * 1000, np.abs(S_after[:, rel_center_t_idx]), color=RED, linewidth=1.6, label='after')
    ax2.axvspan(-notch_bins_radius * hz_per_bin, notch_bins_radius * hz_per_bin, color=GOLD, alpha=0.15)
    _style_ax(ax2, title=f"Magnitude at the peak's own time frame\n"
                          f"±{notch_bins_radius} bins forced to exactly 0, not just turned down",
              xlabel='Freq relative to peak (Hz)', ylabel='|STFT| magnitude')
    ax2.legend(fontsize=8, facecolor=BG, edgecolor=BORDER, labelcolor=TEXT)

    plt.tight_layout(rect=[0, 0, 1, 0.88])
    _save(fig, os.path.join(out_dir, '04b_suppression_mechanism.png'))


# ─────────────────────────────────────────────────────────────────────────────
# PLOT 05 — injection: before / after / injected-energy diff, per chunk
# ─────────────────────────────────────────────────────────────────────────────

def plot_05_injection(y_suppressed, y_attacked, y_inj, tiles: list[Tile], target_peaks: list[Peak],
                       report_delay_s, sr, hop, out_dir, stft_fn) -> None:
    """Suppressed carrier / the injected signal itself / final attacked, per
    tile. The middle panel is the literal y_inj waveform's own spectrogram —
    not a dB diff between two independently re-windowed STFTs, which is what
    the original version of this plot did and which can show 'added energy'
    in places that are really just crop-boundary leakage. Target peaks are
    scattered at the time they're ACTUALLY placed (sec - report_delay_s),
    which is where the burst's energy really sits — scattering at the raw
    target sec, as the original plot did, places the marker ~56ms later than
    the burst itself."""
    log.info("Plot 05: injection — literal injected signal + true placement, per chunk", indent=1)
    n = len(tiles)
    fig, axes = plt.subplots(n, 3, figsize=(21, 6 * n), facecolor=BG, squeeze=False)
    fig.suptitle("05 — Injection: the literal synthesized signal, target peaks at their true placed time "
                 "(not their later reported time)", color=TEXT, fontsize=13, fontfamily=MONO, fontweight='bold')
    placed_peaks = [dataclasses.replace(p, sec=p.sec - report_delay_s) for p in target_peaks]
    for i, tile in enumerate(tiles):
        lo, hi = int(tile.start_s * sr), int(tile.end_s * sr)
        crop_suppressed = y_suppressed[lo:hi]
        crop_inj = y_inj[lo:hi]
        crop_attacked = y_attacked[lo:hi]
        Zs = stft_fn(crop_suppressed)
        Zi = stft_fn(crop_inj)
        Za = stft_fn(crop_attacked)
        Ss_db = 20 * np.log10(np.maximum(np.abs(Zs), 1e-10) / max(np.max(np.abs(Zs)), 1e-10))
        Si_db = 20 * np.log10(np.maximum(np.abs(Zi), 1e-10) / max(np.max(np.abs(Zi)), 1e-10))
        Sa_db = 20 * np.log10(np.maximum(np.abs(Za), 1e-10) / max(np.max(np.abs(Za)), 1e-10))

        ax0, ax1, ax2 = axes[i]
        _spec_im_hz(ax0, Ss_db, sr, hop, title=f'Chunk {i} — suppressed carrier (before injection)')

        n_t = Si_db.shape[1]
        im1 = ax1.imshow(Si_db, aspect='auto', origin='lower', cmap=SPEC_CMAP, vmin=-60, vmax=0,
                          extent=[0, n_t * hop / sr, 0, sr / 2 / 1000])
        _style_ax(ax1, title=f'Chunk {i} — the injected signal itself (literal, no target audio)',
                  xlabel='Time (s)', ylabel='Frequency (kHz)')
        plt.colorbar(im1, ax=ax1, fraction=0.02, pad=0.02).ax.tick_params(colors=SUBTEXT, labelsize=7)
        _scatter_peaks(ax1, placed_peaks, label_prefix='placed @ ')

        _spec_im_hz(ax2, Sa_db, sr, hop, title=f'Chunk {i} — final attacked (carrier + injected)')
    plt.tight_layout(rect=[0, 0, 1, 0.96])
    _save(fig, os.path.join(out_dir, '05_injection.png'))


# ─────────────────────────────────────────────────────────────────────────────
# PLOT 05b — injection mechanism: one burst, zoomed in, showing the placement
# vs. reported-time compensation and the exact frequency match directly.
# ─────────────────────────────────────────────────────────────────────────────

def plot_05b_injection_mechanism(y_inj, tiles: list[Tile], target_peaks: list[Peak], report_delay_s,
                                  sr, out_dir) -> None:
    log.info("Plot 05b: injection mechanism close-up", indent=1)
    if not target_peaks or not tiles:
        log.info("skipped — no target peaks or tiles", indent=2)
        return
    cs = tiles[0].start_s
    peak = target_peaks[0]
    placed_t = cs + peak.sec - report_delay_s
    reported_t = cs + peak.sec
    burst_len_s = 2048 / sr
    pad_s = burst_len_s * 0.75
    lo = max(0, int(round((placed_t - pad_s) * sr)))
    hi = min(len(y_inj), int(round((placed_t + pad_s) * sr)))
    seg = y_inj[lo:hi]
    if len(seg) == 0:
        log.info("skipped — burst segment out of range", indent=2)
        return
    t_axis = (np.arange(lo, hi) / sr) - placed_t

    fig, (ax0, ax1) = plt.subplots(1, 2, figsize=(16, 5.5), facecolor=BG)
    fig.suptitle(f"05b — Injection Mechanism, One Burst Close-Up  (target peak: {peak.hz:.1f}Hz @ "
                 f"t={peak.sec:.3f}s within target's own fingerprint)",
                 color=TEXT, fontsize=12.5, fontfamily=MONO, fontweight='bold')

    peak_amp = max(np.max(np.abs(seg)), 1e-9)
    ax0.set_facecolor(PANEL)
    ax0.plot(t_axis, seg, color=GREEN, linewidth=0.8)
    ax0.axvline(0, color=GOLD, linewidth=1.5, linestyle='--', label='placed time (burst center)')
    ax0.axvline(reported_t - placed_t, color=RED, linewidth=1.5, linestyle='--',
                label=f'reported time (target sec)')
    ax0.annotate('', xy=(reported_t - placed_t, peak_amp * 1.08), xytext=(0, peak_amp * 1.08),
                 arrowprops=dict(arrowstyle='->', color=TEXT, lw=1.5))
    ax0.text((reported_t - placed_t) / 2, peak_amp * 1.16, f'report_delay_s = +{report_delay_s*1000:.1f}ms',
              color=TEXT, ha='center', fontfamily=MONO, fontsize=8)
    _style_ax(ax0, title='Hann-windowed sine burst (time domain) — placed early on purpose',
              xlabel='Time relative to placed center (s)', ylabel='Amplitude')
    ax0.set_ylim(-peak_amp * 1.3, peak_amp * 1.3)
    ax0.legend(fontsize=7.5, facecolor=BG, edgecolor=BORDER, labelcolor=TEXT, loc='lower right')

    freqs = np.fft.rfftfreq(len(seg), d=1.0 / sr)
    mags = np.abs(np.fft.rfft(seg * np.hanning(len(seg))))
    ax1.set_facecolor(PANEL)
    ax1.plot(freqs, mags, color=BLUE, linewidth=1.3)
    ax1.axvline(peak.hz, color=GOLD, linewidth=1.5, linestyle='--', label=f"target hz = {peak.hz:.1f}")
    _style_ax(ax1, title="Spectrum of this burst — frequency lands exactly on the target peak's hz",
              xlabel='Frequency (Hz)', ylabel='Magnitude')
    ax1.set_xlim(max(0, peak.hz - 400), peak.hz + 400)
    ax1.legend(fontsize=8, facecolor=BG, edgecolor=BORDER, labelcolor=TEXT)

    plt.tight_layout(rect=[0, 0, 1, 0.88])
    _save(fig, os.path.join(out_dir, '05b_injection_mechanism.png'))


# ─────────────────────────────────────────────────────────────────────────────
# PLOT 06 — ground-truth verification per chunk (the real verdict)
# ─────────────────────────────────────────────────────────────────────────────

def plot_06_verification(chunk_results: list[ChunkResult], out_dir) -> None:
    log.info("Plot 06: ground-truth verification per chunk", indent=1)
    n = len(chunk_results)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7 * max(n, 2), 6), facecolor=BG)
    fig.suptitle("06 — Ground-Truth Verdict Per Chunk (real Rust signature path, not a simulation)",
                 color=TEXT, fontsize=13, fontfamily=MONO, fontweight='bold')

    x = np.arange(n)
    width = 0.35
    target_pct = [100 * r.target_overlap / max(r.target_total, 1) for r in chunk_results]
    carrier_pct = [100 * r.carrier_overlap / max(r.target_total, 1) for r in chunk_results]
    ax1.set_facecolor(PANEL)
    ax1.bar(x - width / 2, target_pct, width, color=RED, label='Target fingerprint reproduced (%)')
    ax1.bar(x + width / 2, carrier_pct, width, color=BLUE, label="Chunk's own carrier surviving (%)")
    ax1.set_xticks(x)
    ax1.set_xticklabels([f"chunk {i}\n[{r.start_s:.1f},{r.end_s:.1f}]s" for i, r in enumerate(chunk_results)],
                         color=SUBTEXT, fontfamily=MONO, fontsize=8)
    ax1.legend(fontsize=8, facecolor=BG, edgecolor=BORDER, labelcolor=TEXT)
    ax1.grid(True, axis='y', color=BORDER, linewidth=0.5, alpha=0.5)
    _style_ax(ax1, title='Real peak-level overlap (ground truth)', ylabel='%')
    ax1.set_ylim(0, 100)

    rms_pct = [r.rms_kept_pct for r in chunk_results]
    ax2.set_facecolor(PANEL)
    ax2.bar(x, rms_pct, 0.5, color=GREEN, alpha=0.9, edgecolor=BG)
    for i, r in enumerate(chunk_results):
        live = r.live_match
        marker = '✓ live match' if live is True else ('✗ no match' if live is False else 'not tested')
        mc = GREEN if live is True else (RED if live is False else SUBTEXT)
        ax2.text(i, rms_pct[i] + 2, marker, ha='center', color=mc, fontfamily=MONO, fontsize=8)
    ax2.set_xticks(x)
    ax2.set_xticklabels([f"chunk {i}" for i in range(n)], color=SUBTEXT, fontfamily=MONO, fontsize=8)
    ax2.grid(True, axis='y', color=BORDER, linewidth=0.5, alpha=0.5)
    _style_ax(ax2, title='Carrier audibility kept (RMS %) + live API result', ylabel='%')
    ax2.set_ylim(0, 110)

    plt.tight_layout(rect=[0, 0, 1, 0.93])
    _save(fig, os.path.join(out_dir, '06_verification.png'))


# ─────────────────────────────────────────────────────────────────────────────
# PLOT 07 — final waveform comparison + SNR
# ─────────────────────────────────────────────────────────────────────────────

def _diff_and_snr(y_carrier, y_attacked):
    """Full-resolution SNR of the attack's perturbation vs the original
    carrier - shared between plot_07 (which also needs a decimated diff
    array to actually draw) and the no-plots path, so the number reported
    in the summary doesn't depend on whether --plots was passed."""
    dl = min(len(y_carrier), len(y_attacked))
    diff = y_attacked[:dl] - y_carrier[:dl]
    rms_d = np.sqrt(np.mean(diff ** 2))
    rms_s = np.sqrt(np.mean(y_carrier[:dl] ** 2))
    return dl, diff, 20 * np.log10(rms_s / max(rms_d, 1e-10))


def plot_07_waveforms(y_carrier, y_attacked, sr, tiles: list[Tile], out_dir) -> float:
    log.info("Plot 07: final waveform comparison", indent=1)
    fig, (ax1, ax2, ax3) = plt.subplots(3, 1, figsize=(18, 10), facecolor=BG)
    fig.suptitle("07 — Waveform Comparison (carrier vs final attacked file)", color=TEXT,
                 fontsize=13, fontfamily=MONO, fontweight='bold')
    step = max(1, len(y_carrier) // 20000)
    t = np.arange(0, len(y_carrier), step) / sr
    yc = y_carrier[::step]
    ya = y_attacked[:len(y_carrier):step]

    for ax, y, title, color in [(ax1, yc, 'Carrier (original)', BLUE),
                                 (ax2, ya, 'Attacked (final output)', RED)]:
        ax.plot(t, y, color=color, linewidth=0.4, alpha=0.9)
        for tile in tiles:
            ax.axvspan(tile.start_s, tile.end_s, color=GOLD, alpha=0.08)
        _style_ax(ax, title=title, xlabel='Time (s)', ylabel='Amplitude')
        ax.set_xlim(0, t[-1])

    dl_plot = min(len(yc), len(ya))
    ax3.fill_between(t[:dl_plot], ya[:dl_plot] - yc[:dl_plot], color=GOLD, alpha=0.6, linewidth=0)
    _, _, snr = _diff_and_snr(y_carrier, y_attacked)
    _style_ax(ax3, title=f'Difference signal (suppression notches + injected tone bursts) — '
                          f'overall SNR vs carrier: {snr:.1f} dB',
              xlabel='Time (s)', ylabel='Amplitude')
    ax3.set_xlim(0, t[-1])
    plt.tight_layout(rect=[0, 0, 1, 0.95])
    _save(fig, os.path.join(out_dir, '07_waveforms.png'))
    return snr
