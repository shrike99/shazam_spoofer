# Shazam Spoofer

![Python 3.11](https://img.shields.io/badge/python-3.11-blue)
![Status: research](https://img.shields.io/badge/status-research%2Feducational-yellow)
![Platform: local, no server match](https://img.shields.io/badge/network%20calls-opt--in%20only-lightgrey)

Takes two songs — a **carrier** (what actually plays out loud) and a
**target** (what you want Shazam to think it's hearing) — and produces one
audio file that sounds like the carrier but gets identified as the target.

![Carrier and target going in, one spoofed file coming out](assets/hero_carrier_to_target.png)

This started as a question about how robust Shazam's fingerprinting
actually is, and turned into attacking the real fingerprint extraction
code the app runs (not a guess at the algorithm, the actual compiled
extension).

> [!WARNING]
> Only use this on audio you own or have explicit rights to test with. This
> is a research/educational tool for probing acoustic fingerprinting, not
> something to point at content you don't have rights to.

## Contents

- [Requirements](#requirements)
- [Quickstart](#quickstart)
- [The short version](#the-short-version)
- [How Shazam actually works](#how-shazam-actually-works)
- [The attack itself](#the-attack-itself)
- [`peaks.py` — the ground-truth module, function by function](#peakspy--the-ground-truth-module-function-by-function)
- [`spoof.py` — the algorithm, function by function](#spoofpy--the-algorithm-function-by-function)
- [`report.py` — narration and plots](#reportpy--narration-and-plots)
- [What the plots show](#what-the-plots-show)
- [Files](#files)
- [CLI flags](#cli-flags)
- [FAQ](#faq)
- [Glossary](#glossary)
- [Limitations](#limitations)

## Requirements

- Python 3.11 (the compiled `shazamio_core` wheel this project depends on
  is built against 3.11 — every command below uses `python3.11` explicitly)
- [ffmpeg](https://ffmpeg.org/) on `PATH` (used by `pydub` to decode mp3/etc.)
- The Python packages this codebase actually imports:

  ```bash
  pip install shazamio shazamio_core pydub scipy numpy matplotlib
  ```

## Quickstart

```bash
python3.11 spoof.py --carrier carrier.mp3 --target target.mp3 --out spoofed.wav --plots --verbose
```

Drop in your own carrier/target mp3s, then check `spoofed.wav` (sounds like
the carrier) and `plots/` (the full diagnostic breakdown of what happened).
See [CLI flags](#cli-flags) for every option.

## The short version

Shazam doesn't listen to music the way a person does. It turns a song into
a sparse list of (time, frequency) coordinates — the loudest, most
distinctive points in the spectrogram — and matches that list against a
database. It never compares raw waveforms to anything.

So the tool:

1. Reads the carrier's coordinate list (its real fingerprint).
2. Erases just those coordinates from the carrier. Nothing else, so it
   still sounds almost the same but the fingerprint is gone.
3. Stamps in the target's coordinates instead, as tiny synthesised beeps
   placed at exactly the right spots.
4. Repeats 2-3 across the whole file in ~10s tiles, because that's the
   only amount of audio Shazam's extractor ever looks at in one go.

What you get out the other end sounds like the carrier with some odd
little blips in it, but fingerprints as the target.

## How Shazam actually works

Think of it like trying to identify a patch of night sky from a grainy,
slightly-rotated phone photo. You wouldn't match it pixel by pixel — you'd
pick out the brightest stars, note where they sit relative to each other,
and look that pattern up in a star atlas. That's basically what Shazam
does to audio:

1. It computes a spectrogram (time on one axis, frequency on the other,
   brightness = energy). That's the sky. Mechanically this is a **STFT**
   (short-time Fourier transform): chop the waveform into short overlapping
   windows, Fourier-transform each one, stack the results into a 2D grid of
   complex numbers. `spoof.py` does this with `scipy.signal.stft` at
   2048-sample windows (128ms), hopping 128 samples (8ms) at a time, at
   16kHz — the same grid the real extractor uses internally, confirmed by
   matching computed peak coordinates against what `shazamio_core` reports.
2. It picks out local peaks — points brighter than everything immediately
   around them. Those are the stars. The quiet texture between them is
   invisible to the algorithm; it just doesn't look at it.
3. Those peaks get packaged into a compact signature (the star chart), and
   that's the only thing that ever leaves the device for a `recognize()`
   call. Raw audio doesn't get uploaded — the signature is built locally
   first.
4. Matching is just: does this chart's pattern of relative positions show
   up in any chart in the catalogue?

The thing that matters for spoofing: a peak only has to be the brightest
thing in its own tiny patch of time/frequency, not louder than the whole
song. That's why the injected tones here can be a lot quieter than you'd
expect, and also why there's a real floor below which they stop working —
more on that in the [FAQ](#can-the-injected-noises-be-made-quieter).

Second thing that matters: Shazam doesn't look at the whole sky, just one
patch of it. The actual on-device code — a compiled Rust extension,
`shazamio_core`, not the pure-Python reimplementation some other tools
assume exists — only ever analyses a fixed ~10-second window. For a file,
it centres that window in the middle of the duration; it never starts from
0. Found this empirically, by muting different chunks of a test file and
watching which mutes did or didn't kill the signature. For a phone
listening live, the "file" is just whatever's currently in the mic buffer,
so the same windowing logic applies to whatever 10 seconds it happens to
be sitting on.

## The attack itself

Picture the carrier as a page with its own constellation already printed
on it, and the target as a constellation on someone else's page that you
want the star-recognizer to see instead.

You can't just paste the target's photo over the carrier's — it wouldn't
sound anything like the carrier anymore. Instead:

1. **Erase only the carrier's stars.** A fine white-out pen, dabbed onto
   exactly the pixel where each carrier star sits, for exactly the instant
   it's the brightest thing there. Everything else on the page (the haze,
   the near-misses that aren't quite stars) stays untouched. From a few
   feet away it still looks like the same sky.
2. **Stamp the target's stars in at the same coordinates.** A faint dot at
   every (time, frequency) spot where the target has a star, drawn fresh
   each time with a tiny stylus — a synthesised tone, never a cut-and-paste
   of the target's actual audio.
3. **Do it on every page, not just one.** The recognizer only ever looks at
   one ~10-second patch at a time and you don't get to pick which one, so
   the same trick gets repeated across the whole album, tiled in ~10s
   pages, so wherever it looks, it sees the target's constellation.

The white-out step is suppression. The stylus step is injection. Repeating
the page is tiling. Each one's a real, separate stage in `spoof.py`.

---

## `peaks.py` — the ground-truth module, function by function

Everything downstream trusts `peaks.py` completely — it's the only module
that talks to the real fingerprinting engine, and every other module
treats its output as fact rather than estimate. It's deliberately tiny.

### One-time calibration vs. per-run oracle calls

Two different things happened with `shazamio_core`, and it's worth keeping
them separate:

- **One-time calibration.** The window-centring behaviour (`analysis_
  window`), the exact STFT grid (`FFT_SIZE`/`HOP_SIZE`/`SAMPLE_RATE` in
  `spoof.py`), and the 0.056s reporting delay (`REPORT_DELAY_S`) were each
  figured out once, by experiment, and are now just hardcoded constants.
  None of that needs re-deriving on a later run.
- **Per-run oracle calls.** Peak *coordinates* are a function of the actual
  audio content — every new carrier/target pair has a different
  fingerprint — so the real recognizer still gets invoked fresh, every
  single run, at four separate points in `spoof.py`'s `run()`:

  1. `get_peaks(args.target)`, inside `_fingerprint_target()` — the
     target's real fingerprint (what to reproduce).
  2. `get_chunks_peaks(args.carrier, tile_spans)`, inside
     `_fingerprint_carrier_tiles()` — each tile's real carrier fingerprint
     (what to erase).
  3. `peaks_of_arrays(crops_after)`, inside `_measure_suppression()` —
     re-checks the suppressed audio to confirm those carrier peaks are
     actually gone.
  4. `peaks_of_arrays(crops_attacked)`, inside `_verify_output()` —
     re-checks the final output to confirm the target's peaks show up and
     the carrier's don't.

  That's not a one-off lookup — it's the oracle staying in the loop for
  every step that depends on real content, specifically so a bug in some
  offline reimplementation can't quietly go unnoticed (see the dead-branch
  story in the [FAQ](#why-a-rust-extension-instead-of-just-reimplementing-the-algorithm-in-python)
  for why that's not a hypothetical risk).

### Module-level constant

```python
SEGMENT_DURATION_S = 10.0
```

The window length `shazamio_core.Recognizer` analyses. Everything in
`spoof.py` about tiles being exactly 10 seconds traces back to this one
number matching the real client's own default.

### `analysis_window(duration_s, segment_s=SEGMENT_DURATION_S)`

```python
def analysis_window(duration_s, segment_s=SEGMENT_DURATION_S):
    start = max(0.0, duration_s / 2.0 - segment_s / 2.0)
    return start, start + segment_s
```

One line of actual maths: centre a `segment_s`-long window inside
`duration_s`. `max(0.0, ...)` clamps it so a file shorter than 10s doesn't
get a negative start — it just gets a window starting at 0 instead (and
running past the file's own end, since the function doesn't clamp the
upper bound; the real client handles that internally by analysing what
audio it has). This isn't a guess at the encoder's behaviour — it was
reverse-engineered by muting different time ranges of a test file and
watching which mutes killed the returned signature and which didn't. Only
mutes inside this centred window had any effect.

### `Peak` and `_decode_signature(sig)`

```python
@dataclass(frozen=True)
class Peak:
    band: FrequencyBand  # which of the 5 frequency bands it landed in
    sec: float           # relative to the start of the analyzed window, not file time
    hz: float             # quantized to the STFT's bin width (7.8125Hz at this FFT size)
    mag: float            # the encoder's own loudness measure, unused for placement


def _decode_signature(sig):
    raw = base64.b64decode(sig.signature.uri.split(',', 1)[1])
    msg = DecodedMessage.decode_from_binary(raw)
    return [
        Peak(band=band, sec=p.get_seconds(), hz=p.get_frequency_hz(), mag=p.peak_magnitude)
        for band, plist in msg.frequency_band_to_sound_peaks.items()
        for p in plist
    ]
```

`rec.recognize_path()` hands back a `sig` object whose `signature.uri` is a
data-URI string (`data:audio/vnd.shazam.sig;base64,<blob>`) — line 1
strips that prefix and base64-decodes the rest into raw bytes. Those bytes
are Shazam's actual binary signature format; `DecodedMessage.decode_from_
binary` is shazamio's own parser for it (the project doesn't reimplement
the parser, just reuses the same one `shazamio.Shazam.recognize()` uses
internally). The decoded message groups peaks by frequency band
(`frequency_band_to_sound_peaks` is a dict keyed by a band enum), and this
function just flattens that grouping into one list of `Peak` objects with
the four fields everything downstream actually needs: which `band`, what
time (`sec`, relative to the *start of the analysed window*, not the
file), what `hz`, and how loud (`mag`, unused by the attack itself but
available for inspection).

#### What a real peak list actually looks like

Calling `get_peaks('target.mp3')` returns a flat list of `Peak`s — one
entry per detected star, grouped by band in the order
`frequency_band_to_sound_peaks` iterates them:

```python
[
    Peak(band=<FrequencyBand.hz_250_520: 0>,  sec=0.504, hz=311.6455078125, mag=30810),
    Peak(band=<FrequencyBand.hz_250_520: 0>,  sec=0.552, hz=420.8984375,    mag=31283),
    # ... 27 more in this band ...
    Peak(band=<FrequencyBand.hz_520_1450: 1>, sec=0.088, hz=1243.2861328125, mag=26150),
    # ... 150 more in this band ...
    Peak(band=<FrequencyBand.hz_1450_3500: 2>, sec=0.08, hz=3126.0986328125, mag=24456),
    # ... 277 more in this band ...
    Peak(band=<FrequencyBand.hz_3500_5500: 3>, sec=0.064, hz=5170.2880859375, mag=23327),
    # ... 276 more in this band ...
]
```

(this real example came out to 735 peaks total — `0=29, 1=151, 2=278,
3=277` — matching the band breakdown `00_pipeline_overview.png` prints for
whichever file you ran it on.)

Field by field:

- **`band`** — an enum, not a plain int; `.value` is the number after the
  colon. `hz_250_520`=`0`, `hz_520_1450`=`1`, `hz_1450_3500`=`2`,
  `hz_3500_5500`=`3`. There's a 5th possible band, `-1` (0-250Hz, sub-bass)
  — it's normal for it to be entirely absent from a file's peak list, since
  sub-bass tends to be broad/smooth rather than spiky enough to produce
  local maxima.
- **`sec`** — the peak's time **relative to the start of whichever ~10s
  window the recognizer actually analysed**, *not* absolute file time. For
  a file longer than 10s, that's `analysis_window(duration)`'s centred
  window — so a peak at `sec: 9.152` for a file whose window starts at
  `2.26s` is really at `11.41s` in the original file. Every place `sec`
  gets used in `spoof.py` (suppression, injection placement, the plots)
  has to add the right window/tile start offset first — this field alone,
  on its own, is meaningless without knowing which window it came from.
- **`hz`** — the peak's frequency, quantised to the STFT's bin width
  (7.8125Hz at this FFT size) — every value you see is an integer multiple
  of `7.8125`, which is why they look like `311.6455078125` rather than a
  round number.
- **`mag`** — the peak's loudness as the encoder computed it internally
  (a relative magnitude, not dB or a normalised amplitude). Decoded and
  available for inspection, but **not used anywhere in `spoof.py`** —
  `synthesize_target_bursts` makes every injected burst equally loud
  relative to its own cell via one global `--gain`, regardless of how
  loud the original peak was.

This list — the whole thing, every band — is the literal star chart
`synthesize_target_bursts()` reproduces: one synthesised tone gets stamped
at each `(hz, sec)` coordinate here, in every tile.

### `get_peaks_async(path, segment_duration_seconds=None)` / `get_peaks(path, **kwargs)`

```python
async def get_peaks_async(path, segment_duration_seconds=None):
    options = None
    if segment_duration_seconds is not None:
        options = shazamio_core.SearchParams(segment_duration_seconds=segment_duration_seconds)
    rec = shazamio_core.Recognizer()
    sig = await rec.recognize_path(value=path, options=options)
    return _decode_signature(sig)


def get_peaks(path, **kwargs):
    return asyncio.run(get_peaks_async(path, **kwargs))
```

`shazamio_core.Recognizer()` is the actual compiled engine — the same one
`shazamio.Shazam.recognize()` constructs internally. `recognize_path()`
reads the file, resamples/normalises it, runs the STFT + peak-picking +
signature-building pipeline, and returns the signature — all on-device,
**no network call**. `options` only gets built if the caller explicitly
overrides the window length; otherwise the Rust side uses its own default
(which is `SEGMENT_DURATION_S`, confirmed empirically). `get_peaks` is just
a sync wrapper, since most of this project's call sites aren't already
inside an event loop.

### `get_peaks_batch_async(paths, ...)` / `get_peaks_batch(paths, **kwargs)`

```python
async def get_peaks_batch_async(paths, segment_duration_seconds=None):
    options = None
    if segment_duration_seconds is not None:
        options = shazamio_core.SearchParams(segment_duration_seconds=segment_duration_seconds)

    async def _one(path):
        rec = shazamio_core.Recognizer()
        sig = await rec.recognize_path(value=path, options=options)
        return _decode_signature(sig)

    return await asyncio.gather(*(_one(p) for p in paths))


def get_peaks_batch(paths, **kwargs):
    if not paths:
        return []
    return asyncio.run(get_peaks_batch_async(paths, **kwargs))
```

Same idea, but for a whole list of files concurrently via
`asyncio.gather`. A fresh `Recognizer()` per file inside `_one` rather than
one shared instance — the project didn't want to bet on the Rust object
being safe to reuse across concurrent calls. `spoof.py` calls this once per
pipeline run with every tile's cropped audio (or every candidate array) in
a single batch, instead of looping and paying for N separate event-loop
spin-ups.

### `peak_keys(peaks, hz_tol=2*(16000/2048), time_tol=0.05)` / `overlap(a_peaks, ref_peaks, **tol_kwargs)`

```python
def peak_keys(peaks, hz_tol=DEFAULT_HZ_TOLERANCE, time_tol=DEFAULT_TIME_TOLERANCE_S):
    return {(p.band, round(p.hz / hz_tol), round(p.sec / time_tol)) for p in peaks}


def overlap(a_peaks, ref_peaks, **tol_kwargs):
    a_keys = peak_keys(a_peaks, **tol_kwargs)
    r_keys = peak_keys(ref_peaks, **tol_kwargs)
    if not a_keys:
        return 0, 0
    return len(a_keys & r_keys), len(a_keys)
```

Two independent `recognize()` calls on near-identical audio won't report
*bit-identical* floats back — tiny STFT/encoding jitter means a peak might
come back at `440.1Hz` one time and `440.3Hz` the next. `peak_keys` snaps
each peak's `(hz, sec)` into a tolerance bucket — `hz_tol` is 2 frequency
bins wide (≈15.6Hz at this FFT size), `time_tol` is 50ms — so two peaks
that are "the same point, modulo jitter" land in the same bucket and
compare equal as a `(band, hz_bucket, sec_bucket)` tuple. `overlap` then
just does a set intersection: how many of `a_peaks`'s buckets are also
present in `ref_peaks`, out of how many `a_peaks` has total. This is the
one function every ground-truth check in `spoof.py` and `report.py` goes
through — "did the carrier's peaks survive suppression," "did the target's
peaks show up after injection," all of it is this same set-intersection
trick with different `a`/`ref` pairs.

### `if __name__ == '__main__':` block

A standalone CLI: `python3.11 peaks.py somefile.mp3` prints the file's
duration, where the real client would centre its analysis window, the
total peak count, and a per-band breakdown. Useful for sanity-checking a
single file's real fingerprint without running the whole spoofing
pipeline — e.g. confirming the 3500-5500Hz band isn't suspiciously empty
(see the [FAQ](#why-a-rust-extension-instead-of-just-reimplementing-the-algorithm-in-python)
about why that band matters).

---

## `spoof.py` — the algorithm, function by function

This is the only module that actually modifies audio. No printing, no
plotting, no network calls — `run(args)` takes parsed CLI args in and hands
a dict of every intermediate result back out; `report.py` (and nothing
else) decides what to do with that dict.

### Constants

```python
SAMPLE_RATE = 16000
FFT_SIZE    = 2048
HOP_SIZE    = 128
HZ_PER_BIN  = SAMPLE_RATE / FFT_SIZE          # 7.8125 Hz/bin
REPORT_DELAY_S = 7 * HOP_SIZE / SAMPLE_RATE   # 0.056s
```

`SAMPLE_RATE`/`FFT_SIZE`/`HOP_SIZE` aren't arbitrary choices — they're the
exact grid the real `shazamio_core` extractor uses internally, found by
building a spectrogram at several candidate settings and checking which
one's bin/frame indices line up with the (hz, sec) coordinates the real
recognizer actually reports. Get any of the three wrong and a "suppress
this peak's bin" instruction lands on the wrong bin. `REPORT_DELAY_S` is a
separate, unrelated empirical constant — see
[synthesize_target_bursts](#synthesize_target_burststarget_peaks-total_len_samples-gain-placement_offsets_s)
below.

### `load_16k_float(path)`

```python
def load_16k_float(path):
    audio = AudioSegment.from_file(path)
    audio = Converter.normalize_audio_data(audio)
    samples = np.array(audio.get_array_of_samples(), dtype=np.float32) / 32768.0
    return samples, audio.duration_seconds
```

`AudioSegment.from_file` decodes whatever format the input is (mp3, wav,
...) via `pydub`/`ffmpeg`. `Converter.normalize_audio_data` is shazamio's
*own* preprocessing function — the exact resample-to-16kHz-mono-int16 step
the real client applies before fingerprinting anything. Skipping this and
doing your own resampling would mean every downstream coordinate is
measuring a slightly different signal than what `shazamio_core` actually
sees. The int16 PCM samples then get divided by `32768.0` into a `float32`
array in `[-1, 1]` — the representation the rest of the pipeline (STFT,
mixing, clipping checks) works in.

### `float_to_segment(samples)` / `save_wav(samples, path)`

```python
def float_to_segment(samples):
    samples_int16 = np.clip(samples * 32767, -32768, 32767).astype(np.int16)
    return AudioSegment(samples_int16.tobytes(), sample_width=2, frame_rate=SAMPLE_RATE, channels=1)


def save_wav(samples, path):
    float_to_segment(samples).export(path, format='wav')
```

The inverse of `load_16k_float`'s normalisation step: float `[-1,1]` back
to int16 PCM (`np.clip` guards against tiny floating-point overshoot past
±1.0 turning into integer wraparound), wrapped in a mono 16kHz
`AudioSegment`, exported to disk. Used both for the final `--out` file and
for every temporary "render this in-memory array to a real file so the
real recognizer can read it" step below.

### `_write_temp_wavs(arrays)` / `peaks_of_arrays(arrays)`

```python
def _write_temp_wavs(arrays):
    paths = []
    for array in arrays:
        with tempfile.NamedTemporaryFile(suffix='.wav', delete=False) as f:
            paths.append(f.name)
        save_wav(array, paths[-1])
    return paths


def peaks_of_arrays(arrays):
    paths = _write_temp_wavs(arrays)
    try:
        return get_peaks_batch(paths)
    finally:
        for p in paths:
            os.unlink(p)
```

`shazamio_core.Recognizer.recognize_path()` only takes a file path, not an
in-memory array — there's no way to hand it raw samples directly. So any
time the code wants the real recognizer's opinion of some array that only
exists in memory (a suppressed tile, an attacked tile), it has to round-trip
through a temp `.wav` file first. `_write_temp_wavs` does that for a whole
list of arrays at once; `peaks_of_arrays` wraps it with a `try`/`finally`
so the temp files always get deleted even if `get_peaks_batch` raises.

### `get_chunks_peaks(path, spans)`

```python
def get_chunks_peaks(path, spans):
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
```

This answers a specific question: "what does the real recognizer think of
*this particular ~10s region* of a longer file, on its own?" `recognize()`
always centres its analysis on whatever duration it's handed — so to see
region `[start_s, end_s)` of the carrier in isolation rather than as part
of the whole file, that region has to be cut into its *own* clip first
(`audio[start_ms:end_ms]`, pydub slicing is millisecond-indexed, hence the
`*1000`). Because each `span` here is exactly `period_s` (10s) long, that
clip's own centred window covers the *entire* clip — so the peaks
returned really are "what the real client sees for this tile," not an
approximation. `spoof.py` calls this once with every tile's span in one
batched list, rather than once per tile.

### `build_tile_grid(duration_s, anchor_s, period_s=10.0)`

```python
def build_tile_grid(duration_s, anchor_s, period_s=10.0):
    starts = {anchor_s}
    cursor_s = anchor_s - period_s
    while cursor_s >= -1e-6:
        starts.add(max(cursor_s, 0.0))
        cursor_s -= period_s
    cursor_s = anchor_s + period_s
    while cursor_s + period_s <= duration_s + 1e-6:
        starts.add(cursor_s)
        cursor_s += period_s
    return sorted((start_s, start_s + period_s) for start_s in starts
                  if -1e-6 <= start_s and start_s + period_s <= duration_s + 1e-6)
```

Lays non-overlapping `period_s`-long tiles across `[0, duration_s]`,
anchored at `anchor_s` and walking outward in both directions:

- `starts` begins as just `{anchor_s}` — the one tile guaranteed to exist.
- The first `while` loop walks backward (`anchor_s - period_s`,
  `anchor_s - 2*period_s`, ...) adding each start, clamped to `0.0`, as
  long as it's still `>= 0` (the `-1e-6` is float-rounding slack, not a
  real negative tolerance). It does **not** add a short leftover tile if
  the last step would go negative — that's the "whatever's left over stays
  untouched" behaviour.
- The second `while` loop walks forward the same way, but only adds a
  start if a *full* tile (`cursor_s + period_s`) still fits inside
  `duration_s` — so the leftover at the far end is also left bare rather
  than padded with a short tile.
- The final comprehension turns the set of start times into sorted
  `(start, start+period_s)` pairs, filtering out anything that doesn't
  fully fit (belt-and-suspenders given the loops above already enforce
  this).

With `anchor_s = 0.0` (`--tile-anchor start`) this degenerates to the
simple case: tiles `[0,10), [10,20), ...` with one short leftover at the
very end. With `anchor_s` equal to the carrier's own real analysis window
start (`--tile-anchor center`) it grows symmetrically outward from that
window, which is why that mode can leave untouched gaps at *both* ends on
short files.

### `stft(samples)` / `istft(spectrum, length)`

```python
def stft(samples):
    _, _, spectrum = scipy_stft(samples, fs=SAMPLE_RATE, window='hann', nperseg=FFT_SIZE,
                                 noverlap=FFT_SIZE - HOP_SIZE, boundary='zeros', padded=True)
    return spectrum


def istft(spectrum, length):
    _, samples = scipy_istft(spectrum, fs=SAMPLE_RATE, window='hann', nperseg=FFT_SIZE,
                              noverlap=FFT_SIZE - HOP_SIZE, boundary=True)
    return samples[:length].astype(np.float32)
```

Thin wrappers around `scipy.signal.stft`/`istft`, pinned to the constants
above (`nperseg=FFT_SIZE`, hop = `nperseg - noverlap` = `HOP_SIZE`) so every
notch mask built from `stft()`'s output lines up bin-for-bin and
frame-for-frame with the coordinates `recognize()` reports. `istft` trims
the result back to the original sample count with `[:length]`, since
`scipy`'s inverse can pad a few samples past the original length depending
on window/hop alignment.

### `Tile` and `suppress_carrier_chunks(y_carrier, tiles, notch_bins_radius, notch_time_radius_s, floor, margin_s=0.5)`

```python
@dataclass(frozen=True)
class Tile:
    start_s: float
    end_s: float
    carrier_peaks: list[Peak]
```

A `Tile` is one ~10s slice of the carrier plus the real carrier peaks
`recognize()` reports for that slice on its own (`get_chunks_peaks`'s
output, paired up with each slice's own `(start_s, end_s)`). Suppression
erases exactly `carrier_peaks`; injection re-stamps the target's peaks
starting at `start_s`. Earlier versions of this project threaded a tuple
`(window_start_s, window_end_s, peaks)` through every function instead —
`tile.carrier_peaks` instead of unpacking a 3-tuple every time a tile gets
passed around.

This is suppression — the "erase the carrier's own stars" step. Line by
line:

```python
spectrum = stft(y_carrier)
n_freq_bins, n_time_frames = spectrum.shape
gain = np.ones((n_freq_bins, n_time_frames), dtype=np.float64)
notch_radius_frames = max(1, int(round(notch_time_radius_s * SAMPLE_RATE / HOP_SIZE)))
```

One STFT of the *entire* carrier (not per-tile — tiles never overlap, so
one pass is both correct and cheaper than re-transforming per tile). `gain`
starts as an all-ones mask the same shape as the spectrum — multiplying by
it later is a no-op everywhere except where it gets set to `floor`.
`notch_radius_frames` converts the time radius from seconds to a frame
count using the same `SAMPLE_RATE/HOP_SIZE` scale factor as everywhere
else; `max(1, ...)` guarantees at least the peak's own frame gets notched
even if `notch_time_radius_s` rounds to under one frame.

```python
n_notched = 0
for tile in tiles:
    clip_lo_frame = max(0, seconds_to_frame(tile.start_s - margin_s))
    clip_hi_frame = min(n_time_frames, seconds_to_frame(tile.end_s + margin_s))

    for peak in tile.carrier_peaks:
        freq_bin = hz_to_bin(peak.hz)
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
```

`seconds_to_frame(t_s)` (`int(round(t_s * SAMPLE_RATE / HOP_SIZE))`) and
`hz_to_bin(hz)` (`int(round(hz / HZ_PER_BIN))`) are two module-level
one-liners that write down that scale factor exactly once; everywhere a
time or frequency needs to become a frame or bin index, it goes through
one of these two instead of the formula getting retyped inline (this
function alone used to write `int(round(... * SAMPLE_RATE / HOP_SIZE))`
four separate times — easy for one of the four to quietly drift if the
grid constants ever changed). For every tile:

- `clip_lo_frame`/`clip_hi_frame` bound how far any notch from *this tile's*
  peaks is allowed to reach, in absolute frame coordinates, padded by
  `margin_s` (0.5s) past the tile's own edges. In practice this rarely
  binds, since `notch_radius_frames` (built from a ~0.10s default) is far
  smaller than the 0.5s margin — it exists as a safety bound against a
  pathological peak right at a tile's edge reaching arbitrarily far into
  neighboring, possibly-untiled audio, not as a parameter that meaningfully
  shapes the result day to day.
- For each `peak`, `freq_bin` converts its `hz` to a bin index. `center_
  frame` converts its time — `peak.sec` is relative to *its own tile's*
  start, so it has to be added to `tile.start_s` first to get an absolute
  carrier-file time before converting to a frame index.
- The innermost loop walks `±notch_bins_radius` bins around `freq_bin`
  (skipping any that fall outside the spectrum's valid range), and for
  each one, zeroes `gain` across `±notch_radius_frames` around
  `center_frame` — clipped to this tile's `[clip_lo_frame, clip_hi_frame)`
  bound. `if notch_lo_frame < notch_hi_frame` guards against the clip
  collapsing the range to nothing (which can't currently happen given the
  margin, but costs nothing to guard).
- `floor` (the value notched cells get set to) **must be exactly `0.0`** —
  see the [notch-floor flag](#cli-flags) below for why a nonzero floor
  doesn't actually suppress anything.

```python
spectrum_suppressed = spectrum * gain
y_suppressed = istft(spectrum_suppressed, length=len(y_carrier))
return y_suppressed, n_notched, spectrum, gain
```

Apply the mask, invert back to a waveform, and hand back **four** things —
not just the suppressed audio and a peak count, but the literal
pre-suppression `spectrum` and the literal `gain` array too. Those last two
exist purely so `report.py` can slice the *exact* arrays the algorithm
used when drawing the suppression plots, instead of re-running the STFT on
cropped audio and diffing two independently-windowed results — re-windowing
at a crop boundary leaks energy in a way the real notch never does, so an
earlier version of the plots could show "gain applied" in places that
weren't real.

### `synthesize_target_bursts(target_peaks, total_len_samples, gain, placement_offsets_s)`

This is injection — the "stamp the target's stars in" step, repeated once
per tile via `placement_offsets_s`.

```python
if np.isscalar(placement_offsets_s):
    placement_offsets_s = [placement_offsets_s]
y_injected = np.zeros(total_len_samples, dtype=np.float64)
burst_len = FFT_SIZE
half_burst = burst_len // 2
window = np.hanning(burst_len)
t_axis = np.arange(burst_len) / SAMPLE_RATE
```

Each burst is exactly `FFT_SIZE` (2048) samples long — one analysis
window's worth, 128ms at 16kHz — Hann-windowed (`window`) so its edges taper
to zero instead of clicking. `y_injected` accumulates every burst from
every tile into one full-length buffer.

```python
hz_values = np.array([p.hz for p in target_peaks], dtype=np.float64)
secs = np.array([p.sec for p in target_peaks], dtype=np.float64)
tones = np.sin(2 * np.pi * np.outer(hz_values, t_axis)) * window
```

Built once, vectorised: `np.outer(hz_values, t_axis)` is an
`(n_peaks, burst_len)` matrix where row `i` is `hz_values[i] * t_axis`;
`sin(2*pi * that)` turns every row into a pure sine at that peak's own
frequency, and multiplying by `window` applies the same Hann taper to every
row at once. A peak's tone depends only on its own `hz`, not on which tile
it gets stamped into — so this builds every distinct tone exactly once and
every tile below just reuses a row of `tones`, instead of resynthesising
`sin()` from scratch once per peak *per tile*.

```python
for placement_offset_s in placement_offsets_s:
    centers = np.round((placement_offset_s + secs - REPORT_DELAY_S) * SAMPLE_RATE).astype(np.int64)
    for tone, center in zip(tones, centers):
        burst_lo, burst_hi = center - half_burst, center - half_burst + burst_len
        clip_lo, clip_hi = max(0, burst_lo), min(total_len_samples, burst_hi)
        if clip_lo >= clip_hi:
            continue
        y_injected[clip_lo:clip_hi] += tone[clip_lo - burst_lo:clip_hi - burst_lo]
```

For every tile's start time (`placement_offset_s`), every target peak gets
re-stamped at `placement_offset_s + sec`, where `sec` is the peak's time
*within the target's own fingerprint*. The `- REPORT_DELAY_S` is a fixed,
empirically-measured correction: a burst placed at sample-time `T` gets
*reported back* by the real encoder at `T + REPORT_DELAY_S` (0.056s = 7
STFT frames of 8ms — found by injecting a test tone and comparing its
placed time against what `recognize()` decoded for it; the frequency
always matched exactly, only the timestamp had this fixed shift, likely
from internal buffering in the encoder). Placing the burst this much
*earlier* makes it get reported at the *correct* target timestamp. The
`burst_lo`/`burst_hi`/`clip_lo`/`clip_hi` dance just clips the burst's
window to the valid sample range (a burst near sample 0 or near the very
end of the file would otherwise index out of bounds) and adds the clipped
slice into the accumulator.

```python
peak_amp = np.max(np.abs(y_injected))
if peak_amp > 0:
    y_injected = y_injected / peak_amp * gain / 32768.0
return y_injected
```

All bursts across the whole file get peak-normalised together as one
batch, then scaled to `gain` (an int16-scale number, default 32000) and
divided by `32768.0` to land back in the float `[-1,1]` domain everything
else works in. Because this is **one global scale for every burst**, the
quietest burst ends up exactly as loud relative to its own cell as the
loudest one — see the
[FAQ](#can-the-injected-noises-be-made-quieter) for what that costs.

### `run(args)` and the stage functions it calls

`run()` itself computes nothing new — it's just the stage functions below,
called in order, with results threaded from one into the next:

```python
def run(args) -> PipelineResult:
    y_carrier, carrier_dur, y_target, target_dur = _load_carrier_and_target(args)

    carrier_window_start_s, carrier_window_end_s = analysis_window(carrier_dur)
    target_window_start_s, target_window_end_s = analysis_window(target_dur)

    tile_anchor_s = _pick_tile_anchor(args, carrier_window_start_s)
    tile_spans = build_tile_grid(carrier_dur, tile_anchor_s, args.period_s)
    covered_s = sum(end_s - start_s for start_s, end_s in tile_spans)

    target_peaks = _fingerprint_target(args)
    tiles = _fingerprint_carrier_tiles(args, tile_spans)

    y_suppressed, n_notched, carrier_spectrum, gain_mask = suppress_carrier_chunks(
        y_carrier, tiles, args.notch_bins_radius, args.notch_time_radius_s, args.notch_floor)
    suppression_results = _measure_suppression(y_carrier, y_suppressed, tiles)

    placement_offsets_s = [tile.start_s for tile in tiles]
    y_injected = synthesize_target_bursts(target_peaks, len(y_suppressed), args.gain, placement_offsets_s)

    y_attacked, peak_amplitude, clipped = _mix_and_save(y_suppressed, y_injected, args.out)
    chunk_results = _verify_output(y_attacked, tiles, target_peaks, suppression_results)

    return PipelineResult(y_carrier=y_carrier, carrier_dur=carrier_dur, ...)
```

An earlier version of this function inlined every step itself — load,
locate the window, build the grid, fingerprint, suppress, measure,
inject, mix, verify — as roughly 80 lines in one body, with every
intermediate value passed forward as a loose tuple. The logic was
identical to what's below, just harder to skim: there was no single point
where you could read "what are the stages" without reading the whole
function. Pulling each stage out into its own small, named function (all
of them private — leading underscore, only called from `run()`) means
`run()` itself reads like a table of contents.

What each stage does:

- **`_load_carrier_and_target(args)`** — `load_16k_float` on both files.
  Both decoded/normalised identically.
- **analysis windows** — where the real client would centre its ~10s
  window for each file's own duration, straight from `analysis_window()`.
  The carrier one feeds tile-grid anchoring next; the target one is purely
  informational (it tells you which slice of the target file
  `target_peaks` below actually came from).
- **`_pick_tile_anchor(args, carrier_window_start_s)`** — `0.0` for
  `start` mode, the carrier's own real analysis window start for `center`
  mode. Feeds straight into `build_tile_grid`.
- **`_fingerprint_target(args)`** — `get_peaks(args.target)`. The target's
  real fingerprint, ground truth, straight from the Rust recognizer. This
  is the one and only place target audio gets read by the real
  recognizer; everything injected later comes from this list of peaks,
  never from the target's waveform.
- **`_fingerprint_carrier_tiles(args, tile_spans)`** — `get_chunks_peaks`
  in one batched call, zipped back up into a `Tile` per span.
- **`suppress_carrier_chunks(...)`** — described above. Returns
  `(y_suppressed, n_notched, carrier_spectrum, gain_mask)`. `y_suppressed`
  is the carrier's audio post-suppression — what later gets the target
  bursts mixed into it, and the basis of the actual audio in `--out`.
  `n_notched` is just a count, for the console summary. `carrier_spectrum`
  and `gain_mask` aren't needed to produce `--out` at all; they're handed
  back purely so `report.py` can plot the literal pre/post arrays the
  algorithm used, instead of re-running the STFT on a cropped tile and
  diffing two independently-windowed results (which leaks energy at the
  crop boundary and makes the plots lie about where gain was actually
  applied).
- **`_measure_suppression(y_carrier, y_suppressed, tiles)`** — crops each
  tile out of the carrier before and after suppression, re-runs the real
  recognizer on every suppressed tile to confirm the original carrier
  peaks are actually gone (not assumed gone because the maths says so), and
  measures how much loudness survived. Returns one `SuppressionResult` per
  tile.
- **injection** — `synthesize_target_bursts`, one placement offset per
  tile (`tile.start_s`), described above.
- **`_mix_and_save(y_suppressed, y_injected, out_path)`** — mixes the
  bursts onto the *suppressed* carrier (never the original), pulls the
  signal down to 0.95 peak if the mix would otherwise clip past 0.98, and
  writes `--out` to disk. This is the point the deliverable file actually
  gets written.
- **`_verify_output(y_attacked, tiles, target_peaks, suppression_results)`**
  — crops the *final* attacked output per tile, runs it through the real
  recognizer one more time, and scores it against two references:
  `overlap(attacked_peaks, target_peaks)` (how much of the target's
  fingerprint actually shows up — want high) and
  `overlap(attacked_peaks, tile.carrier_peaks)` (how much of the
  *original* carrier's own fingerprint for that tile is still detectable —
  want near zero). Returns one `ChunkResult` per tile, with `live_match`
  left as `None` — that field only gets filled in by `report.py` if
  `--live-test` actually runs.

```python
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
    carrier_spectrum: np.ndarray
    gain_mask: np.ndarray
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
    stft: Callable = None
    seconds_to_frame: Callable = None
    hz_to_bin: Callable = None
```

Everything `report.py` needs, in one object — including arrays that
aren't strictly needed to produce `--out` on their own (`carrier_spectrum`,
`gain_mask`, `y_injected`) but exist so the plots can show the literal
data the algorithm worked with, not a re-derived approximation of it. The
old version of `run()` returned a plain dict with the same information
(`r['carrier_dur']`, `r['chunks_with_peaks']`, `r['y_inj']`, ...) — a
dataclass instead means `report.py` writes `r.carrier_dur`, and a typo'd
field name fails at the point of the typo instead of returning `None` and
failing somewhere downstream that's harder to trace back. It also means
the old `tile_grid` (just spans) and `chunks_with_peaks` (spans + peaks)
fields, which always held the same tiles split across two redundant
lists, collapse into the one `tiles` list `PipelineResult` actually
carries.

### `parse_args()` / `main()`

`parse_args()` is a flat `argparse` definition — every flag is documented
in the [CLI flags](#cli-flags) table below rather than duplicated here.
`main()` is four lines: parse args, clear/create the plots dir if
`--plots` was passed, print the verbose banner if `--verbose` was passed,
run the algorithm, hand the result to `report.render()`. `spoof.py` itself
never decides what "good" looks like or writes a single byte of narration —
that's entirely `report.py`'s job.

---

## `report.py` — narration and plots

`report.py` is deliberately *not* "the algorithm" — `spoof.py` would
produce the exact same `spoofed.wav` with this entire module deleted. What
it does:

- **`Logger`** — a small class wrapping `print()` with timestamps, colour,
  section headers, and progress bars, gated by a single `enabled` flag that
  `render()` sets from `--verbose`. `_force_log()` is a context manager
  that temporarily re-enables it regardless of `--verbose`, used around the
  final summary and the live-API test — both are either the entire point
  of running the tool or an expensive opt-in network call, so neither
  should be silenced by default quiet mode.
- **`render(result, args)`** — walks through the `PipelineResult` that
  `spoof.run()` returned, in the same order the algorithm actually
  executed, printing a narrated section for each step and (if `--plots`
  was passed) calling the matching plot function. This is also the one
  place that decides what counts as "good" — `GOOD_TARGET_PCT`/
  `GOOD_CARRIER_PCT` aren't arbitrary, they're the overlap percentages
  that were observed to actually produce solid `--live-test` matches when
  this was tested against the real API.
- **`_run_live_test(...)`** — only called if `--live-test` is passed; the
  one function in the whole codebase that makes a network call, via
  `shazamio.Shazam.recognize()` (a *different* code path than
  `peaks.py`'s local signature extraction — this one actually round-trips
  to Shazam's servers).
- **The plot functions** — one or two per pipeline stage; see below.

## What the plots show

Written to `--plots-dir` (`plots/` by default) only when `--plots` is
passed — without it, no matplotlib work happens at all. All of this is
implemented in `report.py`, called from `spoof.py`'s `main()`; `spoof.py`
itself never imports matplotlib or touches a plotting call directly. One
diagram per pipeline stage, in order, plus two "mechanism" close-ups.

Every panel below is drawn from the literal arrays the algorithm actually
produced (the real gain mask, the real injected-only waveform, the real
decoded peaks) — not recomputed approximations. An earlier version of
`04`/`05` re-ran the STFT on each tile's cropped audio on both sides of a
step and subtracted the two images to show "what changed." That's only an
approximation: re-windowing at a crop boundary leaks energy across nearby
bins in a way the real notch/injection never does, so the old diff could
show "gain applied" or "energy added" in places that were really just
edge artifacts. The current versions slice the one real array instead.

**`00_pipeline_overview.png`** — a flowchart of all nine stages, each box
annotated with this specific run's own numbers (peak counts, coverage %,
gain, notch radius, average target/carrier overlap). Read this first.

![00 pipeline overview](plots/00_pipeline_overview.png)

**`01_timeline_and_tile_grid.png`** — two timeline bars. Top is the
carrier: coloured blocks for every tile, nothing else. Any gap between the
blocks and the bar's edges is carrier audio that's completely untouched —
this is the plot that makes the "why does it only start partway in" thing
from the FAQ obvious, and the one to check after switching
`--tile-anchor`. Bottom bar is the target's own analysis window — the only
slice of the target whose real peaks get reproduced.

![01 timeline and tile grid](plots/01_timeline_and_tile_grid.png)

**`02_target_real_fingerprint.png`** — the target's spectrogram with its
real peaks scattered on top, coloured by band. The literal ground-truth
star chart everything else is trying to recreate. If it looks sparse,
that's just what the target sounds like to Shazam.

![02 target real fingerprint](plots/02_target_real_fingerprint.png)

**`03_carrier_real_fingerprints.png`** — one spectrogram per tile with that
tile's own real peaks on top, i.e. exactly what's about to get suppressed.

![03 carrier real fingerprints](plots/03_carrier_real_fingerprints.png)

**`04_suppression.png`** — before / after / gain-mask, three panels per
tile. The third panel is the literal binary gain array
`suppress_carrier_chunks()` built, sliced to that tile's frames — red where
it hard-zeroed a bin, grey everywhere else. It should look like sparse
little red dots. If it looks like thick bands or stripes instead, the
notch radius is probably too wide and is killing audible content for no
reason.

![04 suppression](plots/04_suppression.png)

**`04b_suppression_mechanism.png`** — one real carrier peak, zoomed in
close enough to see individual bins and frames, with the exact ±bins ×
±seconds notch box drawn on top, plus a 1D magnitude-vs-frequency slice
through the peak's own time frame. That last panel is the direct proof
that the notch is a hard zero — the line actually touches 0, it's not just
turned down — which is why partial attenuation (a nonzero `--notch-floor`)
wouldn't work: the same sample would still be the local max, just quieter.

![04b suppression mechanism](plots/04b_suppression_mechanism.png)

**`05_injection.png`** — suppressed carrier / the injected signal itself /
final attacked, three panels per tile. The middle panel is `y_inj`'s own
spectrogram, not a derived diff, with the target peaks scattered at the
time they're actually placed (`sec - report_delay_s`) — that's where the
burst's energy really sits, ~56ms earlier than the timestamp the peak is
later reported at.

![05 injection](plots/05_injection.png)

**`05b_injection_mechanism.png`** — one synthesised burst, zoomed in: its
waveform in time (with the placed-time vs. reported-time gap drawn as an
arrow, labelled with the measured `report_delay_s` offset) and its own
spectrum (with a line at the target's exact `hz`, showing the burst's
frequency lands on it precisely).

![05b injection mechanism](plots/05b_injection_mechanism.png)

**`06_verification.png`** — the actual verdict, per tile. Left chart:
target fingerprint reproduced vs. original carrier fingerprint still
surviving, the two numbers the whole thing lives or dies on. Right chart:
carrier RMS retained (how much loudness survived suppression), annotated
with the live-API result if `--live-test` ran.

![06 verification](plots/06_verification.png)

**`07_waveforms.png`** — carrier, attacked output, and the difference
between them, stacked, over the whole file, with tile boundaries shaded.
Title reports overall SNR of the perturbation against the carrier — how
loud the attack is relative to the song hiding it.

![07 waveforms](plots/07_waveforms.png)

## Files

| File | What it does |
|---|---|
| `spoof.py` | The algorithm. Audio I/O, STFT/ISTFT, tiling, suppression, injection. No printing, no plotting, no network. |
| `peaks.py` | Ground truth — wraps the real compiled `shazamio_core` recognizer and decodes the exact signature it produces. |
| `report.py` | Everything that isn't the algorithm: console output, the diagnostic plots, the optional live-API check. |

The split's deliberate — `spoof.py` is "what the attack actually does,"
independent of how it gets narrated or drawn.

## CLI flags

```bash
python3.11 spoof.py --carrier carrier.mp3 --target target.mp3 --out spoofed.wav
```

| Flag | Default | What it does |
|---|---|---|
| `--carrier` | required | The song that should stay audible. |
| `--target` | required | The song you want it to be identified as. |
| `--out` | `spoofed.wav` | Output path. |
| `--verbose` | off | Print the full step-by-step narration of every stage instead of just the final summary. |
| `--plots` | off | Render the diagnostic plots into `--plots-dir`. Without it, no matplotlib work happens at all. |
| `--plots-dir` | `plots` | Where plots go when `--plots` is passed. |
| `--notch-bins-radius` | `2` | Frequency bins on either side of a carrier peak that get zeroed. |
| `--notch-floor` | `0.0` | Gain inside a notch. Has to stay `0.0` — partial attenuation doesn't stop the same sample from being the local max, so the peak just comes back. |
| `--notch-time-radius-s` | `0.10` | How much time around each carrier peak gets zeroed. Smaller leaves more of the carrier audible but risks not fully killing the peak. |
| `--gain` | `32000` | Injected burst amplitude (int16 scale). Lower is quieter, but below ~8000 on tested pairs the signature gets ambiguous and can resolve to a random unrelated track instead. |
| `--period-s` | `10.0` | Tile length in seconds. Matches the real client's window — change this and the "10s slice = its own full window" ground-truth trick stops holding. |
| `--tile-anchor` | `start` | `start` anchors tile 0 at exactly `[0, period_s]`, so a live phone listening from the start of playback is never caught by an untouched leading sliver — only one leftover gap remains, at the very end. `center` instead anchors on the one verified whole-file `recognize()` window, guaranteeing that window falls inside one tile, at the cost of leaving up to `period_s` of untouched carrier at **both** ends on short files. |
| `--live-test` | off | Hits the real Shazam API for the whole file and every tile. Rate-limited, the only non-local step. |

## FAQ

**What actually gets sent to Shazam, my audio?**
No. `recognize()` never uploads raw audio — it builds a compact signature
on-device first and only that goes over the wire. `peaks.py` taps into
that local signature step directly; no Shazam server is involved unless
`--live-test` is passed.

**Why does the output have weird clicky/beepy noises in it?**
Those are the injected tone bursts. Each one is a short, pure, narrowband
tone — all its energy in one tiny time/frequency cell — sitting on top of
a broadband, smoothly-varying music carrier. A narrowband transient like
that reads as way more "clicky" to the ear than the same energy spread
across a wide band, even at a lower raw amplitude. It's a perceptual
thing about concentration, not really about loudness.

**Can the injected noises be made quieter?** <a name="can-the-injected-noises-be-made-quieter"></a>
To a point, and the limit is tied to how Shazam decides something counts
as a peak, not some arbitrary safety margin.

Peak-picking just needs a point to be the local max in its own tiny cell,
not louder than the whole song — so in theory a burst only has to beat
whatever's left in that cell after suppression zeroed the carrier's own
peak there. That's real headroom, in principle.

In practice this codebase uses one global `--gain` for every burst in the
file, normalised together before scaling (see `synthesize_target_bursts`
above), so the quietest burst ends up exactly as loud relative to its own
cell as the loudest one. Empirically, going below about `--gain 8000`
(roughly 24% of full scale) on tested pairs starts producing an
*ambiguous* signature — not "no match," a wrong one — because leftover
carrier energy, spectral leakage between STFT frames, and reverb bleeding
from neighboring frames start competing with the burst for local-max
status. Below that, Shazam can report some random unrelated track instead
of the target.

Getting meaningfully quieter than that would mean making each burst's
amplitude adaptive to whatever's left in its own cell, instead of one
number for the whole file. That's a real algorithm change, not a flag.

**Why do the noises only start partway through the file and stop before the end?**
Because the tile grid (`build_tile_grid`, see above) only covers whole
10-second tiles. With `--tile-anchor center`, the grid grows outward from
the one verified whole-file window rather than from the file's edges, so
whatever's under one full period before reaching either edge stays
completely untouched — on a short file that can be most of the track
outside one ~10s window. The default `--tile-anchor start` instead anchors
at `0.0`, so the only leftover gap is at the very end.
`01_timeline_and_tile_grid.png` shows this directly: any gap between the
tile blocks and the carrier bar's edges is unmodified audio.

**How do I fix that?**
Already the default (`--tile-anchor start`). If you've explicitly set
`--tile-anchor center` for some other reason, switching back to `start`
moves the only leftover gap to the very end of the file instead of up to a
full `--period-s` of dead space at *both* ends. The tradeoff: the one tile
a plain whole-file `recognize()` call is guaranteed to land on cleanly is
no longer guaranteed to line up with a tile boundary under `start` — it
might straddle two.

**Does tiling work if a listener's mic doesn't line up with the 10-second boundaries?**
Mostly, with one caveat. Each tile independently repeats the same full
copy of the target's pattern from its own start time. A capture window
landing entirely inside one tile sees a clean copy. One that straddles the
boundary between two tiles sees a spliced version instead — second half of
one tile's pattern, first half of the next. This hasn't been verified
against the real recognizer the way exactly-aligned tiles have (the
built-in check only tests tiles at their true boundaries) — it's a known
limitation of tiling in general, not something `--tile-anchor` introduces.

**Why a Rust extension instead of just reimplementing the algorithm in Python?**
Because shazamio's own pure-Python version (`algorithm.py`) has a dead
branch (`elif 5500 < hz <= 5500`, which can never be true) that silently
drops the whole 3500-5500Hz band — about 38% of a typical track's peaks.
An earlier version of this project tuned against that broken model, got
"100%" reproduction against its own wrong ground truth, and still got zero
real matches. `shazamio.recognize()` doesn't call that Python code at all
— it calls the compiled `shazamio_core` extension. `peaks.py` taps that
real path directly so every number in this project reflects what Shazam's
client actually computes.

**Why does a burst placed at time T get reported at a different time?**
Measured by hand against the real encoder: a burst injected at time `T`
comes back in the decoded signature at `T + 0.056s` (7 STFT frames of 8ms
each). Frequency always matched exactly, only the timestamp had this fixed
offset — probably from internal buffering in the encoder.
`synthesize_target_bursts()` just places every burst that much earlier to
cancel it out — see the function's walkthrough above.

**Will this break if Shazam changes their algorithm?**
Maybe — the ground truth here is tied to the specific behaviour of the
installed `shazamio_core` build (window length, centring, the 0.056s
delay, band definitions). If any of that changes server- or client-side,
the tuned constants would need re-measuring, though the overall approach —
find real peaks, suppress them, inject target peaks, tile across the real
window — should still apply.

**What does "SNR" mean in the last plot?**
Signal-to-noise ratio of the perturbation against the original carrier:
`20 * log10(carrier_rms / difference_rms)`, where "difference" is
everything suppression + injection added or removed. Higher dB means the
attack is quieter relative to the song; lower (or negative) means it's
about as loud as, or louder than, the carrier itself.

## Glossary

- **Spectrogram** — audio as (time, frequency, energy); the image version
  of a sound.
- **STFT** — the maths that turns a waveform into a spectrogram: cut it into
  short overlapping windows, Fourier-transform each, stack the results.
- **ISTFT** — the inverse, turns a spectrogram back into a waveform.
- **Bin** — one frequency row of a spectrogram. At 16kHz / 2048-point FFT,
  each bin is 7.8125 Hz wide.
- **Frame / hop** — one time column. Here, 128 samples (8ms) apart.
- **Peak / local maximum** — a point louder than its immediate neighbors —
  the only kind of point Shazam's fingerprint records.
- **Signature** — the compact list of peaks the client builds locally and
  sends to Shazam; never raw audio.
- **Carrier** — the song that should stay audible to a human.
- **Target** — the song you want the fingerprint to resolve to.
- **Tile** — one ~10s slice of the carrier, suppressed and injected on its
  own.
- **Suppression** — zeroing the carrier's own peaks so they stop getting
  detected.
- **Injection** — adding synthesised tones at the target's coordinates so
  they start getting detected instead.

## Limitations

This is a research/educational tool for poking at how robust acoustic
fingerprinting actually is against targeted adversarial input. Use it only
on audio you own or have explicit rights to test with. Results depend on
the specific carrier/target pair, the installed `shazamio_core` build, and
Shazam's server-side matching — which is proprietary and not fully
reproducible offline. `--live-test`, or an actual phone, is the only real
confirmation that a given output works against the live service.
