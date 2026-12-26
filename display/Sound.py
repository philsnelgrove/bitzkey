"""The app's sounds, made here rather than read from files, as the C++ version's.

The sound of a button pressed: a quarter-second click and beep. Every button's label is drawn through draw_label, which
notes where the button lies on the window; a left press on any button of the frame last shown plays it, whichever screen
is open. Screens fetch their events through events() and show their frames through show_frame() so that it can.

The Bitzkeys' calls: each of the five, and the alert, its own short voice, heard from the map when zoomed in close."""
from __future__ import annotations

import math
import struct

import pygame as pg

from tools.Brain import ALERT_CALL, CALLS, FIRST_CALL, SILENT
from tools.Genome import TRAIT_MAX

RATE = 44100
LENGTH = 0.25    # seconds
PITCH = 1600.0   # the beep's, in hertz
VOICES = 12      # sounding at once at most: the click, and the calls
SHORTENED = 6.0  # each of the five sounds a sixth as long as it was, so a whole call fits a turn
GAP = 0.012      # seconds between one sound of a call and the next

_sound: pg.mixer.Sound | None = None
_calls: dict[tuple[int, int], pg.mixer.Sound] = {}  # each voice's sound of each call
# Each species calls with the same five sounds in its own voice: grazers as they were, omnivores lower and fuller,
# like a moo, predators lower and rougher, like a growl. As the C++ version's.
PLAIN_VOICE, MOO_VOICE, GROWL_VOICE = 0, 1, 2
_drawing: list[pg.Rect] = []  # the buttons of the frame being drawn
_shown: list[pg.Rect] = []    # and of the one last shown


def click_sound(rate: int = RATE) -> list[float]:
    """A click, a few milliseconds of a sharp falling edge with a little noise, under a beep that sounds at once and
    dies away, the whole fading to nothing by its end so it doesn't pop."""
    samples, noise = [], 0x9E3779B9
    for index in range(int(LENGTH * rate)):
        time = index / rate
        noise = (noise * 1664525 + 1013904223) & 0xFFFFFFFF
        hiss = (noise >> 8) / (1 << 24) * 2 - 1
        click = math.exp(-time / 0.0015) * (0.7 + 0.3 * hiss)
        beep = min(1.0, time / 0.002) * math.exp(-time / 0.045) * math.sin(2 * math.pi * PITCH * time)
        fade = min(1.0, (LENGTH - time) / 0.02)
        samples.append(0.3 * (0.6 * click + beep) * fade)
    return samples


def _sweep(start: float, end: float, share: float) -> float:
    return start * (end / start) ** share


def call_sound(call: int, rate: int = RATE, voice: int = PLAIN_VOICE) -> list[float]:
    """A call's sound, as samples at a rate, at full loudness; none for silence. The alert, a sharp double yelp; then
    the five: a rising chirp, a low hoot, a warbling trill, a croak, and a falling whistle. Each rises in at once and
    fades to nothing so none pops, as the C++ version's."""
    if not SILENT < call < len(CALLS):
        return []
    length = (0.0, 0.26, 0.14, 0.32, 0.26, 0.16, 0.22)[call]
    slower = 1.0 if call == ALERT_CALL else SHORTENED  # the five a sixth as long, `time` on their old clock
    samples, phase, noise = [], 0.0, 0x2545F491 + call
    for index in range(int(length / slower * rate)):
        time = index * slower / rate
        part = time / length
        envelope, harmonics, rasp = 1.0, 0.0, 0.0
        if call == ALERT_CALL:  # two quick falling yelps
            half = part * 2 if part < 0.5 else part * 2 - 1
            pitch, envelope, harmonics = _sweep(2200.0, 1300.0, half), math.sin(math.pi * half), 0.25
        elif call == FIRST_CALL:  # a chirp, rising
            pitch, envelope = _sweep(1200.0, 2600.0, part), math.sin(math.pi * part)
        elif call == FIRST_CALL + 1:  # a hoot, low and wavering
            pitch = 380.0 * (1 + 0.03 * math.sin(2 * math.pi * 6 * time))
            envelope, harmonics = min(1.0, time / 0.04) * math.exp(-3 * part), 0.15
        elif call == FIRST_CALL + 2:  # a trill, warbling quickly
            pitch = 1800.0 * (1 + 0.06 * math.sin(2 * math.pi * 28 * time))
            envelope = math.sin(math.pi * part) * (0.55 + 0.45 * math.sin(2 * math.pi * 28 * time))
        elif call == FIRST_CALL + 3:  # a croak, rough and low
            pitch = _sweep(260.0, 200.0, part)
            envelope, harmonics, rasp = min(1.0, time / 0.01) * math.exp(-2.5 * part), 0.6, 0.35
        else:  # a whistle, falling
            pitch, envelope = _sweep(2600.0, 1300.0, part), math.sin(math.pi * part)
        if voice == MOO_VOICE:  # the same sound, low, full and swelling, as a moo
            pitch = max(110.0, pitch * 0.4) * (1 + 0.12 * math.sin(math.pi * part))
            envelope = math.sqrt(max(0.0, envelope))
            harmonics, rasp = max(harmonics, 0.5) + 0.3, rasp * 0.3
        elif voice == GROWL_VOICE:  # the same sound, low, rough and fluttering, as a growl
            pitch = max(90.0, pitch * 0.5)
            envelope *= 0.65 + 0.35 * math.sin(2 * math.pi * 32 * time)
            harmonics, rasp = max(harmonics, 0.6) + 0.4, max(rasp, 0.45)
        phase += 2 * math.pi * pitch / rate
        noise = (noise * 1664525 + 1013904223) & 0xFFFFFFFF
        hiss = (noise >> 8) / (1 << 24) * 2 - 1
        tone = math.sin(phase) + harmonics * (math.sin(2 * phase) / 2 + math.sin(3 * phase) / 3)
        tone = tone / (1 + harmonics) * (1 - rasp) + rasp * hiss * abs(math.sin(phase))
        fade = min(1.0, time / 0.003, (length - time) / 0.01)
        samples.append(0.5 * tone * envelope * max(0.0, fade))
    return samples


def _made(samples: list[float], channels: int) -> pg.mixer.Sound:
    frames = [int(32767 * sample) for sample in samples]
    return pg.mixer.Sound(buffer=struct.pack(f"<{len(frames) * channels}h", *(frame for frame in frames for _ in range(channels))))


def start() -> None:
    """Open the sound; with no sound to be had, buttons and calls are silent."""
    global _sound
    if _sound is not None:
        return
    try:
        if not pg.mixer.get_init():
            pg.mixer.init(frequency=RATE, size=-16, channels=2)
        rate, _, channels = pg.mixer.get_init()
        pg.mixer.set_num_channels(VOICES)
        _sound = _made(click_sound(rate), channels)
        _calls.update({(voice, call): _made(call_sound(call, rate, voice), channels)
                       for voice in (PLAIN_VOICE, MOO_VOICE, GROWL_VOICE) for call in range(SILENT + 1, len(CALLS))})
    except (pg.error, NotImplementedError):
        _sound = None
        _calls.clear()


_sequences: dict = {}  # each call's sounds one after another, made once

# Its body size sets its pitch (the user's design): the sounds as made are a size-4 animal's; each size larger
# PITCH_STEP semitones lower and slower, each smaller as much higher and quicker. As the C++ version's.
PITCH_SIZE, PITCH_STEP = 4.0, 2.0


def call_pitch(size: float) -> float:
    """How much quicker than as made a caller of this size sounds: 1 at PITCH_SIZE, below 1 larger, above 1 smaller."""
    return 2.0 ** ((PITCH_SIZE - max(0.0, min(float(TRAIT_MAX), size))) * PITCH_STEP / 12.0)


def pitched(samples: list[float], step: float) -> list[float]:
    """Samples read `step` at a time, between samples where it falls: higher and quicker above 1, lower below."""
    if step == 1.0 or not samples:
        return samples
    out, place, last = [], 0.0, len(samples) - 1
    while place < len(samples):
        at = int(place)
        between = place - at
        out.append(samples[at] + (samples[min(at + 1, last)] - samples[at]) * between)
        place += step
    return out


def call_sequence(sounds, rate: int = RATE, voice: int = PLAIN_VOICE, size: float = PITCH_SIZE) -> list[float]:
    """A call's sounds, one after another with a short gap, as samples, pitched to the caller's size. As the C++
    version's."""
    step = call_pitch(size)
    samples: list[float] = []
    for sound in sounds:
        made = call_sound(sound, rate, voice)
        if made:
            samples += pitched(made, step) + [0.0] * int(GAP * rate)
    return samples


def calls_heard(calls: list[tuple]) -> None:
    """Calls heard on the map, each (its sounds in order, how loud 0 to 1, where across the view -1 left to 1 right),
    played at once, the loudest first, as many as can sound together, each call's sounds one after another; panned
    with equal power, so each sounds as loud wherever it comes from."""
    if not _calls:
        return
    for sounds, loudness, pan, *more in sorted(calls, key=lambda heard: -heard[1]):
        sounds = (sounds,) if isinstance(sounds, int) else tuple(sounds)
        voice = more[0] if more else PLAIN_VOICE
        size = more[1] if len(more) > 1 else PITCH_SIZE
        key = (voice, size, sounds)
        if key not in _sequences and len(_sequences) < 4096:
            rate, _, channels = pg.mixer.get_init()
            samples = call_sequence(sounds, rate, voice, size)
            _sequences[key] = _made(samples, channels) if samples else None
        sound = _sequences.get(key)
        if sound is None or loudness <= 0:
            continue
        channel = pg.mixer.find_channel()
        if channel is None:
            break
        angle = (max(-1.0, min(1.0, pan)) + 1) * math.pi / 4
        loudness = min(1.0, loudness)
        channel.play(sound)
        channel.set_volume(loudness * math.cos(angle), loudness * math.sin(angle))


def button_drawn(surface: pg.Surface, button: pg.Rect) -> None:
    """A button drawn: heard, if drawn on the window."""
    if surface is pg.display.get_surface():
        _drawing.append(pg.Rect(button))


def show_frame() -> None:
    """Show the frame drawn, its buttons those a press is heard on until the next."""
    global _shown, _drawing
    pg.display.flip()
    _shown, _drawing = _drawing, []


def events() -> list[pg.event.Event]:
    """The events waiting, as pg.event.get(), a left press on a button shown sounding its click."""
    waiting = pg.event.get()
    for event in waiting:
        if (event.type == pg.MOUSEBUTTONDOWN and event.button == 1 and _sound is not None
                and any(button.collidepoint(event.pos) for button in _shown)):
            _sound.stop()  # a quick second press starts it afresh
            _sound.play()
    return waiting


# The disasters' sounds (see DROUGHT_YEARS), heard wherever the view is, as the C++ version's: a tremor's low rumble,
# and the crash of rocks as a crevasse opens or the land closes.
RUMBLE_SOUND, ROCKS_SOUND = 0, 1
_quakes: dict[int, pg.mixer.Sound] = {}


def quake_sound(sound: int, rate: int = RATE) -> list[float]:
    """A rumble: four seconds of deep noise, smoothed until only its lowest notes are left, under a 38 Hz tone that
    wavers, swelling in and dying away. Rocks: two and a half seconds of falling stone, cracks of noise, each smoothed
    by how large its stone is, dying away, thinning out as the fall ends, over a low thud."""
    rumble = sound == RUMBLE_SOUND
    length = 4.0 if rumble else 2.5
    count = int(length * rate)
    samples = [0.0] * count
    noise = (0x7F4A7C15 + sound) & 0xFFFFFFFF

    def hiss() -> float:
        nonlocal noise
        noise = (noise * 1664525 + 1013904223) & 0xFFFFFFFF
        return (noise >> 8) / (1 << 24) * 2 - 1

    low = lower = phase = peak = 0.0
    cracks = []
    if not rumble:
        time = 0.0
        while time < length - 0.3:
            cracks.append((int(time * rate), 0.3 + 0.7 * abs(hiss())))
            time += 0.01 + 0.12 * abs(hiss()) * (0.4 + time / length)
    for index in range(count):
        time = index / rate
        share = time / length
        if rumble:
            low += (hiss() - low) * (60.0 / rate)
            lower += (low - lower) * (90.0 / rate)
            phase += 2 * math.pi * 38.0 * (1 + 0.08 * math.sin(2 * math.pi * 0.7 * time)) / rate
            swell = min(1.0, time / 0.8) * (1 - share) ** 1.5 * (0.75 + 0.25 * math.sin(2 * math.pi * 2.3 * time))
            value = swell * (40 * lower + 0.35 * math.sin(phase))
        else:
            grit = hiss()
            value = 0.0
            for start, size in cracks:
                if index < start:
                    break
                since = (index - start) / rate
                if since <= 0.25:
                    value += size * math.exp(-since / (0.01 + 0.04 * size)) * grit
            low += (value - low) * (2500.0 / rate)
            phase += 2 * math.pi * 55.0 / rate
            value = low + 0.5 * math.exp(-time / 0.4) * math.sin(phase) * min(1.0, time / 0.01)
        samples[index] = value * max(0.0, min(1.0, time / 0.01, (length - time) / 0.05))
        peak = max(peak, abs(value))
    return [sample * 0.7 / peak for sample in samples] if peak > 0 else samples


def quake_heard(sound: int) -> None:
    """Played at once, wherever the view is; silent with no sound to be had."""
    if _sound is None:
        return
    try:
        if sound not in _quakes:
            rate, _, channels = pg.mixer.get_init()
            _quakes[sound] = _made(quake_sound(sound, rate), channels)
        channel = pg.mixer.find_channel(True)
        if channel is not None:
            channel.play(_quakes[sound])
    except pg.error:
        pass
