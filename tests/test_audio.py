"""The mic speech filter: clicks and short noises must not get through."""

import math

import numpy as np

from pitchside.audio import FRAME_BYTES, MIC_RATE, SpeechGate, level_from_pcm


def frames(signal: np.ndarray) -> list[bytes]:
    pcm = signal.astype(np.int16).tobytes()
    return [pcm[i:i + FRAME_BYTES] for i in range(0, len(pcm), FRAME_BYTES)]


def click_train(seconds=2.0, per_second=5):
    """Controller-style clicks: 5 ms bursts, a few times a second."""
    n = int(seconds * MIC_RATE)
    sig = np.zeros(n)
    rng = np.random.default_rng(1)
    for start in range(0, n, MIC_RATE // per_second):
        sig[start:start + 80] = rng.normal(0, 12000, size=min(80, n - start))
    return np.clip(sig, -32000, 32000)


def loud_voice_like(seconds=1.0):
    t = np.arange(int(seconds * MIC_RATE)) / MIC_RATE
    sig = sum(np.sin(2 * math.pi * 140 * k * t) / k for k in range(1, 12))
    sig *= 0.6 + 0.4 * np.sin(2 * math.pi * 4 * t)  # syllable rhythm
    return sig / np.abs(sig).max() * 9000


def run(gate, signal):
    out = b"".join(gate.process(f) for f in frames(signal))
    return np.frombuffer(out, dtype=np.int16)


def test_clicks_come_out_as_silence():
    for use_vad in (True, False):
        gate = SpeechGate("strong")
        if not use_vad:
            gate.vad = None  # loudness-only fallback
        out = run(gate, click_train())
        assert not gate.open
        assert np.count_nonzero(out) == 0


def test_sustained_sound_gets_through_with_its_start():
    gate = SpeechGate("strong")
    gate.vad = None  # loudness only, so the test doesn't depend on the speech model
    sig = np.concatenate([np.zeros(MIC_RATE // 2), loud_voice_like(1.0), np.zeros(MIC_RATE)])
    out = run(gate, sig)
    assert np.count_nonzero(out) > 0.8 * MIC_RATE  # most of the second of sound
    # the 300 ms before the filter opened is included, so the output is a bit longer
    assert len(out) >= len(sig) - 480
    assert not gate.open  # closes again after the silence


def test_quiet_background_noise_is_filtered():
    gate = SpeechGate("strong")
    gate.vad = None
    rng = np.random.default_rng(2)
    out = run(gate, rng.normal(0, 60, size=MIC_RATE * 2))  # about -55 dBFS hiss
    assert np.count_nonzero(out) == 0


def test_filter_off_passes_everything():
    gate = SpeechGate("off")
    sig = click_train()
    out = run(gate, sig)
    assert np.array_equal(out, sig.astype(np.int16))


def test_level_meter():
    assert level_from_pcm(bytes(960)) == 0.0
    assert 0.5 < level_from_pcm(loud_voice_like(0.03).astype(np.int16).tobytes()) <= 1.0
