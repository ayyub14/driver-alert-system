"""
utils/alert_manager.py
──────────────────────
Manages audible and visual alert triggers.

Audio alerts are generated as WAV beeps using numpy (no external
audio files needed). Playback uses the `wave` + `subprocess` approach
so it works without pygame/pyaudio, falling back gracefully on headless servers.
"""

import io
import math
import os
import struct
import subprocess
import threading
import time
import wave
from enum import IntEnum


class AlertLevel(IntEnum):
    NORMAL  = 0
    WARNING = 1
    DANGER  = 2


# ── Tone generator ─────────────────────────────────────────────────────────────
def _make_beep_wav(freq: float, duration: float, volume: float = 0.7,
                   sample_rate: int = 44100) -> bytes:
    """Generate a pure-tone WAV as bytes (no external libraries needed)."""
    n_samples = int(sample_rate * duration)
    buf = io.BytesIO()
    with wave.open(buf, 'wb') as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        for i in range(n_samples):
            # Sine wave with short fade-in/out to avoid clicks
            fade = min(i, n_samples - i, int(sample_rate * 0.02))
            amp  = volume * (fade / max(int(sample_rate * 0.02), 1))
            amp  = min(amp, volume)
            val  = int(amp * 32767 * math.sin(2 * math.pi * freq * i / sample_rate))
            wf.writeframes(struct.pack('<h', val))
    return buf.getvalue()


# Pre-generate alert tones once
_WARN_BEEP   = _make_beep_wav(880,  0.25)   # single short beep
_DANGER_BEEP = _make_beep_wav(1200, 0.15)   # rapid higher beep x3
_YAWN_BEEP   = _make_beep_wav(660,  0.4)    # gentle lower beep


def _play_wav_bytes(wav_bytes: bytes, repeats: int = 1):
    """Play WAV bytes. Tries aplay (Linux), then paplay, then silently skips."""
    for _ in range(repeats):
        for player in ('aplay', 'paplay', 'afplay'):
            try:
                proc = subprocess.Popen(
                    [player, '-'],
                    stdin=subprocess.PIPE,
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL
                )
                proc.communicate(input=wav_bytes)
                break
            except FileNotFoundError:
                continue


# ── Alert manager ─────────────────────────────────────────────────────────────
class AlertManager:
    """
    Call update(level, reason) every frame.
    Manages cooldowns so alerts don't fire every frame.
    """

    def __init__(self,
                 warn_cooldown:   float = 3.0,
                 danger_cooldown: float = 1.5,
                 audio_enabled:   bool  = True):
        self.warn_cooldown   = warn_cooldown
        self.danger_cooldown = danger_cooldown
        self.audio_enabled   = audio_enabled

        self._last_warn_t    = 0.0
        self._last_danger_t  = 0.0
        self._last_yawn_t    = 0.0
        self._active_level   = AlertLevel.NORMAL

        # Visual flash state
        self.flash_active    = False
        self._flash_until    = 0.0

        # Log of alert events
        self.alert_log: list = []

    def update(self, level: int, reason: str = '') -> dict:
        """
        Called every frame with current alert level.
        Returns a dict describing what was triggered this frame.
        """
        now      = time.time()
        triggered = {'level': level, 'audio': False, 'reason': reason}
        self._active_level = AlertLevel(level)

        if level == AlertLevel.DANGER:
            if now - self._last_danger_t >= self.danger_cooldown:
                self._last_danger_t = now
                triggered['audio']  = True
                self._flash_until   = now + 0.4
                self._fire_audio(_DANGER_BEEP, repeats=3)
                self._log('DANGER', reason)

        elif level == AlertLevel.WARNING:
            if now - self._last_warn_t >= self.warn_cooldown:
                self._last_warn_t  = now
                triggered['audio'] = True
                self._flash_until  = now + 0.25
                self._fire_audio(_WARN_BEEP, repeats=1)
                self._log('WARNING', reason)

        # Flash state
        self.flash_active = now < self._flash_until
        return triggered

    def reset(self):
        self._last_warn_t   = 0.0
        self._last_danger_t = 0.0
        self._active_level  = AlertLevel.NORMAL
        self.flash_active   = False

    @property
    def active_level(self) -> AlertLevel:
        return self._active_level

    def get_log(self, last_n: int = 50) -> list:
        return self.alert_log[-last_n:]

    # ── private ───────────────────────────────────────────────────────────────
    def _fire_audio(self, wav_bytes: bytes, repeats: int = 1):
        if not self.audio_enabled:
            return
        t = threading.Thread(
            target=_play_wav_bytes,
            args=(wav_bytes, repeats),
            daemon=True
        )
        t.start()

    def _log(self, level_str: str, reason: str):
        self.alert_log.append({
            'time':   time.strftime('%H:%M:%S'),
            'level':  level_str,
            'reason': reason,
        })
        if len(self.alert_log) > 200:
            self.alert_log.pop(0)
