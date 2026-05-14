"""
Utilitaires pour évaluation longue : phases chronométrées + heartbeat console.

Utilisé par les scripts d'évaluation (pas par défaut sur l'API HTTP).
"""

from __future__ import annotations

import os
import threading
import time
from contextlib import contextmanager
from typing import Iterator


def heartbeat_interval_s() -> float:
    raw = os.environ.get("PRODUCT_INTEL_EVAL_HEARTBEAT_SEC", "30").strip()
    try:
        v = float(raw)
        return max(5.0, v)
    except ValueError:
        return 30.0


class Heartbeat:
    """Affiche un message périodique tant que `start()` est actif jusqu'à `stop()`."""

    def __init__(self, label: str, interval_s: float | None = None) -> None:
        self.label = label
        self.interval_s = interval_s if interval_s is not None else heartbeat_interval_s()
        self._stop = threading.Event()
        self._thr: threading.Thread | None = None

    def start(self) -> None:
        self._stop.clear()

        def loop() -> None:
            print(f"[heartbeat] {self.label} … suivi actif (ping toutes les {self.interval_s:.0f}s)", flush=True)
            n = 0
            while not self._stop.wait(self.interval_s):
                n += 1
                elapsed = n * self.interval_s
                print(f"[heartbeat] {self.label} … toujours en cours ({elapsed:.0f}s)", flush=True)

        self._thr = threading.Thread(target=loop, daemon=True, name=f"heartbeat-{self.label[:24]}")
        self._thr.start()

    def stop(self) -> None:
        self._stop.set()
        if self._thr is not None:
            self._thr.join(timeout=1.0)


@contextmanager
def timed_phase(name: str, *, heartbeat: bool = True) -> Iterator[Heartbeat | None]:
    """
    Contexte : log début/fin + durée ; heartbeat optionnel (toutes les N secondes).
    """
    t0 = time.perf_counter()
    print(f"[timing] >>> début « {name} »", flush=True)
    hb: Heartbeat | None = None
    if heartbeat:
        hb = Heartbeat(name)
        hb.start()
    try:
        yield hb
    finally:
        if hb is not None:
            hb.stop()
        dt = time.perf_counter() - t0
        print(f"[timing] <<< fin « {name} » durée={dt:.2f}s", flush=True)
