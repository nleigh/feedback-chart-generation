from __future__ import annotations

import numpy as np

from src.ml.lead_tab_refiner import supports_tick_legato


def test_tick_legato_requires_carry_destination_and_no_strong_pick() -> None:
    db = np.full((60, 90), -60.0)
    db[12, 11:29] = -20
    db[14, 32:42] = -22
    evidence = dict(
        hop_sec=0.01,
        previous_pitch=48,
        pitch=50,
        previous_onset=0.10,
        onset=0.30,
        previous_duration=0.03,
        attack_rise_db=1.4,
        flux_ratio=1.3,
    )
    assert supports_tick_legato(db, **evidence)
    assert not supports_tick_legato(db, **(evidence | {"attack_rise_db": 4.0}))
    assert not supports_tick_legato(db, **(evidence | {"flux_ratio": 2.7}))
    assert not supports_tick_legato(db, **(evidence | {"previous_duration": 0.06}))
    stopped = db.copy()
    stopped[12, 23:] = -60
    assert not supports_tick_legato(stopped, **evidence)
    stopped[12, 23:] = -20
    stopped[14] = -60
    assert not supports_tick_legato(stopped, **evidence)
