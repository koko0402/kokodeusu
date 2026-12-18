"""最低限の動作確認。pytest でも、そのまま python でも動く。

    python tests/test_body.py
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from body.encoders import CochleaEncoder, RetinaEncoder, SonarEncoder  # noqa: E402
from body.motor import FS90R, SG90, ContinuousServo, MotorDecoder, PositionServo, Watchdog  # noqa: E402


def test_retina_only_sees_change():
    r = RetinaEncoder(32, 24, rng=np.random.default_rng(0))
    img = np.full((48, 64), 100, np.uint8)
    r.update(img)
    r.update(img)
    assert r.last_events.sum() == 0, "止まった景色では発火しない"
    img2 = img.copy()
    img2[:, :16] = 200             # 左だけ明るくなった
    r.update(img2)
    on = r.last_events[: 32 * 24].reshape(24, 32)
    assert on[:, :8].sum() > 0 and on[:, 8:].sum() == 0
    total = sum(r.step().sum() for _ in range(40))
    assert total == r.last_events.sum(), "1コマぶんのイベントが全部ミリ秒にばらして出る"


def test_sonar_near_cells():
    s = SonarEncoder(rng=np.random.default_rng(0))
    s.update(150.0)
    assert s.rates[s.n_place:].sum() == 0, "遠いときは近いぞ細胞は黙っている"
    s.update(5.0)
    assert s.rates[s.n_place:].sum() > 0
    s.update(None)
    assert s.rates.sum() == 0, "測れないときは何も発火しない"


def test_cochlea_onset_and_adaptation():
    fs = 16000
    c = CochleaEncoder(fs=fs, rng=np.random.default_rng(0))
    quiet = np.random.default_rng(1).normal(0, 0.001, 256).astype(np.float32)
    for _ in range(20):
        c.update(quiet)
    t = np.arange(256) / fs
    tone = (0.3 * np.sin(2 * np.pi * 1000 * t)).astype(np.float32)
    c.update(tone)
    first = c.rates.sum()
    for _ in range(100):
        c.update(tone)
    assert first > 0 and c.rates.sum() < first * 0.3, "鳴り始めに強く、鳴り続けると慣れる"


def test_motor_decoder_and_servos():
    d = MotorDecoder(20, max_rate_hz=100)
    rng = np.random.default_rng(0)
    for _ in range(500):
        u = d.step(rng.random(20) < 0.08, rng.random(20) < 0.02)   # 80Hz 対 20Hz
    assert 0.4 < u < 0.8
    p = PositionServo(SG90, limit_deg=70)
    for _ in range(1000):
        p.command(1.0, 0.001)
    assert abs(p.angle - 70) < 1e-6 and 500 <= p.pulse_us() <= 2400
    w = ContinuousServo(FS90R, reverse=True)
    w.command(0.0, 0.02)
    assert w.pulse_us() == 1500
    wd = Watchdog(0.5)
    wd.feed(0.0)
    assert not wd.expired(0.4) and wd.expired(0.6)


def test_link_loopback():
    """UDP で 1台の中の脳と身体をつなぎ、命令とセンサーが往復するか。"""
    import threading

    from body.brainstem import Brainstem
    from body.hal import SimBody
    from body.link import BodyServer, BrainClient, brain_loop
    body = SimBody()
    server = BodyServer(body, "127.0.0.1", port=50710, brain_port=50711)
    stop = threading.Event()

    def serve():
        while not stop.is_set():
            server.step()
            time.sleep(0.002)
    th = threading.Thread(target=serve, daemon=True)
    th.start()
    client = BrainClient("127.0.0.1", port=50711, body_port=50710)
    brain = Brainstem()
    res = brain_loop(client, brain, 2.0)
    stop.set()
    th.join()
    body.close()
    client.close()
    assert server.received > 50, f"命令が届いていない（{server.received}）"
    assert res["steps"] >= 1500, "2秒ぶん（2000 ステップ）のうち大半は回るはず"


if __name__ == "__main__":
    for name, f in list(globals().items()):
        if name.startswith("test_"):
            f()
            print("ok", name)
