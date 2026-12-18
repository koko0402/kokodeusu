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


def test_color_world_and_touch():
    from body.mind import ColorEncoder
    from body.world import World
    w = World(seed=0, size=2.2, n_boxes=0, with_person=False)
    w.robot.x, w.robot.y, w.robot.th = 0.5, 1.1, 0.0
    w.add_box(0.9, 1.15, 0.2, "red")          # 少し左に赤い箱
    enc = ColorEncoder(np.random.default_rng(0))
    enc.update(w.camera_rgb())
    assert enc.frac[0, :4].sum() > enc.frac[0, 4:].sum(), "赤は画面の左側に見えるはず"
    assert enc.frac[1].sum() == 0, "青い物はない"
    # 硬い赤に押しつける → バンパー（痛い）。柔らかい青 → 感圧センサーだけ
    w2 = World(seed=0, size=2.2, n_boxes=0, with_person=False)
    w2.add_box(0.6, 0.4, 0.2, "red")
    w2.add_box(1.4, 0.4, 0.2, "blue")
    w2.robot.x, w2.robot.y, w2.robot.th = 0.6 - 0.085, 0.5, 0.0
    assert any(w2.bumpers()) and not w2.soft_touch()
    w2.robot.x = 1.4 - 0.085
    assert not any(w2.bumpers()) and w2.soft_touch()


def test_mind_learns_red_pain():
    from body.mind import Mind
    m = Mind(seed=0)
    rgb = np.zeros((48, 64, 3), np.uint8)
    rgb[:, 16:48] = (200, 45, 40)              # 真ん中に赤
    m.see(rgb)
    m.ping(10.0)
    for _ in range(1500):                     # 赤を見ながら 1.5 秒痛い
        m.touch(True, True, False)
        m.step()
    A = m.th.concept_assoc()
    ci = m.ci
    assert A[ci["赤"], ci["痛い"]] > 3 * A[ci["青"], ci["痛い"]] + 1.0, A
    assert A[ci["赤"], ci["痛い"]] > A[ci["赤"], ci["うれしい"]] + 1.0, A


def test_hold_gate_keeps_left():
    """左に見せて隠すと、ゲートありなら1秒後も〈左〉が燃えている。"""
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments"))
    from body.mind import Mind, MindSwitches
    import sim_hidden
    m = Mind(MindSwitches(learn=False, hold=True), seed=0, side_memory=True)
    r = sim_hidden.trial(m, +1, 1.0, k=0)
    late = np.array(r["side_rate"])[int((0.6 + 0.9) / 0.05)]
    assert late[0] > 10 and late[0] > 3 * late[1], late


if __name__ == "__main__":
    for name, f in list(globals().items()):
        if name.startswith("test_"):
            f()
            print("ok", name)
