"""脳（Mac）と身体（Raspberry Pi）を Wi-Fi でつなぐ（UDP）。

脳の計算は Mac の方がずっと速いので、Pi は「感覚を送り、命令を受けてサーボを動かすだけ」にする。
生き物でいえば Pi が脊髄と感覚器、Mac が脳。

Pi → Mac（センサーの値が出るたび）
    b"F" + 64×48 の白黒画像（3,072 バイト）
    b"S" + 首の超音波の距離 [cm]（float32。測れないときは −1）
    b"T" + 車体の前の超音波の距離 [cm]（同じ形）
    b"A" + 音 256 サンプル（int16）
    b"B" + バンパー左・右（1バイトずつ、20ms ごと）
Mac → Pi（20ms ごと）
    b"M" + 通し番号（uint32）+ 首・左・右のパルス幅 [µs]（float32 × 3）

UDP は届かないことがあるが、どの値もすぐ古くなるので再送はしない。
Pi 側には見張り番があり、0.5 秒命令が来なければ車輪を止める。
"""

from __future__ import annotations

import socket
import struct
import time

import numpy as np

from .encoders import _block_mean
from .motor import Watchdog

BODY_PORT = 50700   # Pi が待ち受ける
BRAIN_PORT = 50701  # Mac が待ち受ける
FRAME_W, FRAME_H = 64, 48


class BodyServer:
    """Pi 側。body（PiBody か SimBody）のセンサーを送り、届いた命令をサーボに渡す。"""

    def __init__(self, body, brain_host: str, port: int = BODY_PORT, brain_port: int = BRAIN_PORT) -> None:
        self.body = body
        self.dest = (brain_host, brain_port)
        self.sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.sock.bind(("0.0.0.0", port))
        self.sock.setblocking(False)
        self.dog = Watchdog(0.5)
        self.received = 0
        self._last_bump = 0.0

    def step(self) -> None:
        s = self.body.poll()
        if "frame" in s:
            small = _block_mean(s["frame"], FRAME_H, FRAME_W).astype(np.uint8)
            self.sock.sendto(b"F" + small.tobytes(), self.dest)
        for key, tag in (("sonar", b"S"), ("sonar_body", b"T")):
            if key in s:
                d = -1.0 if s[key] is None else float(s[key])
                self.sock.sendto(tag + struct.pack("<f", d), self.dest)
        for a in s["audio"]:
            pcm = (np.clip(a, -1, 1) * 32767).astype("<i2")
            self.sock.sendto(b"A" + pcm.tobytes(), self.dest)
        now = time.monotonic()
        if "bumper" in s and now - self._last_bump >= 0.02:
            self.sock.sendto(b"B" + bytes([int(s["bumper"][0]), int(s["bumper"][1])]), self.dest)
            self._last_bump = now
        while True:
            try:
                pkt, _ = self.sock.recvfrom(64)
            except BlockingIOError:
                break
            if pkt[:1] == b"M" and len(pkt) == 17:
                _, pan, left, right = struct.unpack("<Ifff", pkt[1:])
                self.body.set_pulses({"pan": pan, "left": left, "right": right})
                self.dog.feed(now)
                self.received += 1
        if self.dog.expired(now):
            self.body.set_pulses({"left": 1500.0, "right": 1500.0})

    def serve_forever(self) -> None:
        try:
            while True:
                self.step()
                time.sleep(0.002)
        finally:
            self.body.close()


class BrainClient:
    """Mac 側。届いたセンサーの値を返し、命令を送る。"""

    def __init__(self, body_host: str, port: int = BRAIN_PORT, body_port: int = BODY_PORT) -> None:
        self.dest = (body_host, body_port)
        self.sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.sock.bind(("0.0.0.0", port))
        self.sock.setblocking(False)
        self.seq = 0

    def poll(self) -> dict:
        out: dict = {"audio": []}
        while True:
            try:
                pkt, _ = self.sock.recvfrom(8192)
            except BlockingIOError:
                return out
            k, body = pkt[:1], pkt[1:]
            if k == b"F" and len(body) == FRAME_W * FRAME_H:
                out["frame"] = np.frombuffer(body, dtype=np.uint8).reshape(FRAME_H, FRAME_W)
            elif k in (b"S", b"T") and len(body) == 4:
                d = struct.unpack("<f", body)[0]
                out["sonar" if k == b"S" else "sonar_body"] = None if d < 0 else d
            elif k == b"B" and len(body) == 2:
                out["bumper"] = (bool(body[0]), bool(body[1]))
            elif k == b"A":
                out["audio"].append(np.frombuffer(body, dtype="<i2").astype(np.float32) / 32767)

    def set_pulses(self, pulses: dict[str, float]) -> None:
        self.seq += 1
        pkt = b"M" + struct.pack("<Ifff", self.seq, pulses["pan"], pulses["left"], pulses["right"])
        self.sock.sendto(pkt, self.dest)

    def close(self) -> None:
        self.sock.close()


def brain_loop(body, brain, seconds: float, on_tick=None) -> dict:
    """実時間で脳を回す（Mac 側でも Pi 単体でも同じ）。20ms ごとに 20 ステップ進める。

    計算が間に合わないと「遅れ」が積み上がる。遅れの最大値を返すので、
    その機械で実時間に回るかどうかがわかる。
    """
    t0 = time.perf_counter()
    ticks, worst_lag, steps = 0, 0.0, 0
    while True:
        target = t0 + ticks * 0.020
        now = time.perf_counter()
        if now - t0 >= seconds:
            break
        if now < target:
            time.sleep(target - now)
        worst_lag = max(worst_lag, time.perf_counter() - target)
        s = body.poll()
        if "frame" in s:
            brain.see(s["frame"])
        if "sonar" in s:
            brain.ping(s["sonar"])
        if "sonar_body" in s:
            brain.ping_body(s["sonar_body"])
        for a in s["audio"]:
            brain.hear(a)
        if "bumper" in s:
            brain.touch(*s["bumper"])
        for _ in range(20):
            brain.step(0.001)
            steps += 1
        body.set_pulses(brain.servo_pulses())
        if on_tick:
            on_tick(ticks)
        ticks += 1
    return {"ticks": ticks, "steps": steps, "worst_lag_ms": worst_lag * 1000,
            "speed_x": steps / 1000 / (time.perf_counter() - t0)}
