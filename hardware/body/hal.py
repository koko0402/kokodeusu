"""身体の「つなぎ口」。仮想の身体（SimBody）と本物の身体（PiBody）を同じ形で扱う。

脳の側は、どちらがつながっているかを気にしなくてよい。

    body.poll()            → 前回から新しく届いたセンサーの値（dict）
    body.set_pulses({...}) → サーボのパルス幅 [µs] を送る
    body.close()

PiBody は Raspberry Pi 4 の上でだけ動く。必要なライブラリ（実機で入れる）：
    picamera2（OS に最初から入っている） / gpiozero（同） / sounddevice / adafruit-circuitpython-servokit
いまは実機がないため PiBody は動かして確かめていない。配線と設定は pi/SETUP.md を参照。
"""

from __future__ import annotations

import queue
import threading
import time

import numpy as np

from .world import World


class SimBody:
    """仮想の部屋の中のロボット。実時間で動く（別スレッドで部屋の時間を進める）。"""

    def __init__(self, world: World | None = None, realtime: bool = True) -> None:
        self.world = world or World(seed=0)
        self.realtime = realtime
        self._q: queue.Queue = queue.Queue()
        self._pulses = {"pan": 1450.0, "left": 1500.0, "right": 1500.0}
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._th = threading.Thread(target=self._loop, daemon=True)
        self._th.start()

    def _loop(self) -> None:
        from .motor import FS90R, SG90
        t0 = time.perf_counter()
        ms = 0
        while not self._stop.is_set():
            if ms % 60 == 0:
                self._q.put(("sonar", self.world.sonar()))
            if ms % 60 == 30:
                self._q.put(("sonar_body", self.world.sonar(on_head=False)))
            if ms % 33 == 0:
                self._q.put(("frame", self.world.camera()))
            if ms % 16 == 0:
                self._q.put(("audio", self.world.microphone()))
            if ms % 5 == 4:
                with self._lock:
                    p = dict(self._pulses)
                pan = (p["pan"] - SG90.min_us) / (SG90.max_us - SG90.min_us) * 180 - 90
                left = (p["left"] - FS90R.center_us) / 400.0
                right = -(p["right"] - FS90R.center_us) / 400.0
                self.world.set_servos(pan, left, right)
                self.world.step(0.005)
            ms += 1
            if self.realtime:
                lag = t0 + ms / 1000 - time.perf_counter()
                if lag > 0:
                    time.sleep(lag)

    def poll(self) -> dict:
        out: dict = {"audio": [], "bumper": self.world.bumpers()}
        while True:
            try:
                k, v = self._q.get_nowait()
            except queue.Empty:
                return out
            if k == "audio":
                out["audio"].append(v)
            else:
                out[k] = v

    def set_pulses(self, pulses: dict[str, float]) -> None:
        with self._lock:
            self._pulses.update(pulses)

    def close(self) -> None:
        self._stop.set()
        self._th.join(timeout=1)


class PiBody:
    """本物のロボット（Raspberry Pi 4）。ピン番号は配線図（docs/wiring.svg）と同じ。"""

    TRIG, ECHO = 23, 24              # 首の HC-SR04（ECHO は抵抗で 5V→3.3V に下げてから）
    TRIG2, ECHO2 = 16, 20            # 車体の前の HC-SR04（同じく抵抗を入れる）
    BUMP_L, BUMP_R = 5, 6            # バンパー（左・右）
    REWARD = 26                      # ごほうびボタン（実験C用。人が押す。配線図にはまだ描いていない）
    CH = {"pan": 0, "left": 1, "right": 2}  # PCA9685 のチャンネル

    def __init__(self, cam_size=(320, 240), fs: int = 16000, audio_device=None, color: bool = False) -> None:
        """color=True でカメラをカラーにする（body/mind.py の色の細胞を使うとき）。"""
        from adafruit_servokit import ServoKit   # PCA9685（I2C アドレス 0x40）
        from gpiozero import Button, DistanceSensor
        from picamera2 import Picamera2
        import sounddevice as sd

        self.kit = ServoKit(channels=16, frequency=50)
        for ch in self.CH.values():
            self.kit.servo[ch].set_pulse_width_range(500, 2500)
        self.sonar = DistanceSensor(echo=self.ECHO, trigger=self.TRIG, max_distance=4.0,
                                    queue_len=1)
        self.sonar2 = DistanceSensor(echo=self.ECHO2, trigger=self.TRIG2, max_distance=4.0,
                                     queue_len=1)
        # バンパー（マイクロスイッチ）。押すと GND につながる。Pi の中の抵抗でふだんは 3.3V
        self.bump_l = Button(self.BUMP_L, pull_up=True, bounce_time=0.01)
        self.bump_r = Button(self.BUMP_R, pull_up=True, bounce_time=0.01)
        self.cam = Picamera2()
        self.color = color
        fmt = "RGB888" if color else "YUV420"
        cfg = self.cam.create_video_configuration(main={"size": cam_size, "format": fmt},
                                                  controls={"FrameRate": 30})
        # 実験C：柔らかい物に触れたことを知らせる「ごほうびボタン」。安い部品で柔らかい・硬いを
        # 見分けるのは難しいので、最初は人が見ていて、青い物に触れたらボタンを押す運用にする
        self.reward = Button(self.REWARD, pull_up=True, bounce_time=0.01)
        self.cam.configure(cfg)
        self.cam.start()
        self.cam_h = cam_size[1]
        self._q: queue.Queue = queue.Queue()
        self._stop = threading.Event()
        self.audio = sd.InputStream(samplerate=fs, channels=1, blocksize=256, dtype="float32",
                                    device=audio_device,
                                    callback=lambda data, *_: self._q.put(("audio", data[:, 0].copy())))
        self.audio.start()
        threading.Thread(target=self._cam_loop, daemon=True).start()
        threading.Thread(target=self._sonar_loop, daemon=True).start()

    def _cam_loop(self) -> None:
        while not self._stop.is_set():
            img = self.cam.capture_array("main")
            if self.color:
                # picamera2 の "RGB888" は、配列では B, G, R の順に並ぶ（公式マニュアルの記載）
                self._q.put(("frame_rgb", np.ascontiguousarray(img[..., :3][..., ::-1])))
            else:
                self._q.put(("frame", img[: self.cam_h]))   # Y（明るさ）の面だけ使う

    def _sonar_loop(self) -> None:
        # 2個を 30ms ずらして交互に測る（同時に鳴らすと互いの音を拾う）
        while not self._stop.is_set():
            for key, sensor in (("sonar", self.sonar), ("sonar_body", self.sonar2)):
                d = sensor.distance * 100.0               # [cm]。測れないと最大値 400 になる
                self._q.put((key, None if d >= 399 else d))
                time.sleep(0.03)

    def poll(self) -> dict:
        out: dict = {"audio": [], "bumper": (self.bump_l.is_pressed, self.bump_r.is_pressed),
                     "soft": self.reward.is_pressed}
        while True:
            try:
                k, v = self._q.get_nowait()
            except queue.Empty:
                return out
            if k == "audio":
                out["audio"].append(v)
            else:
                out[k] = v

    def set_pulses(self, pulses: dict[str, float]) -> None:
        for name, us in pulses.items():
            # ServoKit は角度で受け取るので、パルス幅 500〜2500µs を 0〜180° に直して渡す
            self.kit.servo[self.CH[name]].angle = float(np.clip((us - 500) / 2000 * 180, 0, 180))

    def stop_wheels(self) -> None:
        self.set_pulses({"left": 1500.0, "right": 1500.0})

    def close(self) -> None:
        self._stop.set()
        self.stop_wheels()
        self.audio.stop()
        self.cam.stop()
