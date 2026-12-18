"""アプリの中で生きている「1つの個体」。

2つの回路を1つの体にまとめる。

  ことばの回路（amadeus.brain.Brain, LIF 6,000個）
      話しかけられたら返事を作る。感情（amadeus.emotion.Affect）で返し方が変わる。
  考える回路（brain.core.thinker.Thinker, LIF 約3,500個）
      入力がなくても、考えの舞台で概念が燃え続け、連想に沿って流れていく（P1）。

2つのつなぎ方（ここはアプリのための仮の設計。研究で確かめたものではない）
  ・聞く → 考える   話しかけられた文の中に知っている概念があれば、皮質と考えの舞台の
                    その集団を 250ms 駆動する。聞いた概念が舞台で燃えやすくなる
                    （測定：燃えた割合 81%、入れないとき 25%）。ただし、その後の考えの
                    流れが話題に沿って続くところまでは、まだ確かめられていない。
  ・考える → 話す   自分から話しかけたくなったとき、舞台でまとまって燃えている話題があれば、
                    それをそのまま口に出すことがある（二語文の段階の「ひとりごと」）。
  ・覚えておく     聞いた概念を作業記憶に数秒残し、その連想に近い概念ほど
                    皮質から舞台へ届きやすくする（上から下へのひいき）。
  ・考える → 返事   返事を作るとき、いま燃えている概念の言葉ほど文脈からの入力を
                    掛け算で強める（感情と同じ方式）。「何考えてるの?」に考えで答えられる。
  ・気分 → 考える   覚醒が高いほど、考えの舞台のゆらぎを少し強める（仮説）。
"""

from __future__ import annotations

import json
import random
import shutil
import sys
import threading
import time
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

APP = Path(__file__).resolve().parents[1]
ROOT = APP.parent
for p in (str(ROOT), str(APP)):
    if p not in sys.path:
        sys.path.insert(0, p)

from amadeus import corpus  # noqa: E402
from amadeus.brain import Brain, BrainConfig  # noqa: E402
from amadeus.emotion import Affect, Temperament  # noqa: E402
from amadeus.tokenizer import join, tokenize  # noqa: E402
from brain.core.thinker import Thinker, ThinkerConfig  # noqa: E402

from core.bus import Bus  # noqa: E402
from core.sentences import CUE, NOUNS, ADJECTIVES, make_pairs, sentence  # noqa: E402

EXPERIENCES = ROOT / "data" / "experiences.txt"

# 聞いた言葉を考える回路に入れる強さ（tools/hear_test.py で決めた値）
HEAR_MS = 250          # 1つの概念を入れる時間 [ms]
HEAR_CORTEX_MV = 20.0  # 皮質の集団への駆動 [mV]
HEAR_STAGE = 10.0      # 舞台の集団へ毎ミリ秒足す電流
HEAR_SUPPRESS = 6.0    # 最初の100ms、ほかの概念の舞台から引く電流

# 考え → 返事：いま燃えている概念の言葉ほど、文脈からの入力が強く効く（tools/thought_reply_test.py）
THOUGHT_GAIN = 1.5
LANG_N = 4500          # ことばの回路のニューロン数（3,000 だと覚えられる言葉が約250語で、会話だけでほぼ満杯だった）
INNER_BIAS_MV = 6.0    # 独り言を話すときの「話そうとする構え」[mV]

# 作業記憶（聞いた話題を数秒覚えておく）。tools/wm_test.py で決めた値
WM_GAIN = 12.0         # 話題に近い概念の「皮質 → 舞台」の通りやすさをどれだけ上げるか
WM_TAU_MS = 4000.0     # 覚えている強さが 1/e になるまでの時間
DATA = APP / "data"

MOOD_PHRASE = {"嬉しい": "嬉しそうです", "穏やか": "穏やかな様子です", "そわそわ": "そわそわしています",
               "ふつう": "落ち着いています", "不機嫌": "不機嫌そうです", "悲しい": "悲しそうです",
               "寂しい": "寂しそうです", "眠い": "眠そうです"}


def load_episodes(path: Path) -> list[list[str]]:
    if not path.exists():
        return []
    return [l.split() for l in path.read_text(encoding="utf-8").splitlines()
            if l.strip() and not l.lstrip().startswith("#")]


# ---------------------------------------------------------------------------
class TopicTracker:
    """舞台で燃えている概念の集まりが落ち着いたら、それを1つの「考え」として取り出す。

    brain.core.monologue.Monologue と同じ決め方を、1窓ずつ呼べる形にしたもの。
    """

    def __init__(self, hz_on: float = 40.0, stable_ms: int = 200, max_words: int = 4) -> None:
        self.hz_on, self.stable_ms, self.max_words = hz_on, stable_ms, max_words
        self.cur: set[int] = set()
        self.onset: dict[int, int] = {}
        self.stable = 0
        self.said: set[int] = set()

    def feed(self, hz: np.ndarray, t_ms: int, win_ms: int) -> list[int] | None:
        now = set(np.flatnonzero(hz >= self.hz_on).tolist())
        for c in now - set(self.onset):
            self.onset[c] = t_ms
        for c in set(self.onset) - now:
            self.onset.pop(c)
        overlap = len(now & self.cur) / max(len(now | self.cur), 1)
        if now and overlap >= 0.5:
            self.stable += win_ms
        else:
            self.stable = 0
            self.cur = now
            self.said = set()
        if self.stable >= self.stable_ms and self.cur and not (self.cur <= self.said):
            new = sorted((self.cur | now) - self.said, key=lambda c: self.onset.get(c, t_ms))[: self.max_words]
            if new:
                self.said |= set(new) | self.cur
                return new
        return None


@dataclass
class Settings:
    spontaneous: bool = True      # 自分から話しかける
    voice_thoughts: bool = True   # 話しかけるとき、考えていたことを口に出すことがある
    hear_to_think: bool = True    # 聞いた言葉で考えを動かす
    mood_to_think: bool = True    # 気分で考えのゆらぎを変える
    working_memory: bool = True   # 聞いた話題を数秒覚えておく
    thought_to_speech: bool = True  # いま考えていることを返事に生かす

    def to_dict(self) -> dict:
        return dict(self.__dict__)


@dataclass
class Job:
    kind: str = ""
    label: str = ""
    done: int = 0
    total: int = 0
    started: float = field(default_factory=time.time)

    def to_dict(self) -> dict:
        return {"kind": self.kind, "label": self.label, "done": self.done, "total": self.total,
                "elapsed": round(time.time() - self.started, 1)}


# ---------------------------------------------------------------------------
class Mind:
    WIN_MS = 100   # 考える回路を何ミリ秒ずつ進めるか

    def __init__(self, home: Path, bus: Bus) -> None:
        self.home = Path(home)
        self.bus = bus
        self.lang_lock = threading.RLock()
        self.think_lock = threading.RLock()
        self.stop = threading.Event()
        self.settings = Settings()
        self.brain: Brain | None = None
        self.affect: Affect | None = None
        self.meta: dict = {}
        self.th: Thinker | None = None
        self.th_ready = False
        self.inner: Brain | None = None     # 独り言の回路（「もの は ようす。」の文を作る）
        self.jobs: dict[str, Job] = {}
        self.messages: deque = deque(maxlen=400)
        self.thoughts: deque = deque(maxlen=200)
        self.events: deque = deque(maxlen=400)
        self.mood_hist: deque = deque(maxlen=1800)   # 2秒ごと × 1時間
        self.last_heard: list[str] | None = None
        self.last_reply: list[str] | None = None
        self.initiative_at: float | None = None
        self.next_initiative = time.time() + 30
        self.inject: list[list] = []        # [概念番号, 残りミリ秒]
        self.wm: dict[int, float] = {}      # 作業記憶：概念番号 → 覚えている強さ（0〜1）
        self.A_norm = None                  # 概念どうしの連想（行ごとに最大1）
        self.sleeping = False
        self.t_think = 0                    # 考える回路の中の時刻 [ms]
        self.speed = 0.0                    # 実時間に対する速さ
        self.stage_hz = None
        self.cortex_hz = None
        self.c_rate = self.g_rate = 0.0
        self.topic: list[int] = []
        self.raster: list = []
        self._threads: list[threading.Thread] = []
        self._last_save = time.time()
        if self.exists():
            self._load()

    # ---- 保存場所 -----------------------------------------------------------
    @property
    def lang_path(self) -> Path: return self.home / "language.npz"
    @property
    def meta_path(self) -> Path: return self.home / "profile.json"
    @property
    def assoc_path(self) -> Path: return self.home / "thinker.npz"
    @property
    def inner_path(self) -> Path: return self.home / "inner.npz"
    @property
    def chat_path(self) -> Path: return self.home / "chat.jsonl"
    @property
    def exp_path(self) -> Path: return self.home / "experiences.txt"

    def exists(self) -> bool:
        return self.meta_path.exists() and self.lang_path.exists()

    @property
    def name(self) -> str:
        return self.meta.get("name", "")

    # ---- 誕生と読み込み -----------------------------------------------------
    def birth(self, name: str) -> None:
        with self.lang_lock, self.think_lock:
            self.home.mkdir(parents=True, exist_ok=True)
            for p in (self.lang_path, self.assoc_path, self.inner_path, self.chat_path):
                p.unlink(missing_ok=True)
            shutil.copy(EXPERIENCES, self.exp_path)
            self.brain = Brain(BrainConfig(n=LANG_N))
            self.affect = Affect(temperament=Temperament.born())
            self.meta = {"name": name or "アマデウス", "born": time.strftime("%Y-%m-%d %H:%M"),
                         "inner": "shared",
                         "settings": self.settings.to_dict()}
            self.messages.clear()
            self.thoughts.clear()
            self.events.clear()
            self.mood_hist.clear()
            self.last_heard = self.last_reply = None
            self.th, self.th_ready = None, False
            self.inner = None
            self._save()
        self._event("birth", f"{self.name}が生まれました。気質：{'、'.join(self.affect.temperament.describe())}")

    def _load(self) -> None:
        self.meta = json.loads(self.meta_path.read_text(encoding="utf-8"))
        self.brain = Brain.load(self.lang_path)
        self.inner = Brain.load(self.inner_path) if self.inner_path.exists() else None
        self.affect = Affect.from_dict(self.meta["affect"]) if "affect" in self.meta \
            else Affect(temperament=Temperament.born())
        s = self.meta.get("settings", {})
        self.settings = Settings(**{k: v for k, v in s.items() if k in Settings.__dataclass_fields__})
        if not self.exp_path.exists():
            shutil.copy(EXPERIENCES, self.exp_path)
        if self.chat_path.exists():
            for line in self.chat_path.read_text(encoding="utf-8").splitlines()[-200:]:
                try:
                    self.messages.append(json.loads(line))
                except json.JSONDecodeError:
                    pass

    def _save(self) -> None:
        with self.lang_lock:
            self.brain.save(self.lang_path)
            self.meta["affect"] = self.affect.to_dict()
            self.meta["settings"] = self.settings.to_dict()
            tmp = self.meta_path.with_suffix(".tmp")
            tmp.write_text(json.dumps(self.meta, ensure_ascii=False, indent=2), encoding="utf-8")
            tmp.replace(self.meta_path)
        self._last_save = time.time()

    def save(self) -> None:
        if self.brain is not None:
            self._save()

    # ---- 起動 ---------------------------------------------------------------
    def start(self) -> None:
        for fn in (self._think_loop, self._life_loop, self._state_loop):
            t = threading.Thread(target=fn, daemon=True)
            t.start()
            self._threads.append(t)

    def shutdown(self) -> None:
        self.stop.set()
        self.save()

    # ---- 記録 ---------------------------------------------------------------
    def _event(self, kind: str, text: str) -> None:
        e = {"t": time.time(), "kind": kind, "text": text}
        self.events.append(e)
        self.bus.publish("event", e)

    def _message(self, role: str, text: str, **extra) -> dict:
        text = text.replace("......", "……")   # 文字の正規化で「…」が「...」になるのを戻す
        m = {"id": f"{time.time():.4f}", "t": time.time(), "role": role, "text": text, **extra}
        self.messages.append(m)
        try:
            with self.chat_path.open("a", encoding="utf-8") as f:
                f.write(json.dumps(m, ensure_ascii=False) + "\n")
        except OSError:
            pass
        self.bus.publish("message", m)
        return m

    def emotion(self) -> str:
        self.affect.tick()
        return self.affect.label()

    # ---- 会話 ---------------------------------------------------------------
    def say(self, text: str) -> dict:
        heard = tokenize(text)
        if not heard:
            return {}
        self._message("user", text)
        self._hear_concepts(text)
        with self.lang_lock:
            self._check_initiative(answered=True)
            unknown = sum(t not in self.brain.assembly for t in heard)
            self.affect.on_heard(heard, unknown)
            emo = self.emotion()
            thinking = self.current_thought()
            gain = (self.brain.thought_gain(thinking, THOUGHT_GAIN)
                    if self.settings.thought_to_speech else None)
            t0 = time.time()
            reply, conf = self.brain.respond(heard, emotion=emo, arousal=self.affect.arousal, thought=gain)
            took = time.time() - t0
            self.affect.on_spoke(bool(reply))
            self.last_heard, self.last_reply = heard, reply
            cands = [[(w, round(s, 2)) for w, s in step] for step in self.brain.last_thoughts]
        hint = None
        if not reply:
            hint = "まだ返し方を知らないようです。「教える」で返事を教えられます。"
        elif self.affect.energy < 0.25:
            hint = "疲れてきたようです。「育てる」から眠らせると元気が戻ります。"
        return self._message("ai", join(reply) if reply else "", emotion=emo, kind="reply",
                             candidates=cands, took=round(took, 2), hint=hint, thinking=thinking)

    def current_thought(self) -> list[str]:
        """いま考えの舞台で燃えている概念（なければ、直前にまとまった考え）。"""
        if not self.th_ready:
            return []
        words = [self.th.concepts[c] for c in self.topic]
        if not words and self.thoughts and time.time() - self.thoughts[-1]["t"] < 2:
            words = list(self.thoughts[-1]["words"])
        return words

    def feedback(self, good: bool) -> str:
        with self.lang_lock:
            if self.last_heard is None:
                return "まだ何も話していません"
            r = 1.0 if good else -1.0
            self.brain.reward(r)
            self.affect.on_reward(r, self.last_heard + (self.last_reply or []))
            phrase = MOOD_PHRASE[self.emotion()]
        msg = f"{'ほめました' if good else '叱りました'}。{self.name}は{phrase}"
        self._event("praised" if good else "scolded", msg)
        self.save()
        return msg

    def teach(self, text: str) -> str:
        reply = tokenize(text)
        if not reply:
            return "返事の文を入れてください"
        with self.lang_lock:
            if self.last_heard is None:
                return "まだ何も話していません。先に話しかけてください"
            emo = self.emotion()
            for _ in range(2):
                self.brain.teach(self.last_heard, reply, emotion=emo)
            said = join(self.last_heard) or "（何も言われていないとき）"
        msg = f"「{said}」には「{join(reply)}」と返す、と教えました（{emo}ときの返し方として）"
        self._event("taught", msg)
        self.save()
        return msg

    # ---- 聞いた言葉で考えを動かす -------------------------------------------
    def _hear_concepts(self, text: str) -> list[str]:
        if not (self.th_ready and self.settings.hear_to_think):
            return []
        found: list[tuple[int, str]] = []
        taken = [False] * len(text)
        for w in sorted(self.th.concepts, key=len, reverse=True):
            start = text.find(w)
            while start >= 0:
                span = range(start, start + len(w))
                if not any(taken[i] for i in span):
                    for i in span:
                        taken[i] = True
                    found.append((start, w))
                start = text.find(w, start + 1)
        found.sort()
        with self.think_lock:
            for _, w in found[:3]:
                self.inject.append([self.th.index[w], HEAR_MS])
                self.wm[self.th.index[w]] = 1.0
        if found:
            self._event("heard_concepts", "聞いた言葉を考えの舞台に入れました：" + "・".join(w for _, w in found[:3]))
        return [w for _, w in found]

    # ---- 自分から話しかける -------------------------------------------------
    def _check_initiative(self, answered: bool) -> None:
        if self.initiative_at is None:
            return
        waited = time.time() - self.initiative_at
        if answered and waited < 90:
            self.affect.on_initiative_answered()
            self.brain.reward(+0.5)
            self.initiative_at = None
            self._event("initiative_answered", "話しかけたら返事がもらえて、嬉しそうです")
        elif waited >= 90:
            self.affect.on_initiative_ignored()
            self.brain.reward(-0.3)
            self.initiative_at = None
            self._event("initiative_ignored", "話しかけたのに返事がなく、少し落ち込みました")

    def urge(self) -> float:
        return self.affect.urge_to_talk() if self.affect else 0.0

    def initiate(self, force: bool = False) -> dict | None:
        with self.lang_lock:
            self._check_initiative(answered=False)
            now = time.time()
            if not force:
                if self.sleeping or now < self.next_initiative or self.initiative_at is not None:
                    return None
                if random.random() > self.urge() * 0.08:
                    return None
            emo = self.emotion()
            topic = [self.th.concepts[c] for c in self.topic] if self.th_ready else []
            use_thought = (self.settings.voice_thoughts and len(topic) >= 2 and random.random() < 0.4)
            words: list[str] = []
            if not use_thought:
                words, _ = self.brain.respond([], emotion=emo, arousal=self.affect.arousal)
            kind = "initiative"
            if use_thought:
                sent = self.inner_sentence(topic)
                if sent:
                    words, kind = sent, "sentence"
            if not words and self.settings.voice_thoughts and len(topic) >= 2:
                words, kind = topic, "thought"
            self.next_initiative = now + 60 + 120 * (1 - self.affect.temperament.sociability)
            if not words:
                return None
            self.initiative_at = now
            self.last_heard, self.last_reply = [], (words if kind == "initiative" else [])
            self.affect.on_spoke(True)
        if kind == "thought":
            text = "……" + "、".join(words)
        else:
            text = join(words)
        return self._message("ai", text, emotion=emo, kind="thought" if kind == "sentence" else kind,
                             **({"topic": topic} if kind == "sentence" else {}))

    # ---- 育てる -------------------------------------------------------------
    def data_files(self) -> list[dict]:
        out = []
        for p in sorted(DATA.glob("*.txt")):
            try:
                n = len(corpus.load(p))
            except ValueError:
                n = 0
            out.append({"name": p.name, "pairs": n})
        return out

    def read_file(self, name: str, reps: int = 5) -> str:
        names = [n.strip() for n in name.split(",") if n.strip()]
        if "read" in self.jobs:
            return "いま別のファイルを聞かせています"
        pairs = []
        for n in names:
            path = DATA / Path(n).name
            if not path.exists():
                return f"{n} が見つかりません"
            try:
                pairs += corpus.load(path)
            except ValueError as e:
                return str(e)
        if not pairs:
            return "「言われたこと => 返すこと」の行が見つかりませんでした"
        path = Path("・".join(Path(n).name for n in names))
        reps = max(1, min(20, int(reps)))
        job = self.jobs["read"] = Job("read", f"{path.name} を聞かせています", 0, len(pairs) * reps)

        def work():
            try:
                for rep in range(reps):
                    order = self.brain.rng.permutation(len(pairs))
                    for i in order:
                        if self.stop.is_set():
                            return
                        h, r, emo = pairs[i]
                        with self.lang_lock:
                            self.brain.teach(h, r, emotion=emo or None, store=(rep == 0))
                        job.done += 1
                        time.sleep(0.001)
                self._event("read", f"{path.name} の {len(pairs)} 組を {reps} 回ずつ聞かせました"
                                    f"（{time.time() - job.started:.0f}秒）")
                self.save()
            finally:
                self.jobs.pop("read", None)
        threading.Thread(target=work, daemon=True).start()
        return f"{path.name} を聞かせ始めました"

    def sleep_now(self) -> str:
        if self.sleeping:
            return "もう眠っています"

        def work():
            self.sleeping = True
            self.bus.publish("state", self.state())
            t = time.time()
            with self.lang_lock:
                r = self.brain.sleep() if self.brain.episodes else {"replayed": 0, "pruned": 0}
                self.affect.on_sleep()
            self.sleeping = False
            self._event("sleep", f"目が覚めました。会話の再生 {r['replayed']} 回、"
                                 f"刈り込んだ結合 {r['pruned']:,}本（{time.time() - t:.1f}秒）")
            self.save()
        threading.Thread(target=work, daemon=True).start()
        return "眠りました"

    def add_experience(self, text: str) -> str:
        words = text.split()
        if len(words) < 2:
            return "感じたこと・考えたことを、2つ以上スペースで区切って書いてください"
        with self.exp_path.open("a", encoding="utf-8") as f:
            f.write(" ".join(words) + "\n")
        if self.th_ready and all(w in self.th.index for w in words):
            def work():
                with self.think_lock:
                    self.th.experience(words)
                    self._update_assoc()
                self._save_thinker()
                self._event("experience", "経験を覚えました：" + " ".join(words))
            threading.Thread(target=work, daemon=True).start()
            return "経験を覚えています"
        new = [w for w in words if not self.th_ready or w not in self.th.index]
        return (f"知らない概念（{'・'.join(new)}）があるので、経験ファイルに書き足しました。"
                "「考える回路を作り直す」を押すと新しい概念として取り込まれます")

    def rebuild_thinker(self) -> str:
        if "learn" in self.jobs:
            return "いま作り直しています"
        with self.think_lock:
            self.th_ready = False
            self.assoc_path.unlink(missing_ok=True)
        return "考える回路を作り直します。数分かかります"

    def reset(self) -> None:
        name = self.name
        self.birth(name)

    # ---- 考える回路 ---------------------------------------------------------
    def _save_thinker(self) -> None:
        with self.think_lock:
            np.savez_compressed(self.assoc_path, w=self.th.assoc.w, concepts=np.array(self.th.concepts))

    def _prepare_thinker(self) -> None:
        eps = load_episodes(self.exp_path)
        if not eps:
            return
        concepts = sorted({w for e in eps for w in e})
        seed = int(self.meta.get("seed", 0))
        if self.assoc_path.exists():
            d = np.load(self.assoc_path)
            if list(d["concepts"]) == concepts:
                th = Thinker(concepts, ThinkerConfig(seed=seed))
                th.assoc.w[:] = d["w"]
                self.th = th
                self._ready()
                return
        th = Thinker(concepts, ThinkerConfig(seed=seed))
        epochs = 3
        job = self.jobs["learn"] = Job("learn", "経験を思い出して、連想を育てています", 0, epochs * len(eps))
        rng = np.random.default_rng(seed)
        try:
            for _ in range(epochs):
                for i in rng.permutation(len(eps)):
                    if self.stop.is_set():
                        return
                    th.experience(eps[i])
                    job.done += 1
            th.reset_activity()
            self.th = th
            self._save_thinker()
            self._event("learned", f"{len(eps)} 個の経験から、{len(concepts)} 個の概念の連想を育てました"
                                   f"（{time.time() - job.started:.0f}秒）")
        finally:
            self.jobs.pop("learn", None)
        self._ready()

    def _ready(self) -> None:
        self.tracker = TopicTracker()
        self.stage_hz = np.zeros(self.th.m, dtype=np.float32)
        self.cortex_hz = np.zeros(self.th.m, dtype=np.float32)
        self._update_assoc()
        self.th_ready = True
        self.bus.publish("graph", self.graph())
        if not self.inner_ready:
            self.learn_sentences()

    @property
    def shared_inner(self) -> bool:
        """独り言を会話と同じことばの回路で話す個体か（2026-12-18 以降に生まれた個体）。"""
        return self.meta.get("inner") == "shared"

    @property
    def inner_ready(self) -> bool:
        return bool(self.meta.get("sentences")) if self.shared_inner else self.inner is not None

    # ---- 独り言の文 -----------------------------------------------------------
    def learn_sentences(self, reps: int = 5) -> str:
        """経験で一緒に出てきた「もの」と「ようす」から「猫 は かわいい。」の文を作り、ことばの回路に覚えさせる。

        新しい個体では、会話と同じ回路に「語順だけ」を覚えさせる（文脈とは結びつけない）。
        合図を文脈にして教えると、その合図がほかの文脈の結合の取り分を独り占めし、
        会話の返事の最初や最後が抜けるようになったため（app/tools/mixed_sentence_test.py）。
        古い個体（回路が 3,000 個）は言葉の空きがないので、別の独り言の回路に覚えさせる。
        """
        if "inner" in self.jobs:
            return "いま独り言の文を覚えています"
        pairs = make_pairs(self.exp_path if self.exp_path.exists() else EXPERIENCES)
        if not pairs:
            return "経験の中に「もの」と「ようす」の組が見つかりませんでした"
        job = self.jobs["inner"] = Job("inner", "独り言の文を覚えています", 0, len(pairs) * reps)

        def work_shared():
            try:
                for _ in range(reps):
                    for i in self.brain.rng.permutation(len(pairs)):
                        if self.stop.is_set():
                            return
                        n, a = pairs[i]
                        with self.lang_lock:
                            self.brain.learn_sequence(sentence(n, a))
                        job.done += 1
                        time.sleep(0.001)
                self.meta["sentences"] = len(pairs)
                self.save()
                self._event("inner", f"独り言の文を {len(pairs)} 組覚えました（{time.time() - job.started:.0f}秒）")
            finally:
                self.jobs.pop("inner", None)

        def work():
            try:
                inner = Brain()
                for _ in range(reps):
                    for i in inner.rng.permutation(len(pairs)):
                        if self.stop.is_set():
                            return
                        n, a = pairs[i]
                        inner.teach([CUE], sentence(n, a), store=False)
                        job.done += 1
                        time.sleep(0.001)
                inner.save(self.inner_path)
                with self.lang_lock:
                    self.inner = inner
                self._event("inner", f"独り言の文を {len(pairs)} 組覚えました（{time.time() - job.started:.0f}秒）")
            finally:
                self.jobs.pop("inner", None)
        threading.Thread(target=work_shared if self.shared_inner else work, daemon=True).start()
        return "独り言の文を覚え始めました"

    def inner_sentence(self, concepts: list[str]) -> list[str] | None:
        """いま舞台で燃えている概念から、文を1つ作る。

        話題（燃えている「もの」のうちいちばん強いもの）を言い始めにして、続きは独り言の回路が作る。
        順番の結合（もの → は → ようす）に、考えによる増幅を掛けて「ようす」を選ぶ。
        言い始めまで回路に選ばせる方式は、最初の一語で全部の言葉が同点になり、うまくいかなかった。
        """
        if not self.inner_ready:
            return None
        b = self.brain if self.shared_inner else self.inner
        nouns = [c for c in concepts if c in NOUNS and c in b.assembly]
        if not nouns or not any(c in ADJECTIVES for c in concepts):
            return None
        if self.shared_inner:
            # 聞いたことの文脈は使わず、語順と考えだけで話す。語順の結合だけではしきい値に届かないので、
            # 全体を少しだけ持ち上げる（話そうとする構え）
            words, _ = b.respond([], thought=b.thought_gain(concepts, THOUGHT_GAIN), thought_mode="sequence",
                                 prefix=[nouns[0]], context=False, bias_mv=INNER_BIAS_MV)
        else:
            words, _ = b.respond([CUE], thought=b.thought_gain(concepts, THOUGHT_GAIN),
                                 thought_mode="sequence", prefix=[nouns[0]])
        if len(words) == 3 and words[1] == "は" and words[2].rstrip("。") in ADJECTIVES:
            return words
        return None

    def _update_assoc(self) -> None:
        A = self.th.concept_assoc()
        self.A_norm = (A / np.maximum(A.max(axis=1, keepdims=True), 1e-6)).astype(np.float32)
        np.fill_diagonal(self.A_norm, 1.0)

    def _think_loop(self) -> None:
        while not self.stop.is_set():
            if self.brain is None:
                time.sleep(0.3)
                continue
            if not self.th_ready:
                self._prepare_thinker()
                if not self.th_ready:
                    time.sleep(1.0)
                continue
            t0 = time.perf_counter()
            self._think_window()
            el = time.perf_counter() - t0
            self.speed = 0.8 * self.speed + 0.2 * min(1.0, self.WIN_MS / 1000 / max(el, 1e-6))
            rest = self.WIN_MS / 1000 - el
            if rest > 0:
                time.sleep(rest)

    def _think_window(self) -> None:
        th = self.th
        W = self.WIN_MS
        with self.think_lock:
            if self.settings.mood_to_think and self.affect is not None:
                th.noise_scale = 0.9 + 0.2 * self.affect.arousal
            else:
                th.noise_scale = 1.0
            cnt_g = np.zeros(th.m, dtype=np.float32)
            cnt_c = np.zeros(th.m, dtype=np.float32)
            sample_g = np.arange(th.m) * th.cfg.kg     # 概念ごとに1個ずつ、舞台のニューロンを記録する
            raster = []
            sc_tot = sg_tot = 0
            bias = None
            if self.wm and self.settings.working_memory:
                bias = np.zeros(th.m, dtype=np.float32)
                for c, st in self.wm.items():
                    bias = np.maximum(bias, st * self.A_norm[c])
            for ms in range(W):
                ext = 0.0
                if self.inject:
                    # 聞いた概念：皮質の集団を駆動し、舞台にも直接入れる（目立つ入力が舞台を奪う）。
                    # 最初の100msは、ほかの概念の舞台を少し抑える（注意の切り替え）。
                    c, left = self.inject[0]
                    ext = np.where(th.of_c == c, HEAR_CORTEX_MV, 0.0).astype(np.float32)
                    sup = -HEAR_SUPPRESS if HEAR_MS - left < 100 else 0.0
                    th.G.receive(np.where(th.of_g == c, HEAR_STAGE, sup).astype(np.float32))
                    self.inject[0][1] -= 1
                    if left <= 1:
                        self.inject.pop(0)
                if bias is not None:
                    # 作業記憶：覚えている話題に近い概念ほど、皮質の候補が舞台に届きやすくなる
                    # （上から下へのひいき。Desimone と Duncan の「偏りのある競合」の考え方）
                    cc = np.bincount(th.of_c[th.C.spikes], minlength=th.m).astype(np.float32)
                    th.G.receive((WM_GAIN * cc * bias)[th.of_g])
                sc, sg = th.step(ext)
                if sg.any():
                    cnt_g += np.bincount(th.of_g[sg], minlength=th.m)
                    hit = np.flatnonzero(sg[sample_g])
                    if hit.size:
                        raster.append([ms, hit.tolist()])
                if sc.any():
                    cnt_c += np.bincount(th.of_c[sc], minlength=th.m)
                sc_tot += int(sc.sum())
                sg_tot += int(sg.sum())
            self.t_think += W
            k = float(np.exp(-W / WM_TAU_MS))
            self.wm = {c: st * k for c, st in self.wm.items() if st * k > 0.05}
        hz = cnt_g / th.cfg.kg / W * 1000
        self.stage_hz = hz
        self.cortex_hz = cnt_c / th.cfg.k / W * 1000
        self.c_rate = sc_tot / th.nc / W * 1000
        self.g_rate = sg_tot / th.ng / W * 1000
        self.raster = raster
        self.topic = [int(c) for c in np.flatnonzero(hz >= 40.0)]
        said = self.tracker.feed(hz, self.t_think, W)
        if said:
            u = {"t": time.time(), "words": [th.concepts[c] for c in said]}
            self.thoughts.append(u)
            self.bus.publish("thought", u)
        self.bus.publish("brain", self.brain_frame())

    # ---- 1秒ごとの暮らし ---------------------------------------------------
    def _life_loop(self) -> None:
        last_hist = 0.0
        while not self.stop.wait(1.0):
            if self.brain is None:
                continue
            try:
                if self.settings.spontaneous:
                    self.initiate()
                now = time.time()
                if now - last_hist >= 2.0:
                    with self.lang_lock:
                        snap = self.affect.snapshot()
                    snap["urge"] = round(self.urge(), 3)
                    self.mood_hist.append(snap)
                    last_hist = now
                if now - self._last_save > 120:
                    self.save()
            except Exception as e:  # 暮らしのループは止めない
                self._event("error", f"内部のエラー：{e!r}")

    def _state_loop(self) -> None:
        while not self.stop.wait(0.5):
            if self.brain is not None:
                self.bus.publish("state", self.state())

    # ---- 画面に送る情報 -----------------------------------------------------
    def profile(self) -> dict:
        if self.brain is None:
            return {}
        t = self.affect.temperament
        s = self.brain.summary()
        likes = sorted(self.affect.word_valence.items(), key=lambda kv: -kv[1])
        return {
            "name": self.name, "born": self.meta.get("born", ""),
            "temperament": {"sociability": t.sociability, "sensitivity": t.sensitivity,
                            "curiosity": t.curiosity, "optimism": t.optimism, "words": t.describe()},
            "vocab": s["vocab"], "synapses": s["synapses"], "episodes": s["episodes"],
            "stats": {k: s[k] for k in ("heard", "spoken", "taught", "praised", "scolded")},
            "likes": [w for w, v in likes if v > 0.15][:6],
            "dislikes": [w for w, v in reversed(likes) if v < -0.15][:6],
            "neurons": {"language": self.brain.cfg.n * 2,
                        "thinker": (self.th.nc + self.th.ng) if self.th else 0,
                        "concepts": self.th.m if self.th else 0},
        }

    def state(self) -> dict:
        with self.lang_lock:
            snap = self.affect.snapshot()
        return {
            "affect": snap, "urge": round(self.urge(), 3), "sleeping": self.sleeping,
            "waiting_reply": self.initiative_at is not None,
            "jobs": [j.to_dict() for j in self.jobs.values()],
            "thinker_ready": self.th_ready, "inner_ready": self.inner_ready, "speed": round(self.speed, 2),
            "settings": self.settings.to_dict(),
        }

    def brain_frame(self) -> dict:
        th = self.th
        top = np.argsort(-self.stage_hz)[:8]
        return {
            "t": self.t_think, "win": self.WIN_MS,
            "stage": [round(float(x), 1) for x in self.stage_hz],
            "cortex": [round(float(x), 1) for x in self.cortex_hz],
            "c_rate": round(self.c_rate, 2), "g_rate": round(self.g_rate, 2),
            "topic": [th.concepts[c] for c in self.topic],
            "top": [[th.concepts[c], round(float(self.stage_hz[c]), 1)] for c in top if self.stage_hz[c] > 5],
            "raster": self.raster, "speed": round(self.speed, 2),
            "wm": [[th.concepts[c], round(st, 2)] for c, st in sorted(self.wm.items(), key=lambda kv: -kv[1])],
        }

    def graph(self) -> dict:
        if not self.th_ready:
            return {"nodes": [], "edges": []}
        with self.think_lock:
            A = self.th.concept_assoc()
        A = (A + A.T) / 2
        np.fill_diagonal(A, 0)
        uniq: dict[tuple[int, int], float] = {}
        for i in range(self.th.m):
            for j in np.argsort(-A[i])[:3]:
                if A[i, j] > 0:
                    uniq[(min(i, int(j)), max(i, int(j)))] = round(float(A[i, j]), 2)
        return {"nodes": self.th.concepts, "edges": [[i, j, w] for (i, j), w in uniq.items()]}

    def associations(self, word: str) -> dict:
        tokens = tokenize(word)
        token = tokens[0] if tokens else word
        with self.lang_lock:
            nxt, ctx = self.brain.associations(token)
        out = {"word": token, "next": nxt, "context": ctx,
               "valence": self.affect.word_valence.get(token)}
        if self.th_ready and word in self.th.index:
            with self.think_lock:
                A = self.th.concept_assoc()
            i = self.th.index[word]
            order = np.argsort(-A[i])[:6]
            out["thinker"] = [[self.th.concepts[j], round(float(A[i, j]), 2)] for j in order if A[i, j] > 0]
        return out

    def init_payload(self) -> dict:
        return {
            "exists": self.brain is not None,
            "profile": self.profile(),
            "messages": list(self.messages)[-120:],
            "thoughts": list(self.thoughts)[-40:],
            "events": list(self.events)[-120:],
            "mood_hist": list(self.mood_hist),
            "state": self.state() if self.brain is not None else None,
            "graph": self.graph(),
            "files": self.data_files(),
        }
