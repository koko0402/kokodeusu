"""ブロック図と配線図（SVG）を作る。数値やピンを変えたらこれを動かし直す。

    python docs/make_diagrams.py
"""

from __future__ import annotations

from pathlib import Path

OUT = Path(__file__).resolve().parent
FONT = "'Hiragino Sans','Hiragino Kaku Gothic ProN','Noto Sans JP','Yu Gothic',Meiryo,IPAGothic,sans-serif"
INK, SUB, LINE = "#1f2328", "#59636e", "#d0d7de"
BLUE, GREEN, ORANGE, RED, BLACK, PURPLE = "#2f6fdf", "#1a7f37", "#d4660f", "#cf222e", "#24292f", "#8250df"


class Svg:
    def __init__(self, w: int, h: int) -> None:
        self.w, self.h = w, h
        self.items: list[str] = []

    def rect(self, x, y, w, h, fill="#fff", stroke=LINE, r=8, sw=1.5):
        self.items.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="{r}" fill="{fill}" '
                          f'stroke="{stroke}" stroke-width="{sw}"/>')

    def text(self, x, y, s, size=14, color=INK, weight="normal", anchor="start"):
        s = s.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
        self.items.append(f'<text x="{x}" y="{y}" font-size="{size}" fill="{color}" font-weight="{weight}" '
                          f'text-anchor="{anchor}">{s}</text>')

    def line(self, pts, color=INK, sw=2.0, dash=None, arrow=False):
        d = " ".join(f"{x},{y}" for x, y in pts)
        extra = f' stroke-dasharray="{dash}"' if dash else ""
        mk = f' marker-end="url(#arrow-{color[1:]})"' if arrow else ""
        self.items.append(f'<polyline points="{d}" fill="none" stroke="{color}" stroke-width="{sw}" '
                          f'stroke-linejoin="round"{extra}{mk}/>')

    def circle(self, x, y, r, fill, stroke="none"):
        self.items.append(f'<circle cx="{x}" cy="{y}" r="{r}" fill="{fill}" stroke="{stroke}"/>')

    def save(self, path: Path) -> None:
        colors = {BLUE, GREEN, ORANGE, RED, BLACK, PURPLE, SUB}
        markers = "".join(
            f'<marker id="arrow-{c[1:]}" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" '
            f'orient="auto-start-reverse"><path d="M0,0 L10,5 L0,10 z" fill="{c}"/></marker>' for c in colors)
        body = "\n".join(self.items)
        path.write_text(
            f'<svg xmlns="http://www.w3.org/2000/svg" width="{self.w}" height="{self.h}" '
            f'viewBox="0 0 {self.w} {self.h}" font-family="{FONT}">\n<defs>{markers}</defs>\n'
            f'<rect width="100%" height="100%" fill="#ffffff"/>\n{body}\n</svg>\n', encoding="utf-8")


def block_diagram() -> None:
    s = Svg(1300, 640)
    s.text(30, 44, "人工脳に身体を持たせる構成（分離型：脳は Mac、身体は Raspberry Pi）", 22, weight="bold")
    s.text(30, 72, "感覚は Pi で集めて Wi-Fi で送り、Mac の上のスパイキング回路が反射と判断を行う。命令は 20ms ごとに Pi へ返す。", 14, SUB)

    # 脳
    s.rect(30, 100, 500, 510, fill="#f6f8fa", stroke=BLUE, sw=2)
    s.text(50, 132, "脳　MacBook Air M1", 18, BLUE, "bold")
    s.rect(50, 150, 460, 62, fill="#fff")
    s.text(66, 176, "P1 考える回路（皮質 ＋ 考えの舞台）", 15, weight="bold")
    s.text(66, 198, "入力がなくても考えが続く。今後ここから「やりたいこと」を下へ送る", 13, SUB)
    s.rect(50, 222, 460, 50, fill="#fff", stroke=LINE)
    s.text(66, 252, "P2 海馬・睡眠（予定）", 15, SUB, "bold")
    s.rect(50, 282, 460, 230, fill="#fff", stroke=BLUE)
    s.text(66, 308, "脳幹・中脳の反射（今回つくった回路、LIF 約 400 個）", 15, weight="bold")
    rows = ["首振りのリズム（CPG：2集団が抑え合い、疲れで交代）",
            "上丘：動くものへ首を向ける（自分の動きは打ち消す）",
            "危険 × 首の角度 → 曲がる左 / 右（勝者総取り）",
            "バンパーの痛み → 下がりながら反対へ（引っこめ反射）",
            "驚き：音の鳴り始めですくむ（自分の音は随伴発射で抑える）",
            "前進：いつも少し前へ（探索の欲求のかわり）"]
    for i, r in enumerate(rows):
        s.text(76, 336 + i * 28, "・" + r, 13.5)
    s.line([(280, 212), (280, 222)], SUB, 1.5)
    s.line([(280, 272), (280, 282)], SUB, 1.5)
    s.rect(50, 524, 220, 72, fill="#eef4ff", stroke=BLUE)
    s.text(64, 550, "符号化（感覚 → スパイク）", 13.5, weight="bold")
    s.text(64, 572, "網膜 ON/OFF・距離の場所細胞", 12.5, SUB)
    s.text(64, 589, "蝸牛16帯・固有感覚・痛み", 12.5, SUB)
    s.rect(290, 524, 220, 72, fill="#fff3e8", stroke=ORANGE)
    s.text(304, 550, "読み出し（スパイク → 命令）", 13.5, weight="bold")
    s.text(304, 572, "押す側 − 引く側の発火率", 12.5, SUB)
    s.text(304, 589, "首は神経積分器で角度に", 12.5, SUB)

    # 通信
    s.text(675, 290, "Wi-Fi（UDP）", 16, PURPLE, "bold", "middle")
    s.line([(810, 330), (540, 330)], GREEN, 2.5, arrow=True)
    s.text(675, 352, "感覚：画像・距離・音・バンパー", 12.5, GREEN, anchor="middle")
    s.line([(540, 400), (810, 400)], ORANGE, 2.5, arrow=True)
    s.text(675, 422, "命令：首と車輪（20ms ごと）", 12.5, ORANGE, anchor="middle")
    s.text(675, 456, "0.5 秒届かなければ", 12, SUB, anchor="middle")
    s.text(675, 474, "Pi が自分で車輪を止める", 12, SUB, anchor="middle")

    # 身体
    s.rect(820, 100, 450, 510, fill="#f6f8fa", stroke=GREEN, sw=2)
    s.text(840, 132, "身体　Raspberry Pi 4", 18, GREEN, "bold")
    sens = [("カメラ（Camera Module 3）", "CSI ケーブル・30コマ/秒"),
            ("超音波 HC-SR04 × 2（首の上・車体の前）", "GPIO23/24 と GPIO16/20（抵抗で 3.3V に）"),
            ("USB マイク", "16kHz・1本（方向はわからない）"),
            ("バンパー（マイクロスイッチ × 2）", "GPIO5 / GPIO6")]
    for i, (a, b) in enumerate(sens):
        y = 150 + i * 62
        s.rect(840, y, 410, 52, fill="#fff", stroke=GREEN)
        s.text(856, y + 22, a, 14, weight="bold")
        s.text(856, y + 42, b, 12.5, SUB)
    s.rect(840, 410, 410, 52, fill="#fff", stroke=ORANGE)
    s.text(856, 432, "PCA9685 サーボドライバ（I2C）", 14, weight="bold")
    s.text(856, 452, "ch0 首 SG90 ／ ch1 左車輪 FS90R ／ ch2 右車輪 FS90R", 12.5, SUB)
    s.rect(840, 474, 410, 120, fill="#fff", stroke=RED)
    s.text(856, 498, "電源（2系統に分ける）", 14, RED, "bold")
    s.text(856, 522, "Pi：モバイルバッテリー 5V 3A → USB-C", 13)
    s.text(856, 546, "サーボ：単3ニッケル水素 × 4（4.8V）→ PCA9685 の V+", 13)
    s.text(856, 570, "GND は全部つなぐ。サーボを Pi の 5V ピンから取らない", 13, RED)
    s.save(OUT / "block_diagram.svg")


def wiring() -> None:
    s = Svg(1240, 1060)
    s.text(30, 44, "配線図（Raspberry Pi 4 の 40 ピン）", 22, weight="bold")
    s.text(30, 72, "ピン番号は基板の端子の番号（物理ピン番号）。GPIO 番号はかっこ内。USB 端子が下になる向きで、左の列が奇数番。", 14, SUB)
    hx, hy, dy = 600, 120, 26
    pin_xy = {}
    for n in range(1, 41):
        col = (n - 1) % 2
        row = (n - 1) // 2
        pin_xy[n] = (hx + (20 if col else -20), hy + row * dy)
    s.rect(hx - 50, hy - 22, 100, 20 * dy + 18, fill="#1d2a1e", stroke="#1d2a1e", r=6)
    s.text(hx, hy + 20 * dy + 14, "USB 端子側 ↓", 11, "#9aa7b0", anchor="middle")
    used = {1: ("3.3V", ORANGE), 2: ("5V", RED), 3: ("SDA (GPIO2)", GREEN), 5: ("SCL (GPIO3)", GREEN),
            9: ("GND", BLACK), 14: ("GND", BLACK), 16: ("GPIO23", BLUE), 18: ("GPIO24", BLUE),
            20: ("GND", BLACK), 25: ("GND", BLACK), 29: ("GPIO5", BLUE), 31: ("GPIO6", BLUE),
            30: ("GND", BLACK), 34: ("GND", BLACK), 36: ("GPIO16", BLUE), 38: ("GPIO20", BLUE)}
    stub = 130   # ピンからこの長さだけ色つきの線を出し、その上に名前を書く
    ends = {}
    for n, (x, y) in pin_xy.items():
        left = n % 2 == 1
        s.text(x + (-11 if left else 11), y + 3.5, str(n), 9.5, "#c9d1d9", anchor="end" if left else "start")
        if n in used:
            name, c = used[n]
            ex = hx - 50 - stub if left else hx + 50 + stub
            s.line([(x, y), (ex, y)], c, 2.5)
            s.circle(x, y, 7, c, "#fff")
            s.text((hx - 56) if left else (hx + 56), y - 5, name, 12, c, "bold", "end" if left else "start")
            ends[n] = (ex, y)
        else:
            s.circle(x, y, 4.5, "#6e7781")
    pin_xy = ends   # ここから先の配線は、名前の外側の端につなぐ

    # ---- HC-SR04（右上） ----
    bx, by = 940, 110
    s.rect(bx, by, 250, 150, fill="#fff", stroke=BLUE, sw=2)
    s.text(bx + 16, by + 28, "超音波 HC-SR04（首の上）", 16, weight="bold")
    s.text(bx + 16, by + 48, "5V で動く。Echo は 5V で返ってくる", 12, SUB)
    hp = {"VCC": by + 72, "Trig": by + 94, "Echo": by + 116, "GND": by + 138}
    for k, y in hp.items():
        s.circle(bx, y, 5, INK)
        s.text(bx + 12, y + 4, k, 13)
    x2, y2 = pin_xy[2]
    s.line([(x2, y2), (800, y2), (800, hp["VCC"]), (bx - 5, hp["VCC"])], RED, 2.5)
    x16, y16 = pin_xy[16]
    s.line([(x16, y16), (830, y16), (830, hp["Trig"]), (bx - 5, hp["Trig"])], BLUE, 2.5)
    x14, y14 = pin_xy[14]
    s.line([(x14, y14), (815, y14), (815, hp["GND"]), (bx - 5, hp["GND"])], BLACK, 2.5)
    # 分圧（Echo → 1kΩ → GPIO24、GPIO24 → 2kΩ → GND）
    ex = 880
    s.line([(bx - 5, hp["Echo"]), (ex, hp["Echo"]), (ex, 300)], BLUE, 2.5)
    s.rect(ex - 9, 300, 18, 44, fill="#fff7d6", stroke=INK, r=2)
    s.text(ex + 16, 327, "1kΩ", 13, weight="bold")
    jy = 372
    x18, y18 = pin_xy[18]
    s.line([(ex, 344), (ex, jy)], BLUE, 2.5)
    s.circle(ex, jy, 5, BLUE)
    s.line([(x18, y18), (850, y18), (850, jy), (ex, jy)], BLUE, 2.5)
    s.line([(ex, jy), (ex, 390)], BLACK, 2.5)
    s.rect(ex - 9, 390, 18, 44, fill="#fff7d6", stroke=INK, r=2)
    s.text(ex + 16, 417, "2kΩ", 13, weight="bold")
    x20, y20 = pin_xy[20]
    s.line([(ex, 434), (ex, 456), (840, 456), (840, y20), (x20, y20)], BLACK, 2.5)
    s.rect(925, 300, 300, 140, fill="#fff8f8", stroke=RED)
    s.text(944, 326, "⚠ 必ず抵抗で電圧を下げる（2個とも）", 14, RED, "bold")
    s.text(944, 350, "Pi の GPIO は 3.3V まで。", 13)
    s.text(944, 372, "Echo の 5V を直接つなぐと壊れる。", 13)
    s.text(944, 396, "5V × 2k / (1k + 2k) ≈ 3.3V", 13, SUB)
    s.text(944, 420, "Trig は 3.3V のままで動く", 13, SUB)

    # ---- PCA9685（左上） ----
    px, py = 60, 110
    s.rect(px, py, 280, 190, fill="#fff", stroke=ORANGE, sw=2)
    s.text(px + 16, py + 28, "PCA9685 サーボドライバ", 16, weight="bold")
    s.text(px + 16, py + 48, "I2C アドレス 0x40（初期値）", 12, SUB)
    pp = {"VCC": py + 76, "SDA": py + 100, "SCL": py + 124, "GND": py + 148}
    for k, y in pp.items():
        s.circle(px + 280, y, 5, INK)
        s.text(px + 268, y + 4, k, 13, anchor="end")
    s.text(px + 16, py + 178, "V+ / GND 端子：サーボ用電池", 12.5, RED)
    for n, k, c, xx in ((1, "VCC", ORANGE, 375), (3, "SDA", GREEN, 390), (5, "SCL", GREEN, 405), (9, "GND", BLACK, 420)):
        x, y = pin_xy[n]
        s.line([(px + 285, pp[k]), (xx, pp[k]), (xx, y), (x, y)], c, 2.5)

    # サーボ
    sy = 340
    for i, (name, ch, note) in enumerate((("首 SG90", 0, "角度サーボ ±70°"), ("左車輪 FS90R", 1, "連続回転"),
                                          ("右車輪 FS90R", 2, "連続回転・逆向きに付く"))):
        y = sy + i * 64
        s.rect(60, y, 220, 50, fill="#fff3e8", stroke=ORANGE)
        s.text(74, y + 22, f"{name}　→ ch{ch}", 14, weight="bold")
        s.text(74, y + 41, note, 12, SUB)
        s.line([(280, y + 25), (315, y + 25), (315, py + 190)], ORANGE, 2)
    s.text(60, sy + 205, "サーボの線：茶＝GND　赤＝V+　橙＝信号", 13, SUB)
    s.rect(60, 560, 290, 140, fill="#fff8f8", stroke=RED)
    s.text(76, 586, "サーボ用電池（単3ニッケル水素 × 4）", 14, RED, "bold")
    s.text(76, 610, "＋ → PCA9685 の V+　− → GND", 13)
    s.text(76, 634, "V+ と GND の間に 470µF のコンデンサ", 13)
    s.text(76, 658, "（動き始めの電圧の落ち込みを防ぐ）", 12.5, SUB)
    s.text(76, 684, "Pi の GND ともつながる（PCA9685 の中で）", 12.5, SUB)
    s.line([(345, 560), (345, py + 190)], RED, 2.5, dash="6 4")

    # ---- バンパー（左下） ----
    bx2, by2 = 230, 720
    s.rect(bx2, by2, 150, 125, fill="#fff", stroke=BLUE, sw=2)
    s.text(bx2 + 14, by2 + 26, "バンパー", 15, weight="bold")
    s.text(bx2 + 14, by2 + 48, "マイクロスイッチ×2", 12.5, SUB)
    s.text(bx2 + 14, by2 + 72, "左 → GPIO5", 13)
    s.text(bx2 + 14, by2 + 94, "右 → GPIO6", 13)
    s.text(bx2 + 14, by2 + 116, "もう片方は GND へ", 12, SUB)
    for n, yy in ((29, by2 + 66), (31, by2 + 88)):
        x, y = pin_xy[n]
        xx = x - (12 if n == 29 else 24)
        s.line([(x, y), (xx, y), (xx, yy), (bx2 + 150, yy)], BLUE, 2.5)
    x25, y25 = pin_xy[25]
    s.line([(x25, y25), (x25 - 36, y25), (x25 - 36, by2 + 110), (bx2 + 150, by2 + 110)], BLACK, 2.5)

    # ---- 2個目の超音波（車体の前に固定、右下） ----
    cx, cy = 940, 630
    s.rect(cx, cy, 250, 150, fill="#fff", stroke=BLUE, sw=2)
    s.text(cx + 16, cy + 28, "超音波 HC-SR04（車体の前）", 16, weight="bold")
    s.text(cx + 16, cy + 48, "首が横を向いていても前が見える", 12, SUB)
    cp = {"VCC": cy + 72, "Trig": cy + 94, "Echo": cy + 116, "GND": cy + 138}
    for k, y in cp.items():
        s.circle(cx, y, 5, INK)
        s.text(cx + 12, y + 4, k, 13)
    s.circle(800, hp["VCC"], 5, RED)   # 首の超音波と同じ 5V から分ける
    s.line([(800, hp["VCC"]), (800, cp["VCC"]), (cx - 5, cp["VCC"])], RED, 2.5)
    x36, y36 = pin_xy[36]
    s.line([(x36, y36), (822, y36), (822, cp["Trig"]), (cx - 5, cp["Trig"])], BLUE, 2.5)
    x30, y30 = pin_xy[30]
    s.line([(x30, y30), (811, y30), (811, cp["GND"]), (cx - 5, cp["GND"])], BLACK, 2.5)
    ex2 = 895
    s.line([(cx - 5, cp["Echo"]), (ex2, cp["Echo"]), (ex2, 800)], BLUE, 2.5)
    s.rect(ex2 - 9, 800, 18, 44, fill="#fff7d6", stroke=INK, r=2)
    s.text(ex2 + 16, 827, "1kΩ", 13, weight="bold")
    jy2 = 866
    x38, y38 = pin_xy[38]
    s.line([(ex2, 844), (ex2, jy2)], BLUE, 2.5)
    s.circle(ex2, jy2, 5, BLUE)
    s.line([(x38, y38), (866, y38), (866, jy2), (ex2, jy2)], BLUE, 2.5)
    s.line([(ex2, jy2), (ex2, 884)], BLACK, 2.5)
    s.rect(ex2 - 9, 884, 18, 44, fill="#fff7d6", stroke=INK, r=2)
    s.text(ex2 + 16, 911, "2kΩ", 13, weight="bold")
    x34, y34 = pin_xy[34]
    s.line([(ex2, 928), (ex2, 948), (852, 948), (852, y34), (x34, y34)], BLACK, 2.5)

    # ---- カメラ・マイク・電源（下） ----
    s.rect(60, 900, 760, 140, fill="#f6f8fa", stroke=LINE)
    s.text(76, 928, "ピン以外の接続", 15, weight="bold")
    s.text(76, 956, "カメラ：基板の「CAMERA」端子に平たいケーブル（金色の面を HDMI 側に）", 13)
    s.text(76, 980, "マイク：USB 端子のどれか　／　Pi の電源：モバイルバッテリー 5V 3A → USB-C", 13)
    s.text(76, 1004, "首の上にカメラと1個目の超音波を一緒に載せる（同じ方向を見る）", 13)
    s.text(76, 1028, "最初はサーボ電池を外して pi/sensor_check.py で確かめてからサーボをつなぐ。I2C は raspi-config で有効に", 12.5, RED)
    s.save(OUT / "wiring.svg")


if __name__ == "__main__":
    block_diagram()
    wiring()
    print("docs/block_diagram.svg と docs/wiring.svg を作りました")
