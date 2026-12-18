"""「もの は ようす。」の文を作るための材料。

経験ファイル（data/experiences.txt）で同じ出来事に出てきた「もの」と「ようす」の組を集める。
どの言葉が「もの」か「ようす」かは、人が決めて書いた表（品詞はまだ自分で学ばない。簡略化）。
"""

from __future__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
EXPERIENCES = ROOT / "data" / "experiences.txt"

CUE = "<思う>"   # 独り言を言うときの合図（口には出さない）

NOUNS = ("猫 犬 雨 空 海 夜 朝 夢 星 月 光 風 鳥 魚 公園 学校 友達 音楽 電気 ニューロン 実験 布団 "
         "宇宙 冬 夏 春 秋 雪 虹 波 窓 脳 コンピュータ 花 桜 紅葉 本 コーヒー パン プリン アイス 涙 授業").split()
ADJECTIVES = ("あたたかい まぶしい 苦い おいしい 冷たい 静か 気持ちいい かわいい やわらかい 丸い きれい 遠い "
              "不思議 自由 青い 広い 暑い 白い さみしい 赤い 楽しい 難しい 甘い 速い 嬉しい").split()


def sentence(noun: str, adj: str) -> list[str]:
    """「猫 / は / かわいい。」の3語。文字列から区切ると「はかわいい。」のようにひらがなが
    つながってしまうので、語に分けた形で直接作る。"""
    return [noun, "は", adj + "。"]


def make_pairs(path: Path = EXPERIENCES) -> list[tuple[str, str]]:
    pairs: set[tuple[str, str]] = set()
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip() or line.lstrip().startswith("#"):
            continue
        ws = line.split()
        for n in ws:
            if n in NOUNS:
                for a in ws:
                    if a in ADJECTIVES:
                        pairs.add((n, a))
    return sorted(pairs)
