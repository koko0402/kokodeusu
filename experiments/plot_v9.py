"""出来事の記憶を実際の雑談で試した結果の図 → results/v9_events.png"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from experiments.plot_v3 import INK  # noqa: E402
from experiments.plot_v4 import BLUE, GRAY, hbars  # noqa: E402


def main():
    R = ROOT / "results"
    q = json.loads((R / "v9_events_talk.json").read_text())["まとめ"]
    s = json.loads((R / "v9_swap_events.json").read_text())["まとめ"]
    fig, axs = plt.subplots(1, 2, figsize=(13, 5.0))
    fig.subplots_adjust(wspace=0.55, top=0.8, bottom=0.2, left=0.14, right=0.96)
    fig.text(0.02, 0.92, "語とつなぎの語を組で覚える回路は、実際の雑談でも「どの語がどの役か」を区別できた", fontsize=14, color=INK)
    labels = ["結びつきあり", "語順なし", "言葉の集まり", "学習なし"]
    hbars(axs[0], labels, [q[c]["正解"] for c in labels], [BLUE, GRAY, GRAY, GRAY], q["語の重なりの上限"],
          "語の集まりの上限", xmax=1.1)
    axs[0].text(0, -0.12, f"試験用の会話80本・{q['結びつきあり']['問題']}問。文の2語を隠し、片方の役（〜に・〜を など）だけを聞く。\n"
                f"点線は、語の集まりで正しい文を思い出せたときの上限（{q['語の重なりの上限']:.0%}）",
                transform=axs[0].transAxes, fontsize=9, color="#777777", va="top", linespacing=1.5)
    axs[0].set_title("役を聞いて、隠した語を答える", loc="left", fontsize=12.5, color=INK, pad=10)
    hbars(axs[1], labels, [s[c]["聞いた文のほうを強く感じた"] for c in labels], [BLUE, GRAY, GRAY, GRAY], 0.5,
          "半々", xmax=1.1)
    axs[1].text(0, -0.12, f"{s['結びつきあり']['文']}文。聞いた文と、2語の役を入れ替えた文（娘に本を→本に娘を）の\n"
                "どちらを「聞いたことがある」と強く感じるか", transform=axs[1].transAxes, fontsize=9, color="#777777",
                va="top", linespacing=1.5)
    axs[1].set_title("役を入れ替えた文を見分ける", loc="left", fontsize=12.5, color=INK, pad=10)
    for ax in axs:
        for sp in ("top", "right", "bottom"):
            ax.spines[sp].set_visible(False)
        ax.spines["left"].set_color("#bbbbbb")
        ax.tick_params(length=0, labelsize=11, colors=INK)
    fig.savefig(R / "v9_events.png", dpi=150)


if __name__ == "__main__":
    main()
