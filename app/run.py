"""擬似アマデウス アプリを起動する。

    python app/run.py                 # いつもの個体で起動し、ブラウザで画面を開く
    python app/run.py --name 二号     # 別の個体（app/individuals/二号/）
    python app/run.py --no-browser    # 画面を自動で開かない
    python app/run.py --port 8800
    python app/run.py --window        # ブラウザではなく独立した窓で開く（pip install pywebview が必要）

止めるときは Ctrl+C。記憶は自動で保存されます。
"""

from __future__ import annotations

import argparse
import signal
import sys
import time
import webbrowser
from pathlib import Path

APP = Path(__file__).resolve().parent
sys.path.insert(0, str(APP))

from core.bus import Bus  # noqa: E402
from core.mind import Mind  # noqa: E402
from server import serve  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", default="main", help="個体のフォルダ名（app/individuals/<名前>/）")
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--no-browser", action="store_true")
    ap.add_argument("--window", action="store_true", help="独立した窓で開く（pywebview）")
    a = ap.parse_args()

    bus = Bus()
    mind = Mind(APP / "individuals" / a.name, bus)
    mind.start()
    try:
        httpd = serve(mind, bus, port=a.port)
    except OSError:
        print(f"  ポート {a.port} が使われています。--port で別の番号を指定してください")
        mind.shutdown()
        return
    url = f"http://127.0.0.1:{a.port}/"
    print()
    print("  擬似アマデウス を起動しました")
    print(f"  画面: {url}")
    print("  止めるときは Ctrl+C（記憶は自動で保存されます）")
    print()
    if a.window:
        try:
            import webview  # pywebview。Mac では Safari と同じ WebKit で窓を出す
        except ImportError:
            print("  pywebview が入っていないので、ブラウザで開きます（pip install pywebview）")
        else:
            title = mind.name or "Amadeus"
            webview.create_window(title, url, width=1320, height=860, min_size=(980, 640))
            webview.start()          # 窓を閉じるまでここで止まる（Mac では主スレッドで動かす必要がある）
            print("\n  窓が閉じられました。保存しています…")
            mind.shutdown()
            httpd.shutdown()
            print("  おやすみなさい")
            return
    if not a.no_browser:
        webbrowser.open(url)

    stop = {"flag": False}

    def on_sig(*_):
        stop["flag"] = True
    signal.signal(signal.SIGINT, on_sig)
    signal.signal(signal.SIGTERM, on_sig)
    while not stop["flag"]:
        time.sleep(0.3)
    print("\n  保存しています…")
    mind.shutdown()
    httpd.shutdown()
    print("  おやすみなさい")


if __name__ == "__main__":
    main()
