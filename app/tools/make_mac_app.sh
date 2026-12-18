#!/bin/bash
# Mac の「アプリケーション」に Amadeus.app を作る。Dock に置いてダブルクリックで起動できる。
#   bash app/tools/make_mac_app.sh            → ~/Applications/Amadeus.app
#   bash app/tools/make_mac_app.sh /Applications
# 中身はこのリポジトリを起動するだけの小さな入れ物なので、リポジトリを動かしたら作り直してください。
set -e
REPO="$(cd "$(dirname "$0")/../.." && pwd)"
DEST="${1:-$HOME/Applications}"
APPDIR="$DEST/Amadeus.app"
mkdir -p "$APPDIR/Contents/MacOS" "$APPDIR/Contents/Resources"

cat > "$APPDIR/Contents/Info.plist" <<PLIST
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
<dict>
  <key>CFBundleName</key><string>Amadeus</string>
  <key>CFBundleDisplayName</key><string>Amadeus</string>
  <key>CFBundleIdentifier</key><string>local.kokodeusu.amadeus</string>
  <key>CFBundleVersion</key><string>0.1</string>
  <key>CFBundlePackageType</key><string>APPL</string>
  <key>CFBundleExecutable</key><string>Amadeus</string>
  <key>LSMinimumSystemVersion</key><string>11.0</string>
  <key>NSHighResolutionCapable</key><true/>
</dict>
</plist>
PLIST

cat > "$APPDIR/Contents/MacOS/Amadeus" <<SH
#!/bin/bash
cd "$REPO"
if [ ! -d .venv ]; then
  /usr/bin/python3 -m venv .venv && ./.venv/bin/pip install -q -r requirements.txt -r app/requirements-mac.txt
fi
exec ./.venv/bin/python app/run.py --window > "\$HOME/Library/Logs/Amadeus.log" 2>&1
SH
chmod +x "$APPDIR/Contents/MacOS/Amadeus"
echo "作りました: $APPDIR"
echo "初回は準備に数分かかります。ログは ~/Library/Logs/Amadeus.log にあります。"
