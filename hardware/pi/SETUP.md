# Raspberry Pi の準備（実機が届いたら）

ここに書いた手順は、実機がない状態で公式の資料をもとに書いたものです。**まだ実機で通していません。**
途中で違うところがあれば、そのとき直します。

## 1. OS を入れる

1. Mac に「Raspberry Pi Imager」を入れる（公式サイト raspberrypi.com/software）
2. 「Raspberry Pi OS (64-bit)」を選んで microSD に書き込む
3. 書き込む前の設定（歯車のボタン）で次を決めておく
   - ホスト名：`amadeus-body`（なんでもよい）
   - ユーザー名とパスワード
   - Wi-Fi（Mac と同じネットワーク）
   - SSH を有効にする

## 2. Mac から Pi に入る

```
ssh ユーザー名@amadeus-body.local
```

## 3. I2C を有効にする（PCA9685 を使うため）

```
sudo raspi-config
# 3 Interface Options → I5 I2C → Yes
sudo reboot
```

確かめ方：`i2cdetect -y 1` で `40` が表示されれば PCA9685 が見えています。

## 4. 必要なものを入れる

```
sudo apt update
sudo apt install -y python3-picamera2 python3-gpiozero python3-numpy python3-venv i2c-tools libportaudio2
python3 -m venv --system-site-packages ~/body-env
source ~/body-env/bin/activate
pip install sounddevice adafruit-circuitpython-servokit
```

`--system-site-packages` をつけるのは、picamera2 が apt でしか入らないためです。

## 5. このリポジトリを持ってくる

```
git clone https://github.com/koko0402/kokodeusu.git
cd kokodeusu/hardware
```

## 6. 順番に確かめる（サーボ用の電池はまだつながない）

| 順番 | コマンド | 見ること |
| --- | --- | --- |
| 1 | `rpicam-hello -t 3000` | カメラの映像が出るか（画面がないときは `rpicam-still -o test.jpg`） |
| 2 | `arecord -l` | USB マイクが一覧に出るか |
| 3 | `python3 pi/sensor_check.py` | 10秒間に カメラ約300・超音波約160・音約625 が届くか。手を近づけると距離が変わるか |
| 4 | （ここでサーボ用の電池をつなぐ） | |
| 5 | `python3 pi/servo_test.py pan 1450` | 首が真ん中を向くか |
| 6 | `python3 pi/servo_test.py left 1500` | 左車輪が止まっているか。回るなら 1480〜1520 で止まる値を探す |
| 7 | `python3 pi/servo_test.py left 1700` | 前に進む向きに回るか（逆なら付け方か配線を確かめる） |
| 8 | `python3 pi/servo_test.py sweep` | 首を左右に振る |

止まる値（6番）が 1500 でなかったら、`body/brainstem.py` の
`ContinuousServo(FS90R)` を `ContinuousServo(FS90R, trim_us=見つけた値-1500)` に書き換えます。

## 7. 動かす

### 分離型（おすすめ）：脳は Mac、身体は Pi

Pi で：
```
python3 pi/body_server.py --brain <Mac の IP アドレス>
```
Mac で：
```
cd kokodeusu/hardware
python3 pi/brain_host.py --body amadeus-body.local
```
Mac の IP アドレスは「システム設定 → Wi-Fi → 詳細」で見られます。

### 1台型：Pi だけで動かす

```
python3 pi/run_onboard.py --seconds 60
```
最後に出る「実時間の何倍」が 1.0 を下回るなら、Pi では計算が間に合っていません。そのときは分離型を使います。

## 困ったとき

- **車輪が止まらない**：Ctrl+C で止めると車輪も止まる。止まらないときはサーボ用の電池を外す
- **Pi が急に再起動する**：サーボの電気を Pi からとっていないか確かめる（必ず別の電池から）
- **距離がいつも「測れない」**：Echo の抵抗（1kΩ と 2kΩ）の向きと、GND がつながっているかを確かめる
