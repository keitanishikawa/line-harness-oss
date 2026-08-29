# Ultralytics 作業ルール（このディレクトリ配下）

Claude Code がこのディレクトリで作業するときの決めごと。

## 大前提

- `ultralytics` / `torch` は **`.venv-ul/` の中にしか入れない**。`pip install` を素の環境で打たない。
- 学習・推論は **必ず `./ulx` 経由**で実行する。`yolo` コマンドを直接叩かない。
  ログが構造化されず、進捗の追跡もできなくなるため。
- `ulx` の出力は常に JSON。パースして必要な値だけ読むこと。ログ全文を読み込まない。

## 手順

1. **最初に必ず** `./ulx doctor` を実行し、`runtime.cuda_available` を確認する。
   - `false` なら、その旨とおおよその所要時間をユーザーに伝えてから進める（CPU 学習は数十倍遅い）。
   - `venv_present: false` なら `./ulx setup` から。
2. 学習は `./ulx train`（バックグラウンド）。**`--foreground` は使わない。**
   セッションが数時間ブロックされ、ユーザーが何もできなくなる。
3. `train` が返した `run_id` を控え、進捗は `./ulx status <run_id>` で取る。
   - 待ち時間中に `sleep` で粘らない。状況を報告してターンを終え、次の依頼時に確認する。
4. 学習が終わったら `best_weights` のパスを使って `./ulx predict` で確認する。

## やってはいけないこと

- `runs/` 配下を手で編集・削除しない（学習結果と履歴が壊れる）。
- `.ulx/` 配下のメタ JSON を手で書き換えない（`ulx` が状態管理に使っている）。
- 走っている学習を `kill` で直接止めない。`./ulx stop <run_id>` を使う（プロセスグループごと止める）。
- 大きなデータセットや `.pt` ファイルを git に足さない（`.gitignore` 済み。無理に追加しない）。

## よく使うコマンド

```bash
./ulx doctor
./ulx train --config configs/example.train.json --set epochs=100
./ulx status <run_id>
./ulx logs <run_id> --tail 40
./ulx stop <run_id>
./ulx predict --weights runs/<run_id>/weights/best.pt --source ./samples
./ulx export --weights runs/<run_id>/weights/best.pt --format onnx
python3 -m unittest discover -s tests
```

リモート GPU を使う場合は全コマンドの先頭に `--remote user@host` を足すだけ。

## 学習パラメータの目安

`configs/example.train.json` が出発点。迷ったらここから動かす。

- `model`: まず `yolo11n.pt`（nano）で回して配線を確かめ、それから `s` / `m` に上げる。
- `imgsz`: 既定 640。小さい物体を拾いたいときだけ 960 / 1280 に上げる（VRAM を強く食う）。
- `batch`: VRAM が足りずに落ちる（CUDA out of memory）ときは半分にする。`batch=-1` で自動調整も可。
- `epochs`: 100 が標準。`status` の mAP が頭打ちなら早めに `stop` してよい。
- `device`: GPU 1 枚なら `0`、2 枚なら `0,1`。
