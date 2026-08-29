# Ultralytics × Claude Code 連携キット (`ulx`)

Ultralytics (YOLO) の学習・推論を **Claude Code から直接運転する**ための最小構成です。
`ulx` という単一ファイルの CLI が 1 個入っているだけで、それ以外に依存はありません。

---

## そもそも「連携」とは何をすることか

Claude Code は Bash を実行できるので、原理的には `pip install ultralytics` して
`yolo train ...` と打てば、それだけで「連携」はできています。にもかかわらず素朴にやると
必ず次の 3 つで詰まります。

| 詰まりどころ | 何が起きるか | `ulx` の対処 |
|---|---|---|
| **学習が長い** | `yolo train` は数時間かかる。Claude Code の Bash がその間ずっとブロックされ、会話が進まない | 学習をバックグラウンドに切り離し、`run_id` を即返す。進捗は `status` で取りに行く |
| **出力が読めない** | ultralytics は進捗バーを大量に吐く。Claude がログの海から mAP を探すのは非効率でトークンも食う | 出力は全部 JSON。`results.csv` を解析して epoch・mAP だけを構造化して返す |
| **環境が壊れる** | torch を素の環境に入れると他のプロジェクトを巻き込む | `.venv-ul/` に隔離。`ulx` 自体は標準ライブラリのみで動く |

つまり `ulx` は **「Claude Code にとって読みやすい形の Ultralytics ラッパー」** です。

### 連携方式は 3 つある。どれを選ぶか

| 方式 | 中身 | 向いている場面 |
|---|---|---|
| **A. CLI ラッパー（このキット）** | Claude Code が Bash で `./ulx` を叩く | **既定の選択。** ローカル / 自前 GPU / 借りた GPU すべてで同じ手順が使える |
| B. MCP サーバー | `ultralytics-mcp` などを `claude mcp add` で接続 | Ultralytics **Platform**（同社のクラウド学習基盤）を使う場合。API キー必須、学習は向こうのクラウドで走る |
| C. 素の CLI 直叩き | Claude Code が `yolo train` を直接実行 | 5 分で終わる試し打ちだけ |

B は公式ドキュメントではなくコミュニティ実装で、Platform のアカウントと `ul_` で始まる
API キーが要ります（`claude mcp add ultralytics --env ULTRALYTICS_API_KEY=ul_xxx -- npx -y ultralytics-mcp@latest`）。
自前のデータで自前の GPU を回すなら A のほうが素直です。詳細は
[docs/gpu-providers.md](docs/gpu-providers.md) の末尾も参照してください。

---

## セットアップ

```bash
cd tools/ultralytics

./ulx setup            # .venv-ul/ を作り ultralytics を入れる（uv があれば uv を使う）
./ulx doctor           # GPU / CUDA / ultralytics のバージョンを JSON で確認
```

`doctor` の `runtime.cuda_available` が `false` なら、そのマシンでは CPU 学習になります。
YOLO の CPU 学習は GPU の数十倍遅いので、実質「動作確認専用」と考えてください。

> 動作確認だけを CPU でやりたい場合は `./ulx setup --cpu`（CUDA なしの軽い torch が入る）。

---

## 使い方

### 学習

```bash
# 設定ファイルで
./ulx train --config configs/example.train.json

# その場で上書き
./ulx train --config configs/example.train.json --set epochs=100 batch=32 device=0

# 設定ファイルなしでも可
./ulx train --set model=yolo11n.pt data=coco8.yaml epochs=10
```

即座にこう返ります（学習は裏で走り続けます）。

```json
{
  "ok": true,
  "run": { "run_id": "train-20260829-140501", "state": "running", "pid": 12345, ... },
  "next": ["./ulx status train-20260829-140501", "./ulx logs train-20260829-140501 --tail 40"]
}
```

### 進捗を見る

```bash
./ulx status train-20260829-140501   # 1 件だけ
./ulx status                          # 全件
./ulx runs                            # 一覧（軽い）
./ulx logs train-20260829-140501 --tail 40
./ulx stop train-20260829-140501      # プロセスグループごと停止
```

`status` は `epochs_done` と `progress`（`results.csv` の最終行＝最新の loss と mAP）、
`best_weights` のパスを返します。Claude Code はこれを見て「あと何 epoch か」「精度は伸びているか」を
判断できます。

### 推論・エクスポート

```bash
./ulx predict --weights runs/train-20260829-140501/weights/best.pt --source ./samples --conf 0.4
./ulx export  --weights runs/train-20260829-140501/weights/best.pt --format onnx
```

`predict` は検出結果（クラス名・信頼度・座標）を JSON で返すので、Claude Code が
そのまま集計や後処理に使えます。

### GPU マシンをリモートで使う

手元の Claude Code はそのままに、実行だけ GPU マシンへ飛ばせます。

```bash
./ulx remote-init user@gpu-host --remote-dir ~/ulx      # ulx 本体を送り込む（1 回だけ）
./ulx --remote user@gpu-host setup
./ulx --remote user@gpu-host doctor
./ulx --remote user@gpu-host train --set model=yolo11n.pt data=coco8.yaml epochs=100
./ulx --remote user@gpu-host status
```

`--remote` を付けると、同じ引数がそのまま ssh 越しに実行されます。覚えるコマンドは増えません。

---

## ディレクトリ構成

```
tools/ultralytics/
├── ulx                     # 本体（標準ライブラリのみ・単一ファイル・scp 1 個で持ち運べる）
├── CLAUDE.md               # Claude Code がここで作業するときの運用ルール
├── configs/                # 学習設定（JSON）
├── docs/gpu-providers.md   # Colab より速い GPU をどこで借りるか
├── tests/test_ulx.py       # 標準ライブラリの unittest（ultralytics 不要で通る）
├── .venv-ul/               # setup で作られる（git 管理外）
└── runs/                   # 学習成果物（git 管理外）
```

## テスト

```bash
cd tools/ultralytics && python3 -m unittest discover -s tests
```

偽の `yolo` 実行ファイルを使うので、GPU も ultralytics も無い環境で通ります。
