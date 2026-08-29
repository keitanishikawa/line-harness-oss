# Colab より速い GPU をどこで借りるか（2026 年 8 月時点）

## 先に結論

| 目的 | おすすめ | 理由 |
|---|---|---|
| **YOLO の学習を安く回したい** | **Vast.ai の RTX 4090**（$0.13〜0.5/h 前後） | YOLO は 24GB VRAM で十分足りる。H100 は明確に過剰 |
| **中断されたくない / 本番前の最終学習** | **RunPod Secure Cloud** または **Lambda** | SLA つき。学習が途中で落ちない |
| **Claude Code をその GPU 上で動かしたい** | **RunPod**（SSH + 永続 Volume） | ここが Colab との決定的な差。後述 |
| **本当に大きいモデルを回す** | Lambda / CoreWeave の H100・H200・B200 | Colab には H100 以上の選択肢がそもそも無い |

**YOLO を回すだけなら「Colab より高性能な GPU」を追う必要はあまりありません。**
効いてくるのは GPU の速さより、**中断されないこと**と **Claude Code から触れること**です。

---

## Colab の何が本当に問題なのか

単価だけ見ると Colab は意外と健闘しています。Colab Pro は $9.99/月で 100 コンピュートユニット、
A100 40GB は約 5.40 CU/時なので、実効 **約 $0.54/GPU 時間**。これは Lambda の A100 $1.99/h より安いです。

問題は値段ではなく、次の 4 点です。

1. **SSH で入れない。** Claude Code は「シェルがある環境」で動く道具です。Colab はノートブック実行環境で
   常設のシェルを外部に開けないため、**Claude Code を Colab 上に常駐させる素直な方法がありません。**
   これが今回の「連携したい」という要望にとって最大の障害です。
2. **セッションが切れる。** 無料枠は 12 時間・アイドル 90 分で切断。Pro+ でも 24 時間まで、
   しかも CU が尽きた瞬間に無料枠の制限まで落とされます。100 CU は A100 40GB でおよそ 18 時間分しかありません。
3. **GPU の割り当てが保証されない。** 「今日は A100 が取れない」が普通に起きます。
4. **永続ディスクがない。** Drive をマウントできますが、データセットの読み込みが遅く、
   学習のたびに転送が発生します。

要するに Colab は「試し打ち」には最高で、「Claude Code に数時間の学習を任せる」用途には構造的に向いていません。

---

## 価格比較（1 GPU あたりの時間単価・USD）

各社の公開値と比較サイトの集計から。**価格は頻繁に動くので、契約前に必ず現地で確認してください。**

| プロバイダ | RTX 4090 (24GB) | A100 (40/80GB) | H100 | 課金形態・性格 |
|---|---|---|---|---|
| **Vast.ai** | **$0.13〜** | $0.39〜0.90 | $1.49〜 | 個人所有 GPU のマーケットプレイス。**最安だが中断あり**、ホストの品質にばらつき |
| **RunPod** | $0.34〜0.69 | — | $2.34〜2.50 | Community（安い）と Secure（SLA つき）の二本立て。**バランス型** |
| **Lambda** | — | $1.29〜1.99 | $2.49〜3.99 | 自社データセンター。99.9% SLA、マネージド。**高いが安定** |
| **CoreWeave** | — | 8GPU ノード $21.60/h | 8GPU ノード $49.24/h（≒$6.16/GPU） | 大規模・ノード単位。予約で最大 60% 引き |
| **Colab Pro** | — | 実効 約 $0.54（A100 40GB） | 提供なし | 月額 $9.99 + CU 従量。**割り当て保証なし・SSH なし** |

補足:

- H100 の相場は 2026 年に入って **ピーク比 64〜75% 下落**しました。以前は手が出なかった H100 も現実的な選択肢になっています。
- 同じ H100 でも Vast.ai の中断ありインスタンスと Lambda のオンデマンドでは **3 倍近い差**があります。
  「安さは Vast.ai、安定は Lambda、中間が RunPod」という整理が実態に合っています。
- Vast.ai の「$0.13〜」はその瞬間の最安リスティングであって、常時その値段で借りられる保証ではありません。

### 日本国内の選択肢

- **GPUSOROBAN** — A100 40GB / 80GB。**月額固定制**で追加課金なし。長期間ずっと回すなら時間課金より読みやすい。
- **さくらインターネット 高火力** — 国内データセンター。データを国外に出せない案件向け。
- 国内勢は概して海外の時間課金より割高ですが、**請求書払い・国内リージョン・日本語サポート**が要る場合は選択肢になります。

---

## YOLO に必要な GPU はどのくらいか

過剰投資を避けるための目安です。

| 用途 | 必要 VRAM の目安 | 妥当な GPU |
|---|---|---|
| `yolo11n` / `s`、imgsz=640、batch=16 | 6〜10GB | RTX 3090 / 4090、T4 でも動く |
| `yolo11m` / `l`、imgsz=640〜960 | 12〜20GB | RTX 4090、A100 40GB |
| `yolo11x`、imgsz=1280、大きな batch | 24GB 超 | A100 80GB、H100 |

**大半のケースで RTX 4090（24GB）が最もコスパの良い着地点**です。
H100 が効くのは「1280px で x モデルを大きな batch で回す」ような領域で、
そこに行く前に `imgsz` と `batch` の調整で足りることがほとんどです。

VRAM が足りずに `CUDA out of memory` で落ちる場合は、まず `batch` を半分にするか
`batch=-1`（自動調整）を試してください。GPU を上のクラスに変えるのはその後です。

---

## Claude Code を GPU マシン上で動かす

**これが Colab を離れる最大の理由です。** RunPod / Lambda / Vast.ai はいずれも SSH で入れる
普通の Linux マシンなので、Claude Code をその上で直接動かせます。

```bash
# 1. ポッドを SSH つきで起動（PyTorch テンプレート + 永続 Volume を選ぶ）
ssh root@<pod-host> -p <port> -i ~/.ssh/id_ed25519

# 2. Node.js 22 以上を入れて Claude Code を入れる
curl -fsSL https://deb.nodesource.com/setup_22.x | bash - && apt-get install -y nodejs
npm install -g @anthropic-ai/claude-code

# 3. 切断対策に tmux 内で動かす（ssh が切れても学習と会話が生き残る）
tmux new -s work
claude
```

ポイント:

- **永続 Volume（`/workspace` など）にデータセットと `runs/` を置く。** ポッドを止めても消えません。
- **必ず `tmux` か `screen` の中で動かす。** 回線が切れても学習が死にません。
- ポッドを停止し忘れると課金が続きます。学習が終わったら止めること。**Colab と違って自動では止まりません。**

### 手元の Claude Code から、実行だけリモートに飛ばす方法

GPU マシンに Claude Code を入れたくない場合は、このキットの `--remote` を使ってください。
手元で会話し、実行だけ GPU マシンで走ります。

```bash
./ulx remote-init root@<pod-host> --remote-dir /workspace/ulx
./ulx --remote root@<pod-host> --remote-dir /workspace/ulx setup
./ulx --remote root@<pod-host> --remote-dir /workspace/ulx train --set model=yolo11s.pt data=data.yaml epochs=100
./ulx --remote root@<pod-host> --remote-dir /workspace/ulx status
```

---

## Ultralytics Platform / MCP という別ルート

自分で GPU を借りず、Ultralytics 自身のクラウド（Platform）に学習を投げる道もあります。
コミュニティ製の MCP サーバーを Claude Code に繋ぐと、チャットからデータセット登録・学習・推論を操作できます。

```bash
claude mcp add ultralytics --env ULTRALYTICS_API_KEY=ul_xxxxx -- npx -y ultralytics-mcp@latest
claude mcp list   # 接続できているか確認
```

- API キーは Ultralytics Platform のアカウントで発行します（`ul_` で始まる形式）。
- 学習は Ultralytics 側のクラウドで走ります。**自分のデータを外部サービスに預けることになる**ため、
  業務データを扱う場合は社内の情報取り扱い規程を先に確認してください。
- これらは Ultralytics の公式ドキュメントに載った機能ではなく、**コミュニティ実装**です。
  本番運用の前に自分で中身を確認することをおすすめします。

自前のデータを自前の GPU で回すなら、このキット（`ulx`）のほうが依存が少なく、素直です。

---

## 発注前のチェックリスト

- [ ] そのデータを社外のクラウドに置いてよいか（特に Vast.ai は個人所有マシンのマーケットプレイス）
- [ ] 中断されたら困る学習か。困るなら Community / Interruptible ではなく Secure / On-Demand を選ぶ
- [ ] 必要 VRAM を見積もったか（上の表。多くの場合 24GB で足りる）
- [ ] データセットの転送時間を計算に入れたか（数十 GB あると GPU 時間より転送が支配的になる）
- [ ] 停止忘れを防ぐ手当てをしたか（学習終了後に自動停止、または予算アラート）

---

## 出典

- [RunPod vs Vast.ai vs Lambda Labs: GPU価格比較2026 — PromptQuorum](https://www.promptquorum.com/ja/local-llms/cloud-gpu-rental-comparison-2026)
- [RunPod vs Lambda vs Vast.ai: GPU Pricing 2026 — Tech Insider](https://tech-insider.org/runpod-vs-lambda-vs-vast-ai-2026/)
- [GPU Cloud Pricing Comparison 2026: H100 From $2.01/hr — Spheron](https://www.spheron.network/blog/gpu-cloud-pricing-comparison-2026/)
- [クラウドGPU比較 RunPod Vast.ai Lambda Paperspace — CORE SPEC](https://corespec-pc.com/column_cloud_gpu_comparison.html)
- [Top Google Colab Alternatives (August 2026) — Thunder Compute](https://www.thundercompute.com/blog/colab-alternatives-for-cheap-deep-learning-in-2025)
- [Google Colab Alternatives: 8 GPU Clouds Compared (2026) — Spheron](https://www.spheron.network/blog/google-colab-alternatives-8-gpu-clouds-compared-2026/)
- [米国で広がる「個人向けGPU従量課金レンタル」市場の全体像と、日本展開の可能性【2026年版】 — Zenn](https://zenn.dev/kakuremi/articles/gpu-rental-market-us-japan-2026)
- [I built an MCP server to control Ultralytics Platform from AI clients — Ultralytics Community](https://community.ultralytics.com/t/i-built-an-mcp-server-to-control-ultralytics-platform-from-ai-clients/2101)
- [amanharshx/ultralytics-mcp — GitHub](https://github.com/amanharshx/ultralytics-mcp)

> 価格・提供 GPU はいずれも 2026 年 8 月時点の調査です。相場の変動が速い領域なので、
> 実際の契約前に各社サイトで必ず現在値を確認してください。
