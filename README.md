# レース予測 AI 研究モデル（F1 / WRC / フォーミュラE / NASCAR Cup）

4つのモータースポーツ競技（**F1**・**WRC Rally1**・**フォーミュラE**・**NASCAR Cup**）を対象に、**厳格な予測締切（リークゼロ）プロトコル**のもとで「**全競技に共通して効く普遍的シグナル**」と「**競技固有のシグナル**」を検証・比較するための予測モデル群と実験アーカイブです。

---

## リポジトリ構成

| パス | 内容 |
|---|---|
| [`shared/data/`](shared/data/) | 4シリーズ共通のレース結果（`races.csv`）、グリッド付き履歴（`races_with_history.csv`）、公表時刻付きスナップショット（`published_inputs.json`）、NASCAR ステージ・得点調整データ |
| [`shared/requirements.txt`](shared/requirements.txt) | 共通 Python 依存パッケージ |
| `shared/.data-cache/` | 一次ソースキャッシュおよびローカル依存ライブラリ（Git 管理外） |
| [`run.py`](run.py) | 各モデルフォルダを作業ディレクトリとしてテスト・学習・予測を実行する統一ランチャー |
| [`models/codex/`](models/codex/README.md) | ベースライン／v2 系統の開発コード、共通実験コード、テスト、学習済みモデルと検証結果 |
| [`models/antigravity_v3/`](models/antigravity_v3/README.md) | **v3**：共通コア（Tier 0/1）と切り離し競技固有アドオン（Tier 2：`data/addons/`）のアブレーション検証環境 |
| [`models/antigravity_v4/`](models/antigravity_v4/output/review_v4/README.md) | **v4**：全着順 Plackett-Luce（`plackett_luce`）＋ 4シリーズ階層プーリング（`pooled_pl`）＋ 正則化・評価基盤刷新 |
| [`reports/`](reports/) | 分析・引き継ぎ用レポート（[`ai_handoff_analysis_v3_v4.json`](reports/ai_handoff_analysis_v3_v4.json)、[`model_review.json`](reports/model_review.json)、[`model_reanalysis.json`](reports/model_reanalysis.json)、[`model_environment.json`](reports/model_environment.json)） |

---

## モデル系統と主な知見

### 1. データ分離アーキテクチャ（Tier 0 / 1 / 2）
- **Tier 0（純・共通コア）**：4シリーズ共通の過去着順・得点・大会条件・時間減衰 Elo（`core_elo_*`）・指数減衰フォーム・レース内標準化相対特徴量（`SHARED_RELATIVE_FEATURES`）
- **Tier 1（共通スタート順）**：予選後の公式スタート位置 `grid_position`（F1 / フォーミュラE / NASCAR）
- **Tier 2（切り離し競技固有アドオン：`data/addons/`）**：予選タイム差・降格幅・FPペース・WRC出走順・NASCAR ラップリード率などを別 CSV に分離保管し、前進検証の **95% 信頼区間ゲート** を通過したターゲットのみ採用

### 2. v3 → v4 での主な検証結果（`<= 2025` 前進検証で確定・2026年は事後調整なしの最終確認）
- **v3 アブレーションの知見**（[`models/antigravity_v3/output/review_v3/ablation_comparison.csv`](models/antigravity_v3/output/review_v3/ablation_comparison.csv)）：
  - **NASCAR（グリッド確定後）**では、ラップリード率・プラクティス・予選詳細などの Tier 2 アドオンが `<= 2025`（Brier `-0.00055`, 95%CI `-0.00103..-0.00006`）および 2026年（Brier `0.0639`, Spearman `0.433 → 0.477`）の両方で有意に改善。
  - 一方、**開催前モデル**への過去週末履歴の一括投入は過去着順 Elo との多重共線性により 2026 年の環境変化で過学習しやすく、Tier 0 共通コアの方が高い汎化性能を示しました。
- **v4 モデリング刷新（P1 + P2 + P3 + P5）**（[`models/antigravity_v4/output/review_v4/README.md`](models/antigravity_v4/output/review_v4/README.md)）：
  - **P5（高カーディナリティ ID 除外・MLP 修正）**：`driver_id` / `team` / `circuit` 等の One-Hot 除外と MLP 安定化により、フォーミュラE の 2022–2025 OOF で `mlp` の Spearman が `0.079 → 0.241`、`form_blend` の表彰台的中率が `30.7% → 38.0%`（`recent_form` 35.4% を上回る全指標1位）へ改善。
  - **P2（全着順 Plackett-Luce）**：DNF 右側打切り対応の全着順ランキングモデル（`plackett_luce` / `grid_pl`）を導入。WRC 2022–2025 OOF で `plackett_luce` が的中率 `54.7%`・Spearman `0.4942`・NDCG@3 `0.5206` で全手法1位、フォーミュラE グリッド後 2026 年では `grid_pl` により得点 MAE が `5.39 → 4.89`（有意改善）。
  - **P3（4シリーズ階層プーリング `pooled_pl`）**：4シリーズ共通の相対重みから学習されたシリーズ別予測可能性スケール $\alpha_s$ は **F1 (`1.413`) > WRC (`1.237`) > フォーミュラE (`0.918`) > NASCAR (`0.797`)** となり、各競技の偶然性・実力反映度の違いを定量化。フォーミュラE 2022–2025 OOF で Spearman 全手法1位（`0.3285`）を記録し、開催前得点・シーズン順位モデルに採択。
  - **シーズン公式得点（NASCAR 2026）**：保守的シーズン選択と中央値予測により、公式最終得点 MAE が旧方式 `164.99`（v2: `171.71`）から **`133.22`**（`-31.77`点）へ大幅改善。

---

## クイックスタート

リポジトリルートで実行します。初回セットアップ時は依存パッケージをインストールしてください。

```powershell
python -m pip install -r shared/requirements.txt
```

### テストの実行

```powershell
python run.py codex test
python run.py antigravity_v3 test
python run.py antigravity_v4 test
```

### 予測の実行例

```powershell
# Codex モデルで予測
python run.py codex predict.py race output/improved/examples/f1_grid.csv --output output/f1_sample.csv

# antigravity_v4 で共通データ・公表情報・階層プーリングモデルを指定して予測
python run.py antigravity_v4 predict.py race output/improved/examples/f1_grid.csv --history ../../shared/data/races_with_history.csv --published-inputs ../../shared/data/published_inputs.json --method pooled_pl --output output/f1_shared_sample.csv
```

> [!NOTE]
> `run.py` は指定したモデルのフォルダ（`models/<model>/`）を作業ディレクトリにして実行します。モデルフォルダ内で直接コマンドを実行する場合は、共通キャッシュ参照のため `--cache ../../shared/.data-cache` 等を指定してください。各モデルの詳細な仕様・検証レポートはそれぞれの `README.md` を参照してください。
