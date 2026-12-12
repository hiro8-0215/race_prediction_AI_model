# Antigravity v3 モデル改善レポート（`antigravity_v3`）

本フォルダは親リポジトリを複製し、2025年以前の前進検証のみに基づいてモデル・特徴量・選択ルール・シーズン点予測を改善した検証環境です（2026年は1回限りのリプレイとして厳格に分離し、確率合計=3・前進検証リークなし・既存回帰テスト11件すべてを検証済み）。

## 主な変更点

1. **モデル選択ルールの適正化**（`train_models.py`, `grid_review.py`）
   - 離散的で分散が大きい `top3_hit_rate` 単一の95%CIゲートを見直し、適正スコアである **Brierスコアの95%CI改善＋`top3_hit_rate` の非劣性** を採用基準に導入しました。
   - これにより、グリッド確定後の全3シリーズ（F1・フォーミュラE・NASCAR）で `grid_logit` が自動採用され、2026年リプレイにおける `v2` の退行（F1 -5.8pt / FE -3.9pt / NASCAR -6.5pt）が解消されました。
2. **単戦MAE用（L1残差回帰）とシーズン累積用（L2期待値残差回帰）の分離**（`model_training.py`, `season_projection.py`, `predict.py`, `train_models.py`）
   - ゼロ過剰・右裾の得点分布に対する L2 学習 vs L1 評価のミスマッチを解消するため、直近基準（`points_baseline`）からの **残差学習** と LightGBM の **`regression_l1`（単戦MAE用）** を導入しました。
   - 一方で多戦累積シミュレーション（11〜18戦の和）でL1の中央値バイアスが蓄積するのを防ぐため、シーズン予測時には不偏な **L2残差回帰器（条件付き期待値）** を用いる2系統設計に分離しました。
   - あわせて、過去16戦の指数減衰特徴量（`exp_points`, `exp_podium`, `exp_quality`）およびレース内・チーム内相対特徴量（`field_points_edge`, `field_quality_edge`, `team_points_edge`）を追加し、MLPの正則化強化（`alpha=1.2`, `early_stopping=True`）と `hybrid` 重み候補の拡張（`1.0` を許容）を行いました。
3. **WRC 路面別モデルの指数時間減衰化**（`model_training.py`）
   - `surface_form` のドライバー過去戦績（半減期270日）およびチーム戦績（半減期365日）に指数時間減衰と実効サンプル数縮小を導入し、シーズン間の体制・マシン変化への追従性を改善しました。
4. **公式得点の点予測を中央値（median）へ変更**（`season_projection.py`）
   - NASCARのChase 2000点リセット境界のような二峰性分布では平均値が現実には起きない中間値を出し L1 誤差（MAE）を増幅するため、`predicted_championship_points` をシミュレーション標本の中央値に変更しました（参考列として平均値 `predicted_championship_points_mean` と `chase_probability` も出力）。
5. **80%予測区間補正**（`interval_calibration.py`）
   - シミュレーション幅による適応型スケーリングも2025年以前の前進検証で比較しましたが、従来の加法的スケーリング（`sqrt(h)`）が全4シリーズで被覆率・幅ともに優位だったため、従来方式を維持しました。

## 採用方式（2025年以前の前進検証のみで決定）

| シリーズ | 開催前 表彰台 / 大会得点 | グリッド確定後 表彰台 / 大会得点 | シーズン 累積獲得点 / 公式選手権得点 / 順位 |
|---|---|---|---|
| F1 | `form_blend` / `lightgbm` | `grid_logit` / `grid_rank` | `recent_form` / `recent_form` / `recent_form` |
| WRC | `hybrid` / `form_blend` | — | `recent_form` / `wrc_surface_form` / `wrc_surface_form` |
| フォーミュラE | `recent_form` / `lightgbm` | `grid_logit` / `grid_rank` | `form_blend` / `random_forest` / `mlp` |
| NASCAR | `random_forest` / `lightgbm` | `grid_logit` / `grid_rank` | `hybrid` / `mlp` / `nascar_joint` |

## 精度比較（`review_v2` vs `antigravity_v3`）

### 1. 開催前・単戦（大会得点MAE / 表彰台的中率 / Brier）

| シリーズ | 指標 | 2025年まで（基準 → v2 → **v3**） | 2026年リプレイ（旧方式 → v2 → **v3**） |
|---|---|---|---|
| F1 | 大会得点MAE | 3.494 → 3.494 → **3.375**（CI -0.169〜-0.069） | 3.343 → 3.343 → **2.982**（-10.8%、有意） |
| F1 | 表彰台的中率 / Brier | 57.8% / 0.0920 → 同左 → **57.3% / 0.0851** | 47.8% / 0.0890 → 同左 → **52.2% / 0.0796** |
| WRC | 大会得点MAE | 6.332 → 6.219 → **6.133**（CI -0.309〜-0.083） | 6.391 → 6.391 → **6.263**（CI -0.236〜-0.014） |
| WRC | 表彰台的中率 / Brier | 45.4% / 0.1917 → 51.4% / 0.1739 → **50.9% / 0.1715** | 43.6% / 0.1974 → 38.5% / 0.1879 → **41.0% / 0.1836**（※指数減衰 `wrc_surface_form` 単体は 43.6% / 0.1756 / MAE 6.103） |
| フォーミュラE | 大会得点MAE | 5.091 → 5.091 → **4.709**（CI -0.481〜-0.283） | 5.641 → 5.641 → **5.104**（-9.5%、有意） |
| NASCAR | 大会得点MAE | 9.189 → 8.780 → **8.725**（CI -0.533〜-0.398） | 9.591 → 9.591 → **9.473**（-0.118点） |
| NASCAR | 表彰台Brier | 0.0753 → 0.0753 → **0.0670** | 0.0660 → 0.0755 → **0.0657** |

### 2. グリッド確定後・単戦（2026年リプレイ：旧グリッド方式との比較）

| シリーズ | 指標 | 旧グリッド方式 | v2 採用 | **v3 採用（`grid_logit`）** |
|---|---|---:|---:|---:|
| F1（23大会） | 表彰台的中率 / Brier | 65.2% / 0.0647 | 59.4% / 0.0768 | **65.2% / 0.0647**（+5.8pt回復） |
| フォーミュラE（17大会） | 表彰台的中率 / Brier | 39.2% / 0.1192 | 35.3% / 0.1205 | **39.2% / 0.1192**（+3.9pt回復） |
| NASCAR（36大会） | 表彰台的中率 / Brier | 31.5% / 0.0660 | 25.0% / 0.0755 | **26.9% / 0.0644**（Brier最良） |

### 3. シーズン予測（2025年以前の前進検証 & 2026年リプレイ）

- **2025年以前（5シーズン）**：中央値予測の導入により、NASCAR公式得点MAEは `305.25 → 256.24点`、最終順位MAEは `4.41 → 4.38位` へ改善。WRC公式得点MAE（`16.32 → 15.29`）・順位MAE（`4.53 → 4.43`）、フォーミュラE公式得点MAE（`22.12 → 20.96`）も改善。
- **2026年リプレイ（1シーズン）**：NASCARでは2025年以前最良だった `mlp` が公式得点に選ばれ `207.13点` となりましたが、同条件で中央値予測を使った他方式（`random_forest` 126.55点、`nascar_joint` 161.68点、`lightgbm` 167.72点、`hybrid` 167.98点）はいずれも v2 の `171.71点` を改善しており、中央値予測の有効性自体は2026年でも一貫しています。シーズンモデル選択時のバリアンス・安定性評価（早期終了MLPの分散抑制）が次期課題です。

## 再現手順（`antigravity_v3` ディレクトリ内で実行）

```powershell
$env:PYTHONPATH = '..\.data-cache\deps'
$env:PYTHONIOENCODING = 'utf-8'
foreach ($series in @('f1', 'wrc', 'formula_e', 'nascar')) {
    $case = "output/review_v3/$series"
    python train_models.py --series $series --output $case
    python interval_calibration.py --reference $case --output "$case/intervals"
    python refit_deployment.py --series $series --validated "$case/models" --output output/review_v3/release
}
python grid_review.py
python review_report.py
python -m unittest discover -s tests -v
```
