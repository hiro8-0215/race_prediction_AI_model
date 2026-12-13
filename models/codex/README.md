# 四つのレースシリーズの予測モデル

## 4シリーズの比較研究

**[総合報告書 PDF](output/pdf/race_study.pdf)**　｜　[5群の全32条件を操作して比較](output/factorial/report.html)　｜　[統計結果・データ出典・再現手順](output/factorial/README.md)

選手とチームを同時に除いたときの誤差増加を、個別の除外結果と照合しました。移籍、供給元、コース形状、年間得点と順位変動も検証しています。

[第3段階の報告書](output/field/README.md) と [競技・コース別の比較図](output/field/report.html) では、地図から計算したカーブ密度と直線相当距離、過去のチーム・メーカー別タイム差、技術世代変更前後の違いを検証しています。

[第2段階の報告書](output/extension/README.md) と [追加項目の比較図](output/extension/report.html) では、区間長・車両仕様・配点の詳細を追加して再検証した結果を確認できます。[未使用大会の追試計画](output/extension/PROTOCOL.md) には2027年FE開幕戦の暫定予測も掲載しています。

[研究報告書と再現手順](output/research/README.md) に、共通の入力から情報群を一つずつ除いて再学習した結果をまとめました。[結果を図表で見る](output/research/report.html) では、単戦の誤差変化、年度別の差、選手ごとの累積得点と順位の推移を確認できます。

## 単戦予測の実行方法

共通モデルの改訂版は `--method common_v2` で指定します。[改訂版の検証と実行方法](output/common_v2/README.md) に直近成績の合成、得点補正、2026年の比較、次戦の事前予測をまとめています。以下は `models/codex` で実行します。

```powershell
python predict.py race output/improved/examples/f1_grid.csv --method common_v2 --output output/common_v2/f1_example.csv
```

4シリーズをまとめて学習する開催前の単戦予測は `--method common_v1` で実行できます。[共通モデルの精度検証・再現手順](output/common_v1/README.md) に従来方式との比較を掲載しています。

```powershell
python predict.py race output/improved/examples/f1_grid.csv --method common_v1 --output output/common_v1/f1_example.csv
```

開催前の単戦予測では、得点と表彰台確率をシリーズ別に補正します。分析結果と再現手順は [予測誤差の分析と補正](output/race_calibration/README.md) にまとめています。

レビュー後の再学習、採用理由、2026年リプレイ、事前予測と再現手順は [4シリーズのモデルレビュー対応](output/review_v2/README.md) を参照してください。

単戦得点とグリッド確定後の表彰台予測の追加検証は [単戦モデルの改善結果](output/review_v2_tuned/README.md) にまとめています。

F1、WRC（各年の最上位車両クラス）、フォーミュラE、NASCAR Cupが対象です。決勝の上位3台、大会獲得点、シーズン中盤からの累積得点とドライバー順位を予測します。フォーミュラEの年はシーズン終了年です。

## モデルと検証

- ランダムフォレスト、LightGBM、MLP、LightGBMとMLPのハイブリッドを別々に学習・評価します。直近6出走の成績、その成績と学習モデルの合成、レース内の相対順位を学習する方式も比較します。
- 2022〜2025年を1年ずつ評価します。各年の学習と合成重みの推定に、その年より前の結果を使います。2026年用モデルの学習データは2019〜2025年です。2026年中の結果は、各予測時点までの履歴とシーズン中盤の実績として利用します。
- 上位3台は「選んだ3台のうち、実際の上位3台に入った割合」で評価します。得点は平均絶対誤差、シーズン順位は順位の平均絶対誤差を出します。各方式の実測値と直近成績基準を確認できます。
- モデルが使用する項目は、予測時点に確定した履歴と出走・大会条件です。後年の車両世代や出走台数などで極端な標準化値が入るのを防ぐため、MLPの数値入力には上限と下限を設けています。
- 決勝予測の過去検証はアーカイブに載っている登録・結果リストを候補車として使用します。全大会の事前公表時刻までは未監査です。シーズン予測は中盤までの出走履歴から残りの参加を推定します。

## 実行

以下のコマンドは `models/codex` で実行します。プロジェクト直下からの実行例は [フォルダ案内](../../README.md) を参照してください。

```powershell
python -m pip install -r ../../shared/requirements.txt
python fetch_sources.py --years 2019 2020 2021 2022 2023 2024 2025 2026
python prepare_data.py
python train_models.py
python rank_refinement.py
python season_projection.py --trials 500
python quality_report.py
```

グラフも出す場合は `matplotlib` をインストールして `python quality_report.py --plots` を実行します。データ取得先にはネット接続が必要です。取得済みデータは `../../shared/.data-cache` にキャッシュし、再学習には `../../shared/data/races.csv` を使用します。

## 学習済みモデルの利用

`output/models` は2026年の検証に使ったモデル、`output/deployment` は配置用に2026年までで再学習したモデルです。モデルを保存したPythonパッケージと同じバージョンで読み込んでください。自分で作成した、または信頼できる学習済みファイルだけを読み込んでください。

```powershell
python refit_deployment.py
python predict.py race my_entries.csv --models output/deployment --method selected --output output/next_race.csv
python predict.py season my_remaining_schedule.csv --history ../../shared/data/results_with_current_season.csv --models output/deployment --output output/remaining_season.csv
```

決勝予測は大会あたり複数行のエントリー表を、シーズン予測は残り各戦の予定を1大会1行で渡します。共通の必須列は `series`, `season`, `round`, `event`, `meeting`, `event_date`, `cutoff_date` です。決勝には `driver_id`, `driver` も必要です。`series` は `f1`, `wrc`, `formula_e`, `nascar` のどれかです。ドライバーIDと大会・車両情報の例は `../../shared/data/races.csv` で確認できます。シーズン予測の履歴ファイルには、予測する年の完了済みレースを加えてください。

## グリッド確定後の予測更新

F1・フォーミュラE・NASCAR Cupでは、公式のスタート位置が確定した後に `race-grid` モードを使えます。`grid_position` 列に公式スタート位置を入れ、`cutoff_date` にはその情報を使える日を指定します。確定位置を持つエントリーが各大会で8割以上必要です。F1とフォーミュラEでは上位3台と大会得点、NASCARでは大会得点を更新します。

```powershell
python prepare_data.py --output ../../shared/data/races_with_history.csv
python improve_model.py
python grid_update.py
python interval_calibration.py
python predict.py race-grid my_grid.csv --models output/deployment --output output/grid_prediction.csv
```

開催前のレーティング候補を使うときは、`race` に `--rating-models output/improved/deployment` を付けます。開催前のレーティングには、締切日より前に決勝を終えた大会の順位・スタート位置だけを使います。シーズン得点の予測区間は、`output/improved/intervals/calibration.json` がある場合に対象方式へ補正を適用します。

改善候補は2022〜2025年の時系列検証から選び、2026年で再評価しました。2026年は前回も使ったため、今回の比較は再評価として扱います。グリッド版では予測時点が後になるため、開催前のモデル精度とは区別して比較します。結果は `output/improved/grid/comparison.csv`、`output/improved/replay_metrics.csv`、`output/improved/intervals/comparison.csv` にあります。

## 検証結果ファイル

| ファイル | 内容 |
|---|---|
| `output/selected_validation.csv` | 開発期間で選んだ方式の2026年結果と基準値 |
| `output/race_metrics.csv` | 全方式の2026年レース指標 |
| `output/season_metrics.csv` | 全方式の2026年中盤からのシーズン予測指標 |
| `output/rolling_metrics.csv` | 2022〜2025年の時系列検証 |
| `output/race_predictions.csv` | 各大会の上位3台予測・得点予測と実績 |
| `output/season_predictions.csv` | 得点と順位の推移、得点の10〜90パーセンタイル予測区間 |

予測区間はシミュレーションの分布です。実際に区間へ入った割合は検証表に `points_interval_coverage` として載せます。NASCARの選手権得点は当該年の再設定を適用し、大会獲得点の単純累計も出します。WRCの獲得点指標は対象車種で出走した分を集計します。下位クラスでの得点や個別の処分がある場合、公式の選手権ポイントと差が生じます。

## データ出典

- F1の結果・得点・規則関連情報は [F1DB](https://github.com/f1db/f1db/releases/tag/v2026.23.0) を使用します。
- WRCの大会得点は [FIAの選手権表](https://www.fia.com/events/world-rally-championship/season-2026/standings) で、車両クラスとエントリーは [年別エントリーの公開集計](https://en.wikipedia.org/wiki/2026_World_Rally_Championship) で確認します。
- フォーミュラEは [公式大会結果](https://www.fiaformulae.com/en/results-and-standings) と [FIA選手権表](https://www.fia.com/events/abb-fia-formula-e-world-championship/season-2025-2026/standings) を照合します。
- NASCARは [公式大会結果](https://www.nascar.com/nascar-cup-series/2025/schedule/) の公開配信データを使用します。シーズン集計は [2026年Chaseの規則](https://www.nascar.com/news-media/2026/08/31/the-chase-101-how-nascars-new-championship-format-works/) と [従来のプレーオフ規則](https://www.nascar.com/nascar-cup-series/2025-playoffs/) に基づきます。
