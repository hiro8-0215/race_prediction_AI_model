# 4シリーズのモデルレビュー対応

対象はF1、WRC Rally1、フォーミュラE、NASCAR Cupです。単戦の表彰台と大会得点、およびシーズン途中からの累積獲得点、選手権得点、順位を検証しました。採用方式は2025年以前の予測で決め、確認済みの2026年はリプレイとして扱いました。

## 再現手順

`models/codex` で実行します。LightGBMがインストール済みなら、1行目のキャッシュ指定は省略できます。元の週末フィードを再取得した場合は `python prepare_nascar_stages.py` で生成済みのステージ学習データを再作成できます。

```powershell
$env:PYTHONPATH = '../../shared/.data-cache/deps'
$env:PYTHONIOENCODING = 'utf-8'
foreach ($series in @('f1', 'wrc', 'formula_e', 'nascar')) {
    $case = "output/review_v2/$series"
    python train_models.py --series $series --output $case
    python interval_calibration.py --reference $case --output "$case/intervals"
    python refit_deployment.py --series $series --validated "$case/models" --output output/review_v2/release
}
python grid_review.py
python review_report.py
python -m unittest discover -s tests -v
python verify_review.py
```

既定の予測CLIは2026年のリプレイ用モデルと2027年以降の運用モデルを予測年で切り替えます。

```powershell
python predict.py race output/improved/examples/f1_grid.csv --output output/review_v2/reproduction/f1_prerace.csv
python predict.py race-grid output/improved/examples/f1_grid.csv --output output/review_v2/reproduction/f1_grid.csv
python predict.py race-grid output/review_v2/reproduction/f1_mixed_cutoffs.csv
```

最後のコマンドは締切が混在する22台を検出し、終了コード2を返します。公式の出走表・グリッドまで照合する場合は `--require-published-field` を追加し、締切に公表後のタイムゾーン付き時刻を指定します。2026年のF1オーストラリアGPの最終グリッドは3月8日03:00 UTCから使えます。[FIA文書55](https://www.fia.com/system/files/decision-document/2026_australian_grand_prix_-_final_starting_grid.pdf)

## 検証の読み方

- 単戦の採用には、同じ大会の単純基準との差について、対応付きブートストラップ5,000回の95%信頼区間全体が改善側にあることを求めました。グリッド版で複雑な表彰台候補を採用する場合は、開催前方式とスタート位置順の双方に対してこの条件を使いました。
- シーズンでは累積獲得点、公式選手権得点、順位ごとに、年度ごとの単純基準に対する相対誤差を比較しました。平均と1標準誤差の合計が基準を下回る候補から選びました。各シリーズの2026年最終成績は1シーズン分なので、最終指標の95%区間欄は空白です。
- 累積系列について大会を単位とした区間は、そのシーズン内の差を記述します。年度をまたぐ比較ではシーズンを単位にしました。
- 80%区間の補正には、各年より前に作った学習外予測の残差と、過年度の季中予測区間から外れた誤差だけを使いました。最終戦と残り全大会について、実測被覆率と平均区間幅を出しました。
- フォーミュラEのPit Boostは2025年導入です。2025年以前に適用情報を学習して別年度で検証できる年数が足りないため、2026年の同一大会でLightGBM候補を比較し、採用は保留しました。
- NASCARの候補は決勝とステージを同じ試行で生成し、各年の配点、2025年以降の最速ラップ加点、旧プレーオフ最終戦のChampionship 4例外を反映しました。デイトナ予選デュエルの組分けは公表情報が揃わない場合に標本化します。個別の失格処理は独立にモデル化していません。公表済み順位で初期状態を補い、記録の空白は配点規則で再計算します。[旧配点](https://www.nascar.com/news-media/2019/02/08/nascar-driver-points-awarded-per-race/) [2026年Chase](https://www.nascar.com/news-media/2026/08/31/the-chase-101-how-nascars-new-championship-format-works/)
- 過去データに最終資料から復元した出走・グリッド情報が含まれます。公表時刻が確認できた記録は出典付きで保存し、それ以外は公表時点を確認できていないと記録しました。日付だけ分かる記録は現地日の終わりから利用します。NASCAR第35戦の処分を公式発表日と公に確認できた時刻の双方で記録しました。[NASCARの公式発表](https://www.nascar.com/news-media/2026/11/03/2026-cup-series-martinsville-penalties-carson-hocevar-josh-berry-rfk-racing/) [時刻を掲載したRACER](https://racer.com/2026/11/03/nascar-fines-docks-points-from-hocevar-and-berry-for-martinsville-incidents)

## 採用方式と主な結果

| シリーズ | 開催前の表彰台 / 大会得点 | グリッド確定後の表彰台 / 大会得点 | シーズンの累積獲得点 / 公式選手権得点 / 順位 |
|---|---|---|---|
| F1 | 直近6出走 / 直近6出走 | スタート位置順 / グリッド対応回帰 | 直近6出走 / 直近6出走 / 直近6出走 |
| WRC | 路面別成績を部分的に平均化 / 直近成績と学習モデルのブレンド | — | 直近6出走 / 直近6出走 / 直近6出走 |
| フォーミュラE | 直近6出走 / 直近6出走 | スタート位置順 / グリッド対応回帰 | Random Forest / Random Forest / LightGBM |
| NASCAR | 直近6出走 / Random Forest | 開催前方式 / グリッド対応回帰 | LightGBM＋MLP / LightGBM＋MLP / 決勝・ステージの同時シミュレーション |

| 2025年までの前進検証 | 基準 → 採用・候補 | 差の95%信頼区間 | 評価数 |
|---|---:|---:|---:|
| WRC、開催前表彰台的中率 | 45.37% → 51.39% | +0.46〜+11.57ポイント | 72大会 |
| WRC、大会得点MAE、ブレンド | 6.332 → 6.219 | −0.212〜−0.007点 | 72大会 |
| WRC、大会得点MAE、路面別候補 | 6.332 → 6.235 | −0.224〜+0.032点 | 72大会 |
| F1、開催前からグリッド確定後の表彰台的中率 | 57.76% → 68.19% | +6.36〜+14.76ポイント | 131大会 |
| フォーミュラE、開催前からグリッド確定後の表彰台的中率 | 29.26% → 51.48% | +14.07〜+30.37ポイント | 90大会 |
| NASCAR、開催前の大会得点MAE | 9.189 → 8.780 | −0.506〜−0.314点 | 216大会 |
| NASCAR、同時シミュレーションの最終順位MAE | 4.807 → 4.414 | −0.455〜−0.331位 | 4シーズン |

2026年リプレイではWRCの新しい表彰台方式が旧方式より5.13ポイント低下しました。13大会で差の95%区間は −17.95〜+10.26ポイントです。グリッド版のスタート位置順は旧方式よりF1で5.80ポイント、フォーミュラEで3.92ポイント低下しました。F1は23大会で −13.04〜+1.45ポイント、フォーミュラEは17大会で −9.80〜0.00ポイントでした。NASCARの新しい採用方式は旧方式と比べ、18大会の累積獲得点MAEが28.184から27.734に改善しました。差の95%区間は −0.572〜−0.324点です。一方、最終公式得点MAEは164.99から171.71に増えました。期末は1シーズンの観測です。

同じ2026年の保存済みRandom Forest予測を補正したところ、表彰台上位3台の的中率は4シリーズとも同じでした。NASCARでは、36大会のBrierスコアが0.06598から0.06537に下がりました。差の95%区間は −0.00108〜−0.00018です。全検証予測の大会内確率合計は3から最大約1.48×10⁻¹³の差でした。

フォーミュラEのPit Boostは、適用有無を確認できた2026年の14大会で、表彰台的中率が21.43%から19.05%、得点MAEが5.517から5.543でした。差の95%区間はそれぞれ −9.52〜+4.76ポイント、−0.027〜+0.076点でした。季中の一括予測では2026年の出走確率0は0件で同じでした。各大会前に更新したベルリン4大会では、88人回のうち出走確率0が14件から2件に減りました。[大会ごとの出走表反映](formula_e_roster_updates.csv)

| 2026年リプレイ、最終累積獲得点の80%区間 | 被覆率 | 平均区間幅 | 対象人数 |
|---|---:|---:|---:|
| F1 | 44.0% → 80.0% | 19.5 → 37.6点 | 25 |
| WRC | 68.8% → 81.3% | 28.3 → 47.4点 | 16 |
| フォーミュラE | 45.0% → 85.0% | 32.9 → 69.4点 | 20 |
| NASCAR | 64.9% → 75.4% | 88.6 → 105.0点 | 57 |

両CLIの22台ケース、NASCAR第26戦後の16人のシード、減点の反映切替と二重適用防止を含む11件の回帰テストが通りました。Hocevarの初期得点は2259から2234、Berryは652から627に変わりました。[回帰テスト](reproduction/regression_tests.log) [第26戦直後のCLI出力](reproduction/nascar_r26_prediction.csv)

## 成果物

| ファイル | 内容 |
|---|---|
| [selection.json](selection.json)・[grid/selection.json](grid/selection.json) | 採用方式 |
| [race_forward_comparison.csv](race_forward_comparison.csv)・[race_2026_comparison.csv](race_2026_comparison.csv) | 単戦の前進検証と2026年リプレイ |
| [season_forward_comparison.csv](season_forward_comparison.csv)・[season_2026_comparison.csv](season_2026_comparison.csv) | シーズン指標の前進検証と2026年リプレイ |
| [grid/forward_comparison.csv](grid/forward_comparison.csv)・[grid_2026_incumbent.csv](grid_2026_incumbent.csv) | グリッドの基準比較と旧方式比較 |
| [podium_reconciliation.csv](podium_reconciliation.csv)・[podium_reliability.csv](podium_reliability.csv) | 確率整合の効果と確率帯別の実測頻度 |
| [formula_e_pit_boost_comparison.csv](formula_e_pit_boost_comparison.csv)・[formula_e_roster_comparison.csv](formula_e_roster_comparison.csv) | Pit Boost候補と出走確率0件数 |
| [historical_input_provenance.csv](historical_input_provenance.csv)・[公表記録](../../../../shared/data/published_inputs.json) | 公表日時の確認状況と出典 |
| [regression_tests.log](reproduction/regression_tests.log)・[verification.json](verification.json) | 回帰テストと成果物の検証 |

## 事前予測

2027年1月16日のフォーミュラE開幕戦メキシコシティについて、2026年12月11日に予測を保存しました。24席のうち公表情報で起用を確認できた22人を使いました。結果が揃ったら、予測ファイルのハッシュを照合したうえで採点できます。公式出走者との差分も採点表に残ります。[公式日程](https://www.fiaformulae.com/en/mexicocity) [保存時刻とモデル版](prospective/formula_e_2027_r1/manifest.json)

```powershell
python prospective.py score output/review_v2/prospective/formula_e_2027_r1 --results ../../shared/data/races.csv
```

決勝後は `--results` に公式結果を追加したCSVを指定します。[採点状況](prospective/formula_e_2027_r1/evaluation.json)

保存した入力を `predict.py race` に渡し、マニフェストに記録したモデルを `--models output/review_v2/deployment` で指定すると当時の出力を再現できます。4方式・各22人について得点と確率が完全に一致しました。[事前予測の再現結果](reproduction/prospective_repeatability.csv)
