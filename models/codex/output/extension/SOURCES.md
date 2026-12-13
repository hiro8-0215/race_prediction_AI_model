# 追加データの出典と定義

2026年12月13日。研究入力の実値は [大会別の表](sources.csv) と [シーズン別の仕様表](policy.csv)、対応付けは [入力定義](../../extension_sources.py) に保存した。出典により計測位置や丸めが異なるため、長さは概数。共有の元表は変更していない。

## 区間長

- F1は [F1DB](https://github.com/f1db/f1db/releases) のコース長。NASCARは [元表](../../../../shared/data/races.csv) の各レースの公式 weekend-feed にある予定距離を予定周回数で割り、マイルからkmに換算した。元の距離の丸めによる誤差が残る。
- WRCは元表の各年のカレンダーに記載された計時距離を同表のステージ数で割った。例として [2025年カレンダー](https://en.wikipedia.org/wiki/2025_World_Rally_Championship) を参照。2019〜25年の年別リンクは大会別の表にある。欠けていた2021年ケニアは [FIAの事前資料](https://www.fia.com/news/wrc-safari-rally-kenya-event-preview) の18本を採用した。予定と実施の違いがあるため、過年度の代表値としてのみ利用した。
- FEはRacing Yearsの [2019](https://www.racingyears.com/results/2019/Formula_E)、[2020](https://www.racingyears.com/results/2020/Formula_E)、[2022](https://www.racingyears.com/results/2022/Formula_E)、[2023](https://www.racingyears.com/results/2023/Formula_E)、[2024](https://www.racingyears.com/results/2024/Formula_E)、[2025](https://www.racingyears.com/results/2025/Formula_E) の年別表を出発点にした。2022年ロンドンは重複掲載を除き、共有元のラウンド順に照合した。改修や異なる仕様があるため以下の資料で一部を置き換えた。
- ベルリンの [旧レイアウト](https://www.racingcircuits.info/europe/germany/berlin-tempelhof.html) と [2024年以後](https://www.fiaformulae.com/en/news/drivers/five-things-to-look-forward-to-in-berlin)、[ロンドン2022](https://www.fiaformulae.com/en/news/474018/city-guien-10-things-you-didn-t-know-about-london) と [2023〜24](https://www.fiaformulae.com/en/news/races/preview-everything-you-need-to-know-about-the-2024-hankook-london-e-prix)、[ポートランド](https://www.fiaformulae.com/en/news/races/preview-the-2023-southwire-portland-e-prix-round-12)、[ミサノ](https://www.fiaformulae.com/en/news/races/what-does-the-misano-formula-e-circuit-look-like)、[モナコ](https://www.fiaformulae.com/en/news/races/formula-e-fia-and-acm-reveal-monaco-e-prix-circuit-layout)、[メキシコ](https://www.fiaformulae.com/en/news/487225/facts-and-stats-the-mexico-city-season-10-opener-in-numbers)、[ジャカルタ](https://www.hankooktire.com/us/en/company/media-center/media-detail.631562.html) を参照。
- 市名ベースの会場対応には限界がある。FEのメキシコの表記揺れを統一し、[マイアミの2026年の移転](https://www.fiaformulae.com/en/news/races/track-map-what-does-the-miami-e-prix-circuit-look-like) は別会場とした。三亜は2019年と2026年で会場キーが異なり、距離も変化しているため旧距離を引き継がなかった。同一キー内の改修は完全には区別していない。

<a id="fe2021"></a>
### FEの2021年

[ディルイーヤ](https://www.fiaformulae.com/en/news/15922/preview-form-guide-what-to-look-out-for-and-where-to-watch-the-diriyah-e-prix)、[ローマ](https://www.press.bmwgroup.com/global/article/detail/T0329210EN/track-facts-and-key-factors%3A-bmw-i-andretti-motorsport-ahead-of-the-rome-e-prix?language=en)、[バレンシア](https://www.press.bmwgroup.com/global/article/attachment/T0330257EN/476807)、[モナコ](https://www.press.bmwgroup.com/global/article/detail/T0331591EN/track-facts-and-key-factors%3A-bmw-i-andretti-motorsport-ahead-of-the-monaco-e-prix)、[プエブラ](https://en.wikipedia.org/wiki/2021_Puebla_ePrix)、[ニューヨーク](https://newsroom.bmwgroup.com/global/track-facts-and-key-factors-the-bmw-i-andretti-motorsport-preview-for-the-new-york-city-e-prix/)、[ロンドン](https://en.wikipedia.org/wiki/2021_London_ePrix)、[ベルリン](https://www.racingcircuits.info/europe/germany/berlin-tempelhof.html) の資料を用いた。

## 車両仕様

シーズンを代表するリム径の範囲（インチ）、最大駆動輪数、ハイブリッド世代、電動専用の5変数。車検値や個別車両の仕様を保証しない。標準的な車両を想定し、一部の例外は識別しない。

- [F1の2022年変更](https://www.formula1.com/en/latest/article/7-key-rule-changes-for-the-2022-season.2E7JH9MywymU8xxw6r5yDS) と [NASCARのNext Gen](https://www.nascar.com/news-media/2021/05/05/stock-reborn-nascar-manufacturers-unveil-next-gen-models-for-2022-cup-series/) を参照。F1は13から18インチ、NASCARは15から18インチ。
- WRCはToyotaの [2019](https://toyotagazooracing.com/wrc/cars/2019/)、[2023](https://toyotagazooracing.com/wrc/cars/2023/)、[2025](https://toyotagazooracing.com/wrc/cars/2025/) と [FIAの変更説明](https://www.fia.com/news/wrc-rally1-spectacle-maintained-following-technical-changes) を参照。舗装用18インチとグラベル用15インチを範囲として扱い、2022〜24年をハイブリッド世代とした。
- FEは [技術規則](https://api.fia.com/sites/default/files/2024-2025_season_11_formula_e_techregs_wmsc_17.10.2024_eng_fr_marked_up.pdf) と [GEN3 Evoの駆動条件](https://www.fiaformulae.com/en/news/496981) を参照。2025年から限定場面の四輪駆動を最大値に反映した。

## 得点規則

通常開催時の主配点の首位点、首位と2位の差、中間時点基準の有無、予選の最大点、最速周、パワーステージ、その他の単一区間の最大点。例外的な短縮戦や全加点の合計、選手権リセット、スプリントは扱わない。

- [F1の最速周加点の廃止](https://www.formula1.com/en/latest/article/7-rule-changes-you-need-to-know-for-the-2025-f1-season.pgdSMDnDyv1aJUgtcKPp6) を2025年から反映。
- [WRCの2024年](https://www.fia.com/events/world-rally-championship/season-2024/fia-world-rally-championship-2024-0) は土曜終了時点を主配点とし、[2025年改定](https://api.fia.com/news/wrc-excitement-builds-fia-wrc-season-lift-approaches) で総合に復帰。日曜とパワーステージは別枠。
- FEは [基本配点](https://www.fiaformulae.com/en/rules-and-regulations)、[グループ最速加点の導入](https://www.fiaformulae.com/en/news/races/201920-formula-e-calendar-revealed)、[廃止](https://www.fiaformulae.com/en/news/races/updated-season-8-calendar-and-sporting-regulations-ratified) に従い、終了年2020・21年のみ予選合計上限を4点とした。
- NASCARは [2026年改定](https://www.nascar.com/news-media/2026/01/12/nascar-returns-to-chase-championship-format-for-2026/) と [基本配点](https://support.nascar.com/044876-Getting-Started) を参照。勝利点40→55、2位35、各ステージ最大10点。

## 2027年FEの予測に限り使用した情報

[更新カレンダー](https://www.fiaformulae.com/en/news/races/season-13-calendar-where-will-formula-e-be-racing-in-202627) と [保存した名簿・締切](mexico_2027_pilot/publications.json) を使用。[競技規則3.4〜3.5](https://www.fia.com/system/files/documents/2026-2027_fia_formula_e_world_championship_-_sporting_regulations_30.09.2026_-_clean_2.pdf) により予選の最大点を5点とし、[技術規則](https://www.fia.com/system/files/documents/2026-2027_season_13_formula_e_techregs_wmsc_30.09.2026_eng_fr_v21.pdf) を参照。GEN4でも最大駆動輪数は4である。

2026年の周回長は [年別一覧](https://racing.porsche.com/en-US/series/formula-e)、[サンパウロ](https://www.fiaformulae.com/en/news/races/rowland-maximises-points-in-sao-paulo-to-begin-championship-defence)、[メキシコ](https://www.fiaformulae.com/en/news/races/preview-formula-e-returns-to-mexico-city-for-round-2)、[マイアミ](https://www.fiaformulae.com/en/news/races/track-map-what-does-the-miami-e-prix-circuit-look-like)、[マドリード](https://www.fiaformulae.com/en/news/races/track-map-what-does-the-madrid-e-prix-circuit-look-like)、[三亜](https://api.fia.com/news/abb-fia-formula-e-world-championship-returns-sanya-opening-round-asian-triple-header)、[東京](https://www.fiaformulae.com/en/news/races/track-map-what-does-the-tokyo-e-prix-look-like) 等からの代表値。計測位置で差が見られる場合もあり、厳密な測量値ではない。2022〜26年の評価には2026年の実測距離を使っていない。
