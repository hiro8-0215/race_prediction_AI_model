# 第3段階のデータ出典と注意点

2026年12月13日。入力値と掲載元の対応は [初回取得記録](download.csv)、[追加取得記録](extra_download.csv)、[区間別集計](sections.csv)、[計時記録](times.csv)、[供給元照合](brands.csv) に保存した。取得記録にはHTTPエラーや不採用のファイルも含む。raw は作業用キャッシュで、外部配布を前提としていない。

## コース座標

- 周回路の中心線に相当する2次元点列は [GameDev-Toolkitの公開レイアウト集](https://github.com/GameDev-Toolkit/global-motorsport-circuits-json/tree/397421009b3c14cb9cc54276cb527bca62c018d8) を利用。Apache License 2.0。地図は可視化用で年別の測量図ではない。座標列の長さが該当年の周回長から6%超ずれた行は除外し、一致したものは元の周回長でスケールを補正した。距離が近くても形状変更を完全には検出できない。インディアナポリスはインフィールドを含む別レイアウトのため除外。
- デイトナ、タラデガのオーバルは [OpenTrackData v0.1.0](https://github.com/chendo/opentrackdata/releases/tag/v0.1.0) の構成線を接続して再計算した。標高は同データの周回プロファイルとセクター別座標の利用可能な地点に限った。© [OpenStreetMap contributors](https://www.openstreetmap.org/copyright)、[ODbL 1.0](https://opendatacommons.org/licenses/odbl/1-0/)、標高の原資料は [AWS Terrain Tiles](https://registry.opendata.aws/terrain-tiles/)。地表モデルは橋梁、トンネル、立体交差、バンクなどを正しく表現できないことがある。
- WRCは [ルートデータの資料](https://rallydatajunkie.com/visualising-rally-stages/importing-the-stage-route-data.html) を参照し、WRC配信のKMLを使用。例として [2023年モンテカルロ](https://webapps2.wrc.com/2020/web/live/kml/montecarlo_2023.xml)。大会名と年を突合し、SS等の番号付きの線のみ採用。同じ道を2回走る場合に1本の線で表現されることがあり、全走行距離の再現には使えない。標高ゼロの埋め値は欠測とした。
- 周回長と会場の対応付けは [第2段階の出典](../extension/SOURCES.md) を参照。過年度に開催した会場でも、座標が取得できなければ形状は欠測。地図の原本が予測日より前に公表されていたかは監査していない。

## 経過時間と供給元

- F1は [F1DB](https://github.com/f1db/f1db/releases/tag/v2026.23.0) の race results の時間差（ミリ秒）。FEは [Formula Eのレース結果](https://www.fiaformulae.com/en/results-and-standings) の先頭タイムと秒差。NASCARは公式 weekend-feed の total_race_time と diff_time（ミリ秒）。各戦の具体的なリンクは [元データのsource列](../../../../shared/data/races.csv) を参照。
- WRCは各大会の公開リザルト表にある総所要時間を使用。例として [2025年モンテカルロ](https://en.wikipedia.org/wiki/2025_Monte_Carlo_Rally)。二次資料のため選手IDと順位を照合し、首位タイムが取得できない場合や順位と秒差が逆転した大会は採用しない。リタイア・罰則・計時ルールは競技ごとに異なる。
- F1はエンジンメーカー、NASCARとWRCは車両ブランド、FEはパワートレイン供給グループをメーカー単位として集約した。F1のBWT-MercedesはMercedes、RBPTとHonda-RBPTをまとめた。FEではチーム名とシーズンにより供給元を対応付け、企業系列でまとめた箇所もある。例えばDS・Maserati・CitroënをStellantisとした。別仕様の供給車も含むので、同一の部品・出力とは解釈できない。
- FEの対応は [2018/19のHWA](https://www.fiaformulae.com/en/news/teams/hwa-ag-join-the-formula-e-grid-for-season-5)、[2020/21のFIA登録](https://www.fia.com/news/fe-registrations-validated-202021-abb-fia-formula-e-world-championship)、[2022/23開幕戦のエントリー](https://fe-results.s3.amazonaws.com/08_2022-23/01_R01%20Mexico%20City/Event%20Information/01_R01_MEX_ENTRY%20%20LIST.pdf)、[メーカー選手権の説明](https://www.fiaformulae.com/en/news/teams/fia-confirm-new-formula-e-manufacturers-title-from-season-11)、[KiroとPorscheの供給関係](https://www.fiaformulae.com/en/news/teams/cupra-kiro-to-continue-as-porsche-customer-team-in-202627) 等を参照。全車の車検票との照合は未実施。

## 公表された車両諸元の試験収集

[車両諸元表](vehicle_specs.csv) は出力重量比を同じ条件で比較できるか確認するための参考表。モデルには投入していない。出力は1 PSを0.73549875 kW、1 hpを0.745699872 kWと仮定して換算。比率は出力の参照値÷質量の参照値×1,000。出力下限、概数、規則上限、最低重量を組み合わせた計算で、実際の競技中の値ではない。

- [FIAの2025年F1技術規則第4条](https://www.fia.com/sites/default/files/fia_2025_formula_1_technical_regulations_-_issue_01_-_2024-12-11_1.pdf) では熱対策の追加分を除いた最低重量を参照。統一した実測出力が得られず比率は空欄。
- [Toyota GR Yaris Rally1](https://toyotagazooracing.com/jp/wrc/cars/2025/) と [Hyundai i20 N Rally1](https://motorsport.hyundai.com/Corporate%20Site/Car%20Spec/i20%20N%20Rally1/2025/Hyundai%20Rally1%20Tech%20Spec.pdf) はメーカー資料。Toyotaは370 PS以上、Hyundaiは約360 hp。小差を実車の優劣とは判定できない。
- [Formula Eの世代別資料](https://www.fiaformulae.com/en/history) はドライバー込み。最大出力を使える条件が限定され、最高速度は公称値。
- [NASCAR Next Gen発表仕様](https://media.ndms.nascar.com/nascar/2021/NextGen/NextGen-SpecSheet.pdf) は概算で、[670 hp設定](https://www.nascar.com/news-media/2021/12/21/cup-series-2022-next-gen-rules-configuration/) は一部コースを除いた目標値。2026年の全コースに適用する値ではない。
