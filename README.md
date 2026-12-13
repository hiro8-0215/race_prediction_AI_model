# レース予測研究

F1・WRC・フォーミュラE・NASCARの共通データは [shared/data](shared/data/) に置きます。Codexの開発は [models/codex](models/codex/) で行います。

## フォルダの使い分け

| 場所 | 内容 |
| --- | --- |
| [shared/data](shared/data/) | 共通のレース結果、過去成績付きデータ、公表情報、NASCARのステージと得点調整 |
| `shared/.data-cache/` | 取得済みの元資料とローカル依存パッケージ。Git管理外 |
| [shared/requirements.txt](shared/requirements.txt) | 3モデル共通のPython依存パッケージ |
| [models/codex](models/codex/README.md) | 旧ルート直下の開発コード、テスト、[学習済みモデルと検証結果](models/codex/output/) |
| [models/antigravity_v3](models/antigravity_v3/README.md) | v3の開発一式と [出力](models/antigravity_v3/output/) |
| [models/antigravity_v4](models/antigravity_v4/README.md) | v4の開発一式と [出力](models/antigravity_v4/output/) |
| [reports](reports/) | [v3・v4の比較分析](reports/ai_handoff_analysis_v3_v4.json)、[初回レビュー](reports/model_review.json)、[再分析](reports/model_reanalysis.json)、[環境情報](reports/model_environment.json) |

## 実行方法

このREADMEがあるフォルダで実行します。初めて環境を作る場合は `python -m pip install -r shared/requirements.txt` を使います。

```powershell
python run.py codex test
python run.py antigravity_v3 test
python run.py antigravity_v4 test
python run.py codex predict.py race output/improved/examples/f1_grid.csv --output output/f1_sample.csv
```

`run.py` は指定したモデルのフォルダを作業ディレクトリにします。最後の例の保存先は `models/codex/output/f1_sample.csv` です。モデルごとのREADMEに載っているコマンドを直接実行する場合は、先にそのモデルのフォルダへ移動してください。

## 研究用データを更新するとき

- Codexは [project_paths.py](models/codex/project_paths.py) から共有フォルダを参照します。データ作成コマンドの既定の保存先も `shared/data/` です。
- v3・v4では、当時の検証を再現できるよう各モデル内の `data/` を残しています。移動時に共通5ファイルの内容が一致することをSHA-256で確認しました。共有データを更新しても自動では同期しません。各モデル固有の追加データは `data/addons/` にあります。
- 比較実験では入力ファイルと予測時点を揃え、各モデルの `output/` に結果を分けて保存してください。例えば、v4で共通の履歴と公表情報を指定するには次のように実行します。

```powershell
python run.py antigravity_v4 predict.py race output/improved/examples/f1_grid.csv --history ../../shared/data/races_with_history.csv --published-inputs ../../shared/data/published_inputs.json --output output/f1_shared_sample.csv
```

v3・v4の `prepare_addons.py` は、`run.py` 経由で共有キャッシュを参照します。直接実行する場合は `--cache ../../shared/.data-cache` を指定してください。過去のレポート内に記載されたパスは作成時のものです。
