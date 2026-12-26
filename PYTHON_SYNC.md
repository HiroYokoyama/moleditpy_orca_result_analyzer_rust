# Python版との同期範囲

同期元: [ORCA Result Analyzer 6.8.1](https://github.com/HiroYokoyama/moleditpy_orca_result_analyzer_plugin/tree/bb438e134f71304b75bfaf52fa17814c8fb185ac)

コミット: `bb438e134f71304b75bfaf52fa17814c8fb185ac`。
「同一」は改行コードと `orca_result_analyzer` → `orca_result_analyzer_rust`
のパッケージ名置換を除いた全文一致を意味します。UIや解析の変更は原則として
Python版で行い、共通ファイルをコピーして維持します。

## プラグインのPythonファイル

| ファイル（orca_result_analyzer_rust/） | 区分 | 差分・扱い |
| --- | --- | --- |
| `__main__.py` | 同一 | パッケージ名の置換を除き全文一致（`python -m` でCLIを起動）。 |
| `__init__.py` | 変更あり | メタデータの対応Python範囲のみ `<3.14`。GUI・登録処理は同一。 |
| `_qt_callbacks.py` | 同一 | QObject SlotによるGUIスレッドへの配送。 |
| `bond_analysis.py` | 同一 | パッケージ名の置換を除き全文一致。 |
| `charge_analysis.py` | 同一 | パッケージ名の置換を除き全文一致。 |
| `cli.py` | 同一 | パッケージ名の置換を除き全文一致。解析はRust版の `OrcaParser` を使用。 |
| `conformer_analysis.py` | 同一 | パッケージ名の置換を除き全文一致。 |
| `curve_analysis.py` | 同一 | パッケージ名の置換を除き全文一致。 |
| `density.py` | 同一 | パッケージ名の置換を除き全文一致。 |
| `density_analysis.py` | 同一 | パッケージ名の置換を除き全文一致。 |
| `dipole_analysis.py` | 同一 | パッケージ名の置換を除き全文一致。 |
| `energy_analysis.py` | 同一 | パッケージ名の置換を除き全文一致。 |
| `energy_diag.py` | 同一 | パッケージ名の置換を除き全文一致。 |
| `esp.py` | 同一 | パッケージ名の置換を除き全文一致。 |
| `esp_view.py` | 同一 | パッケージ名の置換を除き全文一致。 |
| `fixed_theme.py` | 同一 | パッケージ名の置換を除き全文一致。 |
| `force_analysis.py` | 同一 | パッケージ名の置換を除き全文一致。 |
| `freq_analysis.py` | 同一 | パッケージ名の置換を除き全文一致。 |
| `gif_export.py` | 同一 | パッケージ名の置換を除き全文一致。 |
| `graph_tooltip.py` | 同一 | パッケージ名の置換を除き全文一致。 |
| `gui.py` | 同一 | パッケージ名の置換を除き全文一致。 |
| `loading.py` | 同一 | パッケージ名の置換を除き全文一致。 |
| `logger.py` | Rust版専用 | 既存のRust版ローカルモジュール。共通コードから参照されない場合も保持。 |
| `mo_analysis.py` | 同一 | パッケージ名の置換を除き全文一致。 |
| `mo_compare.py` | 同一 | パッケージ名の置換を除き全文一致。 |
| `mo_energy_diag.py` | Rust版専用 | 既存のRust版ローカルモジュール。共通コードから参照されない場合も保持。 |
| `mo_engine.py` | 変更あり | BasisSetEngineの格子評価をRustへ委譲。CubeWriter・CalcWorker・設定読込と互換ヘルパーは共有。 |
| `nics_bridge.py` | 同一 | パッケージ名の置換を除き全文一致。 |
| `nmr_analysis.py` | 同一 | パッケージ名の置換を除き全文一致。 |
| `nmr_custom_ref_dialog.py` | 同一 | パッケージ名の置換を除き全文一致。 |
| `nmr_export.py` | 同一 | パッケージ名の置換を除き全文一致。 |
| `nmr_merge.py` | 同一 | パッケージ名の置換を除き全文一致。 |
| `nmr_multiplets.py` | 同一 | パッケージ名の置換を除き全文一致。 |
| `nmr_plot.py` | 同一 | パッケージ名の置換を除き全文一致。 |
| `nmr_second_order.py` | 同一 | パッケージ名の置換を除き全文一致。 |
| `nmr_equivalence.py` | 同一 | パッケージ名の置換を除き全文一致。 |
| `parser.py` | 変更あり | Rustで読む節と共有mixinで読む節をまとめるラッパー。ジョブの分割・`jobs` 要約はPython版と同じコード。 |
| `parser_electronic.py` | 同一 | パッケージ名の置換を除き全文一致。 |
| `parser_properties.py` | 同一 | パッケージ名の置換を除き全文一致。 |
| `parser_results.py` | 同一 | パッケージ名の置換を除き全文一致。 |
| `parser_spectra.py` | 同一 | パッケージ名の置換を除き全文一致。 |
| `parser_structure.py` | 同一 | パッケージ名の置換を除き全文一致。 |
| `property_analysis.py` | 同一 | パッケージ名の置換を除き全文一致。 |
| `result_tables.py` | 同一 | パッケージ名の置換を除き全文一致。 |
| `scan_map.py` | 同一 | パッケージ名の置換を除き全文一致。 |
| `scan_map_dialog.py` | 同一 | パッケージ名の置換を除き全文一致。 |
| `scf_analysis.py` | 同一 | パッケージ名の置換を除き全文一致。 |
| `settings.py` | 同一 | パッケージ名の置換を除き全文一致。 |
| `shift_buttons.py` | 同一 | パッケージ名の置換を除き全文一致。 |
| `spectrum_widget.py` | 同一 | パッケージ名の置換を除き全文一致。 |
| `tddft_analysis.py` | 同一 | パッケージ名の置換を除き全文一致。 |
| `thermal_analysis.py` | 同一 | パッケージ名の置換を除き全文一致。 |
| `traj_analysis.py` | 同一 | パッケージ名の置換を除き全文一致。 |
| `utils.py` | 同一 | パッケージ名の置換を除き全文一致。 |
| `vis.py` | 同一 | パッケージ名の置換を除き全文一致。 |
| `wheel_guard.py` | 同一 | パッケージ名の置換を除き全文一致。 |

## Rust用ラッパーで維持する差分

- `parser.py`: `NATIVE_STEPS` の9節（基本情報、勾配、軌道エネルギー、MO係数、分散補正、
  エネルギー成分、NMR、基底、SCFの経過）は `orca_parser_rs` が一度に読みます。
  残りの節は共有mixinのPythonコードで読むため、Python版の修正がコピーだけで反映されます。
  ネイティブ解析の実行中は中断せず、前後と各節の境界でキャンセルを確認します。
- `mo_engine.py`: `BasisSetEngine` の数値評価は `orca_mo_rs`。
  `CubeWriter`、`CalcWorker`、`read_generation_settings`、`UnsupportedBasisError`
  はPython版からコピーします。`shells`・`start_idx` と正規化ヘルパーも公開API互換のため
  維持し、実際の格子評価はRustで検証します。
- `__init__.py`: 機能バージョンはPython版と同じ6.8.1です。現行PyO3ツールチェーンに
  合わせ、Rust版の対応Python範囲は3.9–3.13です。

## README用画像

`img/` の画像も同期元からコピーし、同名ファイルを含めてバイト単位で一致させます。

- `img/charge.png`
- `img/conv_threshold.png`
- `img/dos.png`
- `img/esp.png`
- `img/freq.gif`
- `img/freq.png`
- `img/main.png`
- `img/mo.gif`
- `img/mo.png`
- `img/mo_compare.png`
- `img/nmr.png`
- `img/opt.gif`
- `img/opt.png`
- `img/spin_density.png`
- `img/tddft.png`
- `img/vcd.png`

## テストとデータ

Python版の全106テストモジュールをコピーしています。
全テストコードはパッケージ名の置換以外は同一です。補助Pythonファイルとサンプル出力・
cube・NOTICEを含む全ファイルを保持し、Rust固有のテストも追加で残します。
`tools/sanitize_orca_output.py` も同期元のコピーです。
`tests/README.md` は同期元の説明、`tests/TESTS.md` はRust版の実行方法です。

Python版のテストを弱めたり、Rust版に合わない数値検証を削除したりせず、互換APIと
ネイティブ実装を修正して通す方針です。PythonカバレッジにはRust内部は含まれません。

## ネイティブ側の変更

- `crates/orca_parser_rs/src/parser.rs`: 上の9節と複数フレームXYZを読みます。結果はPython版の
  `OrcaParser` と同じ辞書で、`tests/sample_outputs` の全出力で一致します。
- `crates/orca_mo_rs/src/mo_engine.rs`: `s〜i` の球面・Cartesian殻をcanonical版の順序と規格化で評価します。
  `evaluate_mos_on_grid` は複数軌道を一度に計算し、一括キューブ生成と電子密度が使います。
- Rust crateとプラグインのバージョンは同じ番号に揃えます。

## 同期チェック

`SYNC_SOURCE.json` に同期元と共有ファイル一覧を記録しています。

```bash
python scripts/check_python_sync.py --source ../moleditpy_orca_result_analyzer_plugin
```

同期元のコミット、共通Pythonファイル、共有MOクラス・関数、全テスト・fixtureを確認します。
CIでも指定コミットを取得して同じチェックを実行します。`parser.py` と
`BasisSetEngine` のRust固有部分は、全テストと数値比較で互換性を確認します。

リリース用workflow、`build.py`、Rust crate設定、同期チェック自体はRust版専用です。
ライセンスの扱いは `THIRD_PARTY_NOTICES.md` を参照してください。
