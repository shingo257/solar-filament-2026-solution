# Score Improvement Campaign — 反省を踏まえた実験設計 (2026-11-28)

目的: 反実仮想3部作の結論(ボトルネックはスコアリング特徴の質、その原料は学習済み確率マップと view 単位推論)を踏まえ、勝者アーキテクチャを依存関係から正しく再現し、OOF PQ 0.48+(Guillaume 水準)への到達を検証する。

## 設計原則(全て反省由来)

1. **各段の直後に oracle/実用 PQ を計測** — どの段で価値が生まれたか分離。全部積んでから測るな
2. **view 単位の推論を必ずキャッシュ** — 融合後しか保存しない敗因を繰り返さない
3. **車輪の再発明をしない** — higra の max-tree/extinction、scipy milp の MWIS を使う
4. **honest fold 厳守** — fold0/fold2 cross-fit、閾値は train fold のみで決める(既存インフラ踏襲)
5. **ターゲット設計は確定済み** — アノテータ平均 best-IoU(0.5超のみ)、Guillaume と独立収束

## 実験ステージ

### S1: セマンティック確率マップの学習(Colab、H100)
- 2-head U-Net(fg + spine)または nnU-Net 系、5-fold ではなく既存 honest fold(0/2)で2本から
- 入力: 前処理済み Hα(CLV 平坦化は Mirbahar 参照、ただし最小版は raw+正規化で開始)
- 出力: 全画素の fg 確率 + spine 確率、**view 単位(orig/hflip/rot90 ×4 等)でテスト時推論を保存**
- ゲート: 確率マップ単体の固定閾値 PQ を測定(ベースライン)。ここで 0.42-0.46 出なければ学習を疑う

### S2: 成分木 + extinction(higra、CPU)
- 確率マップ → max-tree → ノードごと extinction/面積/形状/位置
- ゲート: tree ノード oracle PQ。detector プール oracle 0.586 を超えるかどうかでプール品質を判定

### S3: 証拠特徴つきスコアリング(CPU)
- 候補 = tree ノード ∪ detector インスタンス(既存 v140 キャッシュも証拠源として使える!)
- 特徴: 内在 + extinction + **証拠**(他 view 確率マップとの一致度、detector 一致、競合構造)
- LightGBM cross-fit 学習 → ゲート: 相関 0.6+ を目指す(stage-1 は 0.467 で不足)

### S4: 厳密選択 + 境界再描画(CPU)
- tree-DP または MILP MWIS、τ は train fold のみで決定
- 採用候補の境界を確率マップから全解像度で再描画
- 最終ゲート: OOF PQ 0.48+

## 実行環境

- 学習: Colab Ultra x5(H100、background execution)。新 Devin セッションでは colab-mcp でエージェントが直接実行可能 — このキャンペーンはその最初の実戦テストでもある
- 評価: ローカル CPU(既存ハーネス analysis/eval_private_testset.py の compressed-RLE 方式)
- データ: G:/マイドライブ/solar_filament_v30(train 707 枚 + GT、既存 honest fold 分割)

## 失敗時の分岐

- S1 で確率マップの固定閾値 PQ が低い → 前処理(CLV 平坦化・limb fitting)が不足。Mirbahar の前処理を実装
- S2 で oracle が低い → プール問題、マップ品質に戻る
- S3 で相関が伸びない → 証拠特徴の設計を Guillaume の 129 次元と突合(src/scorer/selector.py が正確な仕様書)
- 全段成功しても private 相当で伸びない → アノテータ不一致ノイズの天井(0.34-0.76 の広い不確実性)を再検討
