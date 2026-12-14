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

## 実行状況 (2026-11-29)

### S1 結果
Colab L4 で fold0/fold2 の 2-head U-Net を学習し、D4 8 view cache を保存した。固定閾値の既定設定 (min_area=20) では gate 0.42 に届かなかったが、SQ 0.683-0.685 と error decomposition は健全で、主損失は shape ではなく recognition/selection。post-hoc な min_area=400 掃引では 0.42 台に達するため、学習やり直しではなく S2 へ進む条件付き継続とした。詳細は `RESEARCH_LOG.md` 2026-11-29 S1 項。

### S2 結果: PASS
canonical pool は levels 0.05-0.90 step0.05・merge_ratio=1.0 の dense component tree (`analysis/s2_tree_builder.py`)。471 画像・98,640 nodes。勝者式 target (record ごと best IoU>0.5 のみ残して平均) と厳密 tree-DPで測った oracle は、tau=0.30 で fold0 0.5897 / fold2 0.5910、固定 tau=0.25 でも 0.5883/0.5896。detector pool oracle 0.586 を両 fold で上回り、S2 gate は pass。GT coverage は 84.06/84.08%。詳細は `analysis/s2_tree_oracle.json` と `RESEARCH_LOG.md` 2026-11-29 S2 項。

次は S3: tree node 98,640 件 + 必要に応じて detector candidate について、view 横断確率・detector 一致・tree 内在特徴を持つ cross-fit scorer を作る。S3 の比較 baseline は consensus rule 約0.448、oracle は約0.59。

### S3/S4 第二段結果: redraw 済み 0.465 まで改善、残差は scale/recognition
98,640 tree nodes に D4 view・v140 detector・tree 内在・intensity 特徴を付与し、LightGBM cross-fit + 厳密 tree-DP を評価した。v2 scorer は held-out score-target 相関 fold0 0.690 / fold2 0.716、fixed tau=0.25 の raw OOF PQ は fold0 0.4600 / fold2 0.4624。parent/child shell mass 特徴で fold0 は 0.4622 まで微増したが、fold2 は横ばいだった。two-head scoring は fold0 改善・fold2 悪化で採用保留。

winner 式 boundary redraw は raw から安定的に改善し、v2 baseline で fold0 0.4627 / fold2 0.4657。ただし TP 増加は 3-5 件だけで、SQ 改善が主効果だった。radius/component-area grid でも半径2の既定 redraw を大きく上回らず、boundary 後処理は饱和した。残りの 0.48 との差約0.015 は、正しい nested scale と false-positive 抑制を識別する evidence が必要である。per-view connected-component stability 特徴は fold0 を改善するが fold2 で不安定で、既定 redraw 適用の現行 best は fold0 0.4674 / fold2 0.4633 (mean 0.4654)。0.48 との残差は約0.015。次の主対象は独立 U-Net evidence で、現在 Colab T4 で ResNet34/ConvNeXt-long の evidence model を学習中。

### S3/S4 第三段結果: leaves7 + redraw で mean 0.4671、残り 0.013

188 features の scorer について capacity/target/weighting/seed sweep を行った。大きい LightGBM (leaves31) は fold 間で不安定で、inner train と test の両方で leaves7/min60 が最も頑健だった。raw mean target、uniform weighting、invsqrt node weighting、seed10 averaging はいずれも改善しなかった。採用構成 leaves7/min60/lr0.05/seed3 の redraw 後 OOF PQ は **fold0 0.4667 / fold2 0.4676、mean 0.4671**。0.48 との残差は約 **0.013**。

error analysis では、selected false positive の約半分は GT overlap がほぼ無い clear false positive、残りは raw mean target 0.4-0.5 の near-miss scale/boundary 難例だった。同じ S1 model の D4 view stability だけでは分離が不足しているため、次の主対象は変わらず独立 U-Net evidence。ResNet34 evidence model の学習は完了し inference に入っている。ConvNeXt-long model は L4 で学習中。

### S3/S4 第四段結果: winner exact redraw で mean 0.46846、independent evidence scorer は不採用

ResNet34 (24k) と ConvNeXt-long (48k) の independent evidence U-Net artifact を検証・展開し、2 つの利用経路を分けて評価した。まず scorer は既存 leaf7 のまま、redraw map だけを winner exact の cnxL+R34 平均に変えると、fold0 **0.468310** / fold2 **0.468608**、mean **0.468459**。従来 best mean 0.467141 から両 foldで改善したため、現行採用候補はこの構成である。0.48 との残差は約 0.01154。

一方、同じ independent U-Net から winner-style foreground/spine map block・simple statistics・D4 cross-view stability を抽出して scorer feature に加えても、cnxL-only mean 0.468332、R34+cnxL map mean 0.468272、full evidence mean 0.467993 で、同じ redraw map の baseline 0.468459 を超えなかった。leaf15 も悪化したため、capacity 不足ではない。独立 U-Net は redraw map としては有効だが、現行 2-fold scorer の特徴としては fold-stable な改善にならなかった。

次の最優先仮説は、特徴追加ではなく **fold1 evidence を含む leave-one-fold-out 3-fold crossfit** による scorer 学習画像数の倍増である。fold1 の ConvNeXt 24k/48k と ResNet34 artifact がそろい次第、tree cache・feature extraction・crossfit scorer を fold 数に依存しない形で評価する。redraw map は当面 cnxL+R34 平均を既定とする。

### S3/S4 第五段結果: fold1 base map + det-NaN 3-fold で mean redraw 0.46922、ただし未確定

fold1 base probability-map artifact (ConvNeXt-T 24k) を SHA 検証・統合し、fold1 tree 50,929 nodes と v2 scorer rows を構築した。pipeline は `--folds` 指定で leave-one-fold-out 3-fold crossfit をサポートする。fold1 には honest detector cache がないため、`det_*` を zero fill した場合と NaN missing にした場合を分けて評価した。zero fill は missing modality を detector non-hit と混同し、fold0/2 mean 0.46153 に悪化した。NaN missing では fold0 0.469060 / fold2 0.462840、mean 0.465950 で、同じ feature set の strict 2-fold control mean 0.463767 を +0.00218 上回った。detector を落とした control でも 3-fold は mean +0.00182 だったため、画像多様性の効果は正だが小さい。

cnxL+R34 winner exact redraw では fold0 **0.471069** / fold2 **0.467364**、mean **0.469216**。従来 best mean 0.468459 をわずかに上回る一方、fold0改善・fold2悪化で fold-stable ではない。leaves15 は悪化、inner tau も fixed tau 結論を変えなかった。現時点ではこの構成を mean-best candidate とし、採用確定は保留する。fold1 test は detector evidence 欠損のため評価不能であり、full 3-fold OOF を主張しない。次は honest fold1 detector evidence の作成可否、並行 worktree の union-pool 3-fold integration、fold1 R34/cnxL artifact 完了後の independent evidence 再評価。

### S3/S4 第六段結果: full-evidence 3-fold det-NaN を採用、mean redraw 0.47035

fold1 の cnxL/R34 independent evidence と base view-component evidence を補完し、従来 leaf7 と同じ full 188-feature schemaで 3-fold det-NaN crossfit を再評価した。full-evidence baseline は raw PQ fold0 **0.467979** / fold2 **0.465705** で、2-fold leaf7 raw から両 foldで約 +0.003 改善した。cnxL/R34 independent evidence を scorer feature に追加する構成は baseline を超えず、独立 U-Net の有用性は redraw map に限定されることを再確認した。

採用構成は **3-fold det-NaN full-evidence leaf7 scorer + fixed tau=0.25 + cnxL+R34 winner-exact redraw**。redraw 後 OOF PQ は fold0 **0.470929** / fold2 **0.469763**、mean **0.470346** で、旧採用 mean 0.468459 から両 fold改善の +0.00189。0.48 target との残差は約 **0.00965**。

次の最優先 bottleneck は honest fold1 detector bank。prod は fold1 YOLO/refiner 重みが既存なので inference-only で作れる見込みだが、yolo26/sptal は fold1 mirror training が必要。並行 worktree の union-pool 3-fold integration は disk space 回復後に再開済みで、結果を待って統合判断する。

### S3/S4 第七段結果: union-pool negative、honest fold1 prod cache 作成、partial detector evidence は不採用

並行 worktree の 3-fold union-pool integration は redraw PQ fold0 0.4602 / fold2 0.4604 で、採用 line 0.470929/0.469763 を下回り negative として close した。honest fold1 prod detector cache は self-contained Colab inference job で作成できた。fold0 reference self-test は mean symmetric best-IoU 0.9553 / count ratio 0.9746 で、出力 cache は 236 images・3,147 proposals・sha256 `ed3d09259187d42bd047e5373911314ad7f28a1469f5af17823a376355467b08`。

ただし prod-only partial evidence を 3-fold scorer に入れた構成は redraw fold0 0.4696 / fold2 0.4674、mean 0.4685 で、採用 mean 0.470346 を超えなかった。fold1 test は distribution mismatch artifact のため評価に使わない。したがって次の structural improvement は変わらず yolo26/sptal fold1 mirror training + full honest fold1 detector bank である。
