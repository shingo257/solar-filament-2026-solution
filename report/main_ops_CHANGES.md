# main_ops.tex / main_ops.pdf — ops 修正版 (2026-11-15)

- 元: `main.tex` を 14:13 JST に複製したスナップショット。`main.tex` / `main.pdf` は変更していない。
- 変更点:
  1. 所属表記 `ER SYSTEMS,Ltd.` → `ER SYSTEMS, Ltd.`
  2. Abstract を短縮し、Spine-Aux の寄与を分離
     (fold 2: +0.0138 のうち +0.0126 は Spine-Aux なし。Spine-Aux 自体は +0.0012、単独検出器では 0.4505→0.4480 と悪化。
     LB 0.39→0.40 は 2 桁表示の丸めの可能性)
  3. §3.3 に同内容を反映、「proving」→「suggesting」
  4. FN 65%(分母1,064) と 57%(分母953 "primary") の分母が異なる旨を明記
  5. 定義不明の式 (ks>PQ·R/2) を削除し文章化
  6. 4 ページ維持のため、Cellpose/consensus-head 失敗の1文、44% single-annotator の注記を削除
- 未対応: Fig.4 の小ささ・配置、Fig.1 の「Edge-attention」表記、参考文献 [5] の note 重複の見え方。
- ビルド: `latexmk -pdf main_ops.tex`（4 ページ確認）。
