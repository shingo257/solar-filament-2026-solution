# 主催者メール送付文面 (Google Form 代替 — 本日 21:00 JST 締切)

> 根拠: 主催者 Azim Ahmadzadeh の公式アナウンス (topic 759589, 2026-11-16):
> "For those who relied on the few extra hours that Kaggle platform allowed for
> submission (after the due deadline), please send me your technical report by
> **Nov 17, 7:00 am (Central Time)** via email (ahmadzadeh@umsl.edu).
> I will replace your old technical report with the new ones.
> Your submission file may not change."
> Google Form は既に閉鎖 (topic 759583/759656 で多数確認、主催者はメール経路を公式案内)。

## 送信先

- **To**: `ahmadzadeh@umsl.edu`
- **添付**: `C:\work\code\solar-filament-2026-solution\report\main.pdf`
  (厳密 4 ページ・v137 `0.40` 記述版・`58363293` 記載・4 図 2 表 — 検証済み)
- **締切**: 2026-11-17 7:00 AM Central Time = **本日 21:00 JST**

## Subject 案

```
Solar Filament Segmentation 2026 — Final Technical Report & Repository (Team: ERS)
```

## Body 案

```
Dear Dr. Ahmadzadeh and the organizing committee,

Thank you for organizing the Solar Filament Segmentation Challenge 2026,
and for the clarification that final reports may be sent by email, as the
Google Form closed before the extended Kaggle deadline.

Please find attached our final 4-page technical report (IEEE template),
for our team:

- Kaggle team name: ERS
- Team member: Shingo Hara (shingo257), ER SYSTEMS,Ltd.
- Contact email: shingo257@gmail.com

Code repository (public, includes all trained weights via Git LFS and a
reproduction notebook that rebuilds our selected submission):
https://github.com/shingo257/solar-filament-2026-solution

Our final selected Kaggle submission (unchanged since selection):
- Reference: 58363293 — submission_v137_cons2of3_sptal_prod_z_c26_maj3.csv
- Public leaderboard: 0.40

We verified that the repository reproduces the selected submission from a
clean clone (1,135/1,136 filaments matched at IoU 0.5, mean best-IoU
0.9998); the evidence is included in the report.

Thank you very much for the extended accommodation.

Best regards,
Shingo Hara
Team ERS / ER SYSTEMS,Ltd.
```

## 送信前チェック

- [ ] PDF が `C:\work\code\solar-filament-2026-solution\report\main.pdf`
      (11/15 14:42 ビルド、4 ページ、`0.40`/`58363293` 記載) である
- [ ] 添付が実際に付いている (4.38 MB)
- [ ] 宛先スペル `ahmadzadeh@umsl.edu`
- [ ] 送信完了後、送信済みフォルダのスクリーンショットを保存 (証跡)
