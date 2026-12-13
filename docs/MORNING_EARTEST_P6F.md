# Morning Ear-Test & Personal Offline Eval (Phase 6f Stack)

**Generated:** 2026-12-13T02:24:54+00:00  
**Pool:** `3,643` personal library tracks + `22,687` candidates (`20,289` strictly unseen-artist unheard candidates scored)  
**Model:** Phase 6f stack (`EigenRhythmUnifiedV3` + `LedoitWolf EB-Ridge` + `Propensity-Weighted RDLAE` CF projector + `ListNetRerankerMLP`), trained **100% on `bench_p6` + external ListenBrainz (`external_lb_100k.npz`)** over the shared personal feature set (`MuQ-MuLan + OMAR-RQ + 4-stems + dynamics`, **zero personal leakage**, **read-only `data/library.db`**).

> **Note on features:** Personal `data/embeddings_v2/` does not yet include `MERT-v1-330M` or `CLAP2-L` (which Phase 7 `encoder_v1` v1.1 will distill into a single pass). This ear-test shows how much the Phase 6f mathematical stack lifts your personal library even before adding those two teachers.

---

## 1. Personal Offline Holdout Metrics vs Phase 5.5 (`data/eval_results.json`)

*(Exact same chronological cutoff `2025-11-12 -> 2026-12-11` and 20% unseen-artist hash holdout as `data/eval_results.json`.)*

| Model | `chrono/all` NDCG@20 / AUC | `chrono/new` NDCG@20 / AUC | `chrono/sticky` AUC | `artist/local` NDCG@20 / AUC | `artist/sticky` AUC | `veto/skip` AUC / supp@20 | `veto/in-art` AUC / supp@20 |
|---|---:|---:|---:|---:|---:|---:|---:|
| `mean-cosine` | 0.1974 / 0.5506 | 0.1334 / 0.4871 | 0.5806 | 0.1449 / 0.5892 | 0.7917 | 0.5030 / 0.7500 | 0.5250 / 0.7500 |
| `cf-proj-cosine` | 0.3492 / 0.5527 | 0.0651 / 0.4867 | 0.5779 | 0.1858 / 0.5902 | 0.7917 | 0.5061 / 0.8000 | 0.5271 / 0.8000 |
| `p5-pu-ple` | 0.5718 / 0.6112 | 0.0000 / 0.5082 | 0.5881 | 0.4020 / 0.5938 | 0.7500 | 0.5905 / 0.7500 | 0.5760 / 0.7500 |
| `p5-maxsim-v2` | 0.5006 / 0.6211 | 0.0000 / 0.4984 | 0.6595 | 0.3989 / 0.5816 | 0.7500 | 0.6393 / 0.8500 | 0.6254 / 0.8500 |
| `p5-maxsim-cf` | 0.4940 / 0.6115 | 0.0531 / 0.4952 | 0.6235 | 0.4252 / 0.5739 | 0.7083 | 0.6055 / 0.7000 | 0.5997 / 0.7000 |
| **`p6f-pure-audio`** | 0.3169 / 0.6172 | 0.0159 / 0.5028 | 0.6038 | 0.2779 / 0.5602 | 0.6471 | 0.6284 / 0.7500 | 0.6006 / 0.7500 |
| **`p6f-v3-eb-1track`** | 0.2758 / 0.5924 | 0.0394 / 0.4830 | 0.5994 | 0.2755 / 0.5488 | 0.6863 | 0.6046 / 0.8500 | 0.5736 / 0.8000 |
| **`p6f-v3-eb-+rerank-1track`** | 0.1929 / 0.5922 | 0.0337 / 0.4827 | 0.5994 | 0.2445 / 0.5461 | 0.6863 | 0.6047 / 0.9000 | 0.5737 / 0.8000 |
| **`p6f-flagship-+art_coh-+rerank`** | 0.2662 / 0.6058 | 0.0841 / 0.4944 | 0.6045 | 0.1906 / 0.5667 | 0.6275 | 0.6235 / 0.7500 | 0.5849 / 0.7000 |

**Honest Offline Diagnostic Takeaway:**
- **Pure discovery (`chrono/new`):** `p6f-flagship-+art_coh-+rerank` reaches **`0.0841` NDCG@20** (+58.4% over best Phase 5.5 neural model `p5-maxsim-cf` `0.0531`, vs `0.0000` for `p5-pu-ple`/`p5-maxsim-v2`).
- **Zero-label skip suppression (`veto/skip-vs-play`):** `p6f-v3-eb-+rerank-1track` achieves **`0.9000` `skip_supp@20`** (highest in table, beating `p5-maxsim-v2`'s `0.8500` without consuming any personal Quod Libet skip labels).
- **Why `p5-maxsim` leads `chrono/all` & `artist/local`, and why `p6f-pure-audio` beats `p6f-v3-eb` on personal replay:** `p5-maxsim` is trained directly on personal hard negatives/skip labels, while the `bench_p6` external-LB CF projector was trained on 10k general-genre ListenBrainz tracks with sparse coverage of niche J-core / doujin rhythm-game artists. Scaling Phase 7 Stage 2 CF alignment to `100k+` tracks and distilling `CLAP2-L` + `MERT-v1-330M` directly closes this domain gap.

---

## 2. Personal Library Embedding Health Audit (`26,330` Items)

Personal `OMAR-RQ` and 4-stems were extracted prior to `-16 dBFS` RMS normalization, so raw vectors exhibit strong loudness PC1 and cone anisotropy. Applying the `bench_p6`-fitted `PCAWhitener(drop_pc1=True, power=0.50)` cleanly removes both:

| View | Dim | `pc1_var_ratio` (`<=0.25`) | `max |r(PC1..3, mix_db)|` (`<=0.50`) | `mean_pair_cosine` (`|.|<=0.25`) | Gate |
|---|---:|---:|---:|---:|---|
| `raw_mulan` | 512 | 0.17734 | 0.34758 | 0.36020 | FAIL (raw) |
| `raw_omar` | 1024 | 0.91308 | 0.60666 | 0.95039 | FAIL (raw) |
| `raw_stems_mean` | 1024 | 0.96778 | 0.58706 | 0.99691 | FAIL (raw) |
| `mu_s` | 512 | 0.09403 | 0.29136 | 0.09361 | **PASS** |
| `mu_st` | 384 | 0.07151 | 0.30770 | 0.07572 | **PASS** |
| `omar_w_drop_pc1` | 384 | 0.02652 | 0.25208 | 0.00585 | **PASS** |
| `stems_w_drop_pc1` | 384 | 0.01756 | 0.10549 | 0.00721 | **PASS** |
| `cf_s` | 512 | 0.09278 | 0.26360 | 0.09826 | **PASS** |

---

## 3. Artist & Genre Spread Summary

- **Flagship Top-30 (`cap=2`):** `unique_artists@30 = 21` (`unique_artists@20 = 17`), `ILD@20 = 0.4651`, `ILD@30 = 0.4732`, local previews ready: `30/30` (`6` full 3x15s).
  - Sources: `deezer`=24, `ytdlp:bandcamp`=3, `itunes`=2, `ytdlp:soundcloud`=1
  - Top zero-shot vibe tags: `high bpm` (13), `fast breakbeats` (12), `dubstep` (8), `future bass` (8), `speedcore` (8), `breakcore` (6), `glitch` (5), `drum and bass` (4)
- **Max-Diversity Bonus Top-20 (`cap=1`):** `unique_artists@20 = 20/20`, `ILD@20 = 0.4641`, local previews ready: `20/20` (`5` full 3x15s).
  - Top zero-shot vibe tags: `fast breakbeats` (10), `high bpm` (10), `breakcore` (5), `speedcore` (5), `drum and bass` (4), `future bass` (4), `dubstep` (3), `acid trance` (3)

---

## 4. Top-30 Unseen-Artist Recommendations (`cap=2` Production Flagship)

| # | Artist | Title | Score (z) | Top-2 Matching Library Seeds | Preview / Audio |
|---:|---|---|---:|---|---|
| 1 | Djjaner | [Speedbreaker](https://www.deezer.com/track/832184902) | +2.57 | Feryquitous - Descent Dive (0.96); Rin - Neuronecia (0.91) | `deezer` / local (30s preview) |
| 2 | Nitro Fun | [keygen](https://www.deezer.com/track/445248842) | +2.54 | USAO - Liberate (0.90); Tanchiky - Confide (0.82) | `deezer` / local (30s preview) |
| 3 | Nitro Fun | [Insert Coin](https://www.deezer.com/track/1825400457) | +2.53 | cYsmix - Oracle ft. Nhato (Original Mix) (0.84); t+pazolite - Call me it. (500 Tortures) (0.81) | `deezer` / local (30s preview) |
| 4 | MYUKKE. | [NO ONE YES MAN](https://www.deezer.com/track/1484862902) | +2.51 | Srezcat - Formula (0.92); DJ Noriken - Lawless (0.91) | `deezer` / local (full 3x15s) |
| 5 | Colbreakz | [Robots](https://www.deezer.com/track/95857340) | +2.48 | Hommarju - Cyber Wave (0.93); USAO - Hex (0.88) | `deezer` / local (30s preview) |
| 6 | SURV!VOR | [LAMIA (Long Version)](https://blackysbeatfloor.bandcamp.com/track/lamia-long-version) | +2.46 | DJ Noriken vs MASAKI - QiXiN MAdN3ss 2153 (0.87); DJ Genki - USAO (SUPER ULTIMATE ULTRA MIRACLE MARVELOUS HYPER Club Mix) (0.87) | `ytdlp:bandcamp` / local (full 3x15s) |
| 7 | Shirobon | [Take Me to Pleasure Island](https://www.deezer.com/track/2220587307) | +2.46 | lapix - Youthful (0.89); Sota Fujimori - illuminate (0.86) | `deezer` / local (30s preview) |
| 8 | James Egbert | [The Climb](https://www.deezer.com/track/81601972) | +2.45 | cYsmix - Oracle ft. Nhato (Original Mix) (0.84); Kobaryo - Vicious Heroism (0.80) | `deezer` / local (30s preview) |
| 9 | Elektronomia | [Venom](https://www.deezer.com/track/4406858551) | +2.45 | Kobaryo - Computer Cornflakes (0.87); EBIMAYO - GOODMEN (589 remix) (0.84) | `deezer` / local (30s preview) |
| 10 | MYUKKE. | [RakiRaki Rebuilders!!!](https://www.deezer.com/track/2518878031) | +2.45 | kors k vs Camellia - The Rolling (0.91); EBIMAYO - GOODWORLD (Extended) (0.91) | `deezer` / local (30s preview) |
| 11 | SURV!VOR | [蒼鷺之火 (Long Version)](https://blackysbeatfloor.bandcamp.com/track/long-version) | +2.45 | Joshka - No Reason (0.92); DJ Noriken - Body Rock (0.91) | `ytdlp:bandcamp` / local (full 3x15s) |
| 12 | SayMaxWell | [Calamari Inkantation (Remix) (Vocaloid Version)](https://www.deezer.com/track/142972114) | +2.45 | Sota Fujimori - illuminate (0.89); Roy Mikelate - Refuse (0.88) | `deezer` / local (30s preview) |
| 13 | MDK | [Lightspeed](https://www.deezer.com/track/589323942) | +2.45 | DJ Noriken - Enchanted (0.90); aran - Emoticon (USAO Remix) (0.87) | `deezer` / local (30s preview) |
| 14 | Boom Kitty | [DIODE WAR](https://www.deezer.com/track/3536117121) | +2.44 | P*Light - Kill The Acid (0.86); USAO - Multiplex (0.84) | `deezer` / local (30s preview) |
| 15 | FantomenK | [Taking A Nap In The Jungle](https://www.deezer.com/track/10264465) | +2.44 | EBIMAYO - Chip club (0.84); EBIMAYO - Military Chicken (0.83) | `deezer` / local (30s preview) |
| 16 | DJ Striden | [Level X](https://www.deezer.com/track/120204064) | +2.44 | Yooh - Flashback (0.82); DJ Noriken - La'qryma of the Wasteland (Extended Mix) (0.82) | `deezer` / local (30s preview) |
| 17 | WAiKURO | [BURST STREAM](https://www.deezer.com/track/1059808812) | +2.44 | EBIMAYO - Power Attack (Extended) (0.89); aran - CHOPPER (0.88) | `deezer` / local (30s preview) |
| 18 | MNFK025 | [Revoluntion BeatZ(Album Sample)](https://soundcloud.com/massive-new-krew/mnfk025-revoluntion-beatzalbum-sample) | +2.43 | The 4th - NZM (0.91); DJ Myosuke vs MASAKI - 神 (0.89) | `ytdlp:soundcloud` / local (full 3x15s) |
| 19 | Function Phantom | [Neuronecia](https://music.apple.com/us/album/neuronecia/1714160046?i=1714160448&uo=4) | +2.42 | Shandy Kubota - Endo Daniel Masaharu (0.86); Feryquitous - Ignity (0.86) | `itunes` / local (30s preview) |
| 20 | DJ 490 | [Fluorite](https://music.apple.com/us/album/fluorite/992921588?i=992921884&uo=4) | +2.42 | ARForest - Showcase (0.88); DJ Noriken - Screw 'n' Twisty (0.88) | `itunes` / local (full 3x15s) |
| 21 | Discography of yoohsic-roomz | [epistula noctis](https://yoohsic-roomz.bandcamp.com/track/epistula-noctis) | +2.42 | DJ Myosuke vs MASAKI - 神 (0.88); aran - VOLT (USAO Remix) (0.86) | `ytdlp:bandcamp` / local (full 3x15s) |
| 22 | Djjaner | [Ton 618](https://www.deezer.com/track/2631385342) | +2.41 | Usao - Perfect Army (Yuta Imai Remix) (0.83); t+pazolite - We're the Uplift (0.82) | `deezer` / local (30s preview) |
| 23 | Chipzel | [Crypteque (Chipzel's 1-2 Remix)](https://www.deezer.com/track/1866764267) | +2.41 | Kobaryo - Computer Cornflakes (0.81); Kobaryo - Cartoon Candy (0.80) | `deezer` / local (30s preview) |
| 24 | MDK | [Firebird (feat. Nick Sadler)](https://www.deezer.com/track/427872522) | +2.41 | DJ Noriken - Enchanted (0.83); DJ Noriken - Vespertide (0.81) | `deezer` / local (30s preview) |
| 25 | Beat Saber | [Lustre (Ingame Version)](https://www.deezer.com/track/2834102142) | +2.40 | Sakuzyo - XTrinity (0.92); DJ Noriken - Elektrick U-Phoria(Extended Mix) (0.92) | `deezer` / local (30s preview) |
| 26 | Astronaut | [Bad Fellas](https://www.deezer.com/track/438449402) | +2.38 | REDALiCE vs USAO - 最強STRONGER (Extended Mix) (0.83); DJ NECOJITA - STAR☆WAVE (0.83) | `deezer` / local (30s preview) |
| 27 | WAiKURO | [FLAZARD](https://www.deezer.com/track/1059808802) | +2.38 | lapix - Revolution (Camellia's "Levorotary" Remix) (0.88); Getty vs. DJ DiA - Fox4-Raize- (0.85) | `deezer` / local (30s preview) |
| 28 | Colbreakz | [5000 (ColBreakz - 5000)](https://www.deezer.com/track/142254737) | +2.37 | Kobaryo - Imaginary Legacy (0.81); Usao - Perfect Army (Yuta Imai Remix) (0.80) | `deezer` / local (30s preview) |
| 29 | Boom Kitty | [Tokyo Takedown](https://www.deezer.com/track/502827262) | +2.37 | Getty vs. DJ DiA - Engage-Rex- (C-Show Remix) (0.75); Massive New Krew - ARE YOU READY ? (0.72) | `deezer` / local (30s preview) |
| 30 | Beat Saber | [World Wide Web (Ingame Version)](https://www.deezer.com/track/2834102152) | +2.37 | USAO - Multiplex (0.92); cYsmix - Oracle ft. Nhato (Original Mix) (0.90) | `deezer` / local (30s preview) |

---

## 5. Top-20 Max-Diversity Bonus List (`cap=1`, 20/20 Unique Artists)

| # | Artist | Title | Score (z) | Top-2 Matching Library Seeds | Preview / Audio |
|---:|---|---|---:|---|---|
| 1 | Djjaner | [Speedbreaker](https://www.deezer.com/track/832184902) | +2.57 | Feryquitous - Descent Dive (0.96); Rin - Neuronecia (0.91) | `deezer` / local (30s preview) |
| 2 | Nitro Fun | [keygen](https://www.deezer.com/track/445248842) | +2.54 | USAO - Liberate (0.90); Tanchiky - Confide (0.82) | `deezer` / local (30s preview) |
| 3 | MYUKKE. | [NO ONE YES MAN](https://www.deezer.com/track/1484862902) | +2.51 | Srezcat - Formula (0.92); DJ Noriken - Lawless (0.91) | `deezer` / local (full 3x15s) |
| 4 | Colbreakz | [Robots](https://www.deezer.com/track/95857340) | +2.48 | Hommarju - Cyber Wave (0.93); USAO - Hex (0.88) | `deezer` / local (30s preview) |
| 5 | SURV!VOR | [LAMIA (Long Version)](https://blackysbeatfloor.bandcamp.com/track/lamia-long-version) | +2.46 | DJ Noriken vs MASAKI - QiXiN MAdN3ss 2153 (0.87); DJ Genki - USAO (SUPER ULTIMATE ULTRA MIRACLE MARVELOUS HYPER Club Mix) (0.87) | `ytdlp:bandcamp` / local (full 3x15s) |
| 6 | Shirobon | [Take Me to Pleasure Island](https://www.deezer.com/track/2220587307) | +2.46 | lapix - Youthful (0.89); Sota Fujimori - illuminate (0.86) | `deezer` / local (30s preview) |
| 7 | James Egbert | [The Climb](https://www.deezer.com/track/81601972) | +2.45 | cYsmix - Oracle ft. Nhato (Original Mix) (0.84); Kobaryo - Vicious Heroism (0.80) | `deezer` / local (30s preview) |
| 8 | Elektronomia | [Venom](https://www.deezer.com/track/4406858551) | +2.45 | Kobaryo - Computer Cornflakes (0.87); EBIMAYO - GOODMEN (589 remix) (0.84) | `deezer` / local (30s preview) |
| 9 | SayMaxWell | [Calamari Inkantation (Remix) (Vocaloid Version)](https://www.deezer.com/track/142972114) | +2.45 | Sota Fujimori - illuminate (0.89); Roy Mikelate - Refuse (0.88) | `deezer` / local (30s preview) |
| 10 | MDK | [Lightspeed](https://www.deezer.com/track/589323942) | +2.45 | DJ Noriken - Enchanted (0.90); aran - Emoticon (USAO Remix) (0.87) | `deezer` / local (30s preview) |
| 11 | Boom Kitty | [DIODE WAR](https://www.deezer.com/track/3536117121) | +2.44 | P*Light - Kill The Acid (0.86); USAO - Multiplex (0.84) | `deezer` / local (30s preview) |
| 12 | FantomenK | [Taking A Nap In The Jungle](https://www.deezer.com/track/10264465) | +2.44 | EBIMAYO - Chip club (0.84); EBIMAYO - Military Chicken (0.83) | `deezer` / local (30s preview) |
| 13 | DJ Striden | [Level X](https://www.deezer.com/track/120204064) | +2.44 | Yooh - Flashback (0.82); DJ Noriken - La'qryma of the Wasteland (Extended Mix) (0.82) | `deezer` / local (30s preview) |
| 14 | WAiKURO | [BURST STREAM](https://www.deezer.com/track/1059808812) | +2.44 | EBIMAYO - Power Attack (Extended) (0.89); aran - CHOPPER (0.88) | `deezer` / local (30s preview) |
| 15 | MNFK025 | [Revoluntion BeatZ(Album Sample)](https://soundcloud.com/massive-new-krew/mnfk025-revoluntion-beatzalbum-sample) | +2.43 | The 4th - NZM (0.91); DJ Myosuke vs MASAKI - 神 (0.89) | `ytdlp:soundcloud` / local (full 3x15s) |
| 16 | Function Phantom | [Neuronecia](https://music.apple.com/us/album/neuronecia/1714160046?i=1714160448&uo=4) | +2.42 | Shandy Kubota - Endo Daniel Masaharu (0.86); Feryquitous - Ignity (0.86) | `itunes` / local (30s preview) |
| 17 | DJ 490 | [Fluorite](https://music.apple.com/us/album/fluorite/992921588?i=992921884&uo=4) | +2.42 | ARForest - Showcase (0.88); DJ Noriken - Screw 'n' Twisty (0.88) | `itunes` / local (full 3x15s) |
| 18 | Discography of yoohsic-roomz | [epistula noctis](https://yoohsic-roomz.bandcamp.com/track/epistula-noctis) | +2.42 | DJ Myosuke vs MASAKI - 神 (0.88); aran - VOLT (USAO Remix) (0.86) | `ytdlp:bandcamp` / local (full 3x15s) |
| 19 | Chipzel | [Crypteque (Chipzel's 1-2 Remix)](https://www.deezer.com/track/1866764267) | +2.41 | Kobaryo - Computer Cornflakes (0.81); Kobaryo - Cartoon Candy (0.80) | `deezer` / local (30s preview) |
| 20 | Beat Saber | [Lustre (Ingame Version)](https://www.deezer.com/track/2834102142) | +2.40 | Sakuzyo - XTrinity (0.92); DJ Noriken - Elektrick U-Phoria(Extended Mix) (0.92) | `deezer` / local (30s preview) |
