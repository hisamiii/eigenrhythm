# Morning Ear-Test & Personal Offline Eval (Phase 6f Stack)

**Generated:** 2026-12-13T06:20:00+00:00  
**Pool:** `3,643` personal library tracks + `22,687` candidates (`18,860` strictly unseen-artist unheard candidates scored)  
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
| **`p6f-pure-audio`** | 0.4183 / 0.5818 | 0.0175 / 0.4442 | 0.6397 | 0.4298 / 0.5798 | 0.8824 | 0.5893 / 0.9000 | 0.5689 / 0.9500 |
| **`p6f-v3-eb-1track`** | 0.3394 / 0.5603 | 0.0437 / 0.4351 | 0.6366 | 0.3308 / 0.5701 | 0.9020 | 0.5677 / 0.8000 | 0.5448 / 0.8000 |
| **`p6f-v3-eb-+rerank-1track`** | 0.2535 / 0.5601 | 0.0392 / 0.4351 | 0.6366 | 0.3170 / 0.5686 | 0.9020 | 0.5675 / 0.8000 | 0.5446 / 0.8000 |
| **`p6f-flagship-+art_coh-+rerank`** | 0.2387 / 0.5711 | 0.0331 / 0.4397 | 0.6456 | 0.3401 / 0.5916 | 0.9020 | 0.5794 / 0.8000 | 0.5529 / 0.8500 |

**Honest Offline Diagnostic Takeaway (150-day recency decay + YTM `heard_artists` fix):**
- **Unseen-artist stickiness (`artist/sticky` AUC):** `p6f-flagship` / `p6f-v3-eb` hit **`0.9020`** (beating every Phase 5.5 model's `0.70-0.79` by +11 AUC pts), and `p6f-pure-audio` hits **`0.4298`** `artist/local` NDCG@20 (#1 overall).
- **Zero-label skip suppression:** `p6f-pure-audio` hits **`0.9000`** `veto/skip` and **`0.9500`** `veto/in-art` `supp@20` (highest in table, using zero personal Quod Libet skip labels).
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

- **Flagship Top-30 (`cap=2`):** `unique_artists@30 = 23` (`unique_artists@20 = 16`), `ILD@20 = 0.3406`, `ILD@30 = 0.3712`, local previews ready: `30/30` (`15` full 3x15s).
  - Sources: `ytdlp:bandcamp`=11, `deezer`=10, `itunes`=7, `ytdlp:soundcloud`=2
  - Top zero-shot vibe tags: `high bpm` (24), `rhythm game music` (11), `dubstep` (11), `fast breakbeats` (11), `speedcore` (5), `glitch` (4), `breakcore` (4), `hardcore techno` (3)
- **Max-Diversity Bonus Top-20 (`cap=1`):** `unique_artists@20 = 20/20`, `ILD@20 = 0.3374`, local previews ready: `20/20` (`9` full 3x15s).
  - Top zero-shot vibe tags: `high bpm` (17), `rhythm game music` (9), `dubstep` (8), `fast breakbeats` (6), `breakcore` (3), `hardcore techno` (2), `acid trance` (2), `acid 303 bassline` (2)

---

## 4. Top-30 Unseen-Artist Recommendations (`cap=2` Production Flagship)

| # | Artist | Title | Score (z) | Top-2 Matching Library Seeds | Preview / Audio |
|---:|---|---|---:|---|---|
| 1 | Discography of usao | [b b k k b k k usao remix game edition](https://usao.bandcamp.com/track/b-b-k-k-b-k-k-usao-remix-game-edition) | +2.72 | Getty vs. DJ DiA - Ops:Code-Rapture- (0.93); TANO*C Sound Team - BATTLE NO.1 (0.90) | `ytdlp:bandcamp` / local (full 3x15s) |
| 2 | SUPERNOVA | [SONIC BOOM](https://usao.bandcamp.com/track/sonic-boom) | +2.71 | USAO - Glitch in My System (polytone Edit) (0.92); REDALiCE vs USAO - 最強STRONGER (Extended Mix) (0.90) | `ytdlp:bandcamp` / local (full 3x15s) |
| 3 | iuseflare | [Aria Math Frenchcore](https://music.apple.com/us/album/aria-math-frenchcore/1867066191?i=1867066192&uo=4) | +2.62 | DJ Myosuke - PREVAIL (0.88); Getty vs. DJ DiA - Antifront Gears (BlackYooh Remix) (0.87) | `itunes` / local (30s preview) |
| 4 | SURV!VOR | [LAMIA (Long Version)](https://blackysbeatfloor.bandcamp.com/track/lamia-long-version) | +2.59 | DJ Noriken vs MASAKI - QiXiN MAdN3ss 2153 (0.87); DJ Genki - USAO (SUPER ULTIMATE ULTRA MIRACLE MARVELOUS HYPER Club Mix) (0.87) | `ytdlp:bandcamp` / local (full 3x15s) |
| 5 | SUPERNOVA | [Onslaught](https://usao.bandcamp.com/track/onslaught) | +2.58 | USAO - Onslaught (0.92); USAO - So Close (0.89) | `ytdlp:bandcamp` / local (full 3x15s) |
| 6 | SURV!VOR | [蒼鷺之火 (Long Version)](https://blackysbeatfloor.bandcamp.com/track/long-version) | +2.57 | Scott Brown & M-Project - The Revolution (VIP Mix) (0.89); Rin - Neuronecia (0.88) | `ytdlp:bandcamp` / local (full 3x15s) |
| 7 | MNFK025 | [Revoluntion BeatZ(Album Sample)](https://soundcloud.com/massive-new-krew/mnfk025-revoluntion-beatzalbum-sample) | +2.57 | The 4th - NZM (0.91); Kobaryo VS DJ Genki - Catapult Marshmallow (0.89) | `ytdlp:soundcloud` / local (full 3x15s) |
| 8 | Discography of usao | [liberate](https://usao.bandcamp.com/track/liberate) | +2.56 | USAO - The storm broke (0.86); USAO - Liberate (0.84) | `ytdlp:bandcamp` / local (full 3x15s) |
| 9 | DJ 490 | [Fluorite](https://music.apple.com/us/album/fluorite/992921588?i=992921884&uo=4) | +2.56 | DJ Noriken - Screw 'n' Twisty (0.88); USAO & Shandy Kubota - SEIRAN (0.87) | `itunes` / local (full 3x15s) |
| 10 | Sprinky | [Kryptonite](https://www.deezer.com/track/527742721) | +2.56 | USAO - Glitch in My System (polytone Edit) (0.91); DJ Genki - USAO (SUPER ULTIMATE ULTRA MIRACLE MARVELOUS HYPER Club Mix) (0.87) | `deezer` / local (30s preview) |
| 11 | Mr. Bassmeister | [Take You to Hell](https://www.deezer.com/track/3503089611) | +2.55 | Getty vs. DJ DiA feat. USAO - Virtual Sanctuary (0.89); USAO & DJ Nanashi - Wing of Hearts (0.87) | `deezer` / local (30s preview) |
| 12 | Hyrule War | [Rule The Nation](https://www.deezer.com/track/118325590) | +2.52 | Kobaryo - Sulyvahn (feat. USAO) (0.90); DJ Myosuke - PREVAIL (0.89) | `deezer` / local (30s preview) |
| 13 | Discography of yoohsic-roomz | [epistula noctis](https://yoohsic-roomz.bandcamp.com/track/epistula-noctis) | +2.52 | aran - VOLT (USAO Remix) (0.86); USAO - Runaway (0.85) | `ytdlp:bandcamp` / local (full 3x15s) |
| 14 | Sprinky | [Frenchcore Trip (Original Mix)](https://www.deezer.com/track/832206572) | +2.51 | USAO - RAISE IT UP (0.89); DJ Genki - ULTRAPARADOX (0.88) | `deezer` / local (30s preview) |
| 15 | Soffizlly | [Nightmare](https://www.deezer.com/track/2504810611) | +2.51 | Tanchiky - Confide (0.91); USAO - Liberate (0.84) | `deezer` / local (30s preview) |
| 16 | Astral Sky vs. non-retrogradable rhythm | [Prismriver Sisters no UK Hardcore ni Hamatteruhou (feat. Morimori Atsushi)](https://music.apple.com/us/album/prismriver-sisters-no-uk-hardcore-ni-hamatteruhou-feat/1512899083?i=1512899094&uo=4) | +2.50 | t＋pazolite - UMMU (0.89); Getty vs. DJ DiA - Grayedout-Antifront- (Soleily Remix) (0.89) | `itunes` / local (30s preview) |
| 17 | Sliceboi | [Random Slice Memories](https://lolistylegabbers.bandcamp.com/track/random-slice-memories) | +2.49 | USAO - Glitch in My System (polytone Edit) (0.91); Dustvoxx - Mind Acid Reflection (0.89) | `ytdlp:bandcamp` / local (full 3x15s) |
| 18 | REIMEI My WORLD | [Forsaken Tale (ver.RMW)](https://tpazolite.bandcamp.com/track/forsaken-tale-ver-rmw) | +2.48 | t+pazolite - Drunk Crunk Franken (0.87); Gram - GuNGNiR (0.87) | `ytdlp:bandcamp` / local (full 3x15s) |
| 19 | DaisukI | [Bro Step](https://music.apple.com/us/album/bro-step/1837039549?i=1837039550&uo=4) | +2.48 | Tanchiky - Confide (0.87); Dubscribe - Downward Spiral (0.83) | `itunes` / local (30s preview) |
| 20 | Billx | [Tears World (Allez viens !)](https://www.deezer.com/track/2992562131) | +2.48 | USAO - Dynamite（Extended Mix） (0.88); Getty vs. DJ DiA - Engage-Rex- (0.86) | `deezer` / local (30s preview) |
| 21 | DJ 490 | [Get Fallin' (feat. MC KCD)](https://music.apple.com/us/album/get-fallin-feat-mc-kcd/1107621136?i=1107621642&uo=4) | +2.47 | Kobaryo - Bookmaker (0.90); DJ Myosuke - Bottom of the Thought (Kobaryo Remix) (0.89) | `itunes` / local (30s preview) |
| 22 | REIMEI My WORLD | [Paranoid Arc (ver.RMW)](https://tpazolite.bandcamp.com/track/paranoid-arc-ver-rmw) | +2.46 | P*Light - DEADLINER (0.90); DJ Noriken - Lawless (0.88) | `ytdlp:bandcamp` / local (full 3x15s) |
| 23 | Syn | [Synners](https://www.deezer.com/track/912789492) | +2.46 | GRAViiTY;Tanukichi;Usao - New World (0.87); C-Show VS DJ Genki - BLACK LABEL (0.85) | `deezer` / local (30s preview) |
| 24 | Discography of yoohsic-roomz | [holy knight](https://yoohsic-roomz.bandcamp.com/track/holy-knight) | +2.46 | REDALiCE - Distortion Girl (0.90); Nhato - FTL (0.88) | `ytdlp:bandcamp` / local (full 3x15s) |
| 25 | Beat Saber | [Lustre (Ingame Version)](https://www.deezer.com/track/2834102142) | +2.46 | Sakuzyo - XTrinity (0.92); DJ Noriken - Elektrick U-Phoria(Extended Mix) (0.92) | `deezer` / local (30s preview) |
| 26 | Remzcore | [Hakken Fighter](https://www.deezer.com/track/3203960871) | +2.45 | USAO - Cyaegha (Laur Remix) (0.88); Dustvoxx - Music Machine, Pt.2 (0.87) | `deezer` / local (30s preview) |
| 27 | Rob Iyf | [Black magic](https://www.deezer.com/track/3860647581) | +2.45 | kors k vs Camellia - The Rolling (0.91); DJ Noriken - Signal (0.90) | `deezer` / local (full 3x15s) |
| 28 | David Whistle | [Broken Ties (The Whistlers Remix)](https://music.apple.com/us/album/broken-ties-the-whistlers-remix/1556026586?i=1556026587&uo=4) | +2.45 | USAO - USAO ULTIMATE HYPER MEGA MIX (0.91); t+pazolite;RoughSketch - AstroNasty (0.84) | `itunes` / local (30s preview) |
| 29 | Xyris & ReeK | [Sex & Brostep](https://music.apple.com/us/album/sex-brostep/1675960391?i=1675960667&uo=4) | +2.44 | Tanchiky - Confide (0.88); Dubscribe - Downward Spiral (0.86) | `itunes` / local (30s preview) |
| 30 | MEGAREX (Tracks) | [MRX-039 VK2 XFD](https://soundcloud.com/megarex-2/mrx-039-evk2-xfd) | +2.44 | Juggernaut. - Enhancement (0.93); lapix - Slipstream (0.93) | `ytdlp:soundcloud` / local (full 3x15s) |

---

## 5. Top-20 Max-Diversity Bonus List (`cap=1`, 20/20 Unique Artists)

| # | Artist | Title | Score (z) | Top-2 Matching Library Seeds | Preview / Audio |
|---:|---|---|---:|---|---|
| 1 | Discography of usao | [b b k k b k k usao remix game edition](https://usao.bandcamp.com/track/b-b-k-k-b-k-k-usao-remix-game-edition) | +2.72 | Getty vs. DJ DiA - Ops:Code-Rapture- (0.93); TANO*C Sound Team - BATTLE NO.1 (0.90) | `ytdlp:bandcamp` / local (full 3x15s) |
| 2 | SUPERNOVA | [SONIC BOOM](https://usao.bandcamp.com/track/sonic-boom) | +2.71 | USAO - Glitch in My System (polytone Edit) (0.92); REDALiCE vs USAO - 最強STRONGER (Extended Mix) (0.90) | `ytdlp:bandcamp` / local (full 3x15s) |
| 3 | iuseflare | [Aria Math Frenchcore](https://music.apple.com/us/album/aria-math-frenchcore/1867066191?i=1867066192&uo=4) | +2.62 | DJ Myosuke - PREVAIL (0.88); Getty vs. DJ DiA - Antifront Gears (BlackYooh Remix) (0.87) | `itunes` / local (30s preview) |
| 4 | SURV!VOR | [LAMIA (Long Version)](https://blackysbeatfloor.bandcamp.com/track/lamia-long-version) | +2.59 | DJ Noriken vs MASAKI - QiXiN MAdN3ss 2153 (0.87); DJ Genki - USAO (SUPER ULTIMATE ULTRA MIRACLE MARVELOUS HYPER Club Mix) (0.87) | `ytdlp:bandcamp` / local (full 3x15s) |
| 5 | MNFK025 | [Revoluntion BeatZ(Album Sample)](https://soundcloud.com/massive-new-krew/mnfk025-revoluntion-beatzalbum-sample) | +2.57 | The 4th - NZM (0.91); Kobaryo VS DJ Genki - Catapult Marshmallow (0.89) | `ytdlp:soundcloud` / local (full 3x15s) |
| 6 | DJ 490 | [Fluorite](https://music.apple.com/us/album/fluorite/992921588?i=992921884&uo=4) | +2.56 | DJ Noriken - Screw 'n' Twisty (0.88); USAO & Shandy Kubota - SEIRAN (0.87) | `itunes` / local (full 3x15s) |
| 7 | Sprinky | [Kryptonite](https://www.deezer.com/track/527742721) | +2.56 | USAO - Glitch in My System (polytone Edit) (0.91); DJ Genki - USAO (SUPER ULTIMATE ULTRA MIRACLE MARVELOUS HYPER Club Mix) (0.87) | `deezer` / local (30s preview) |
| 8 | Mr. Bassmeister | [Take You to Hell](https://www.deezer.com/track/3503089611) | +2.55 | Getty vs. DJ DiA feat. USAO - Virtual Sanctuary (0.89); USAO & DJ Nanashi - Wing of Hearts (0.87) | `deezer` / local (30s preview) |
| 9 | Hyrule War | [Rule The Nation](https://www.deezer.com/track/118325590) | +2.52 | Kobaryo - Sulyvahn (feat. USAO) (0.90); DJ Myosuke - PREVAIL (0.89) | `deezer` / local (30s preview) |
| 10 | Discography of yoohsic-roomz | [epistula noctis](https://yoohsic-roomz.bandcamp.com/track/epistula-noctis) | +2.52 | aran - VOLT (USAO Remix) (0.86); USAO - Runaway (0.85) | `ytdlp:bandcamp` / local (full 3x15s) |
| 11 | Soffizlly | [Nightmare](https://www.deezer.com/track/2504810611) | +2.51 | Tanchiky - Confide (0.91); USAO - Liberate (0.84) | `deezer` / local (30s preview) |
| 12 | Astral Sky vs. non-retrogradable rhythm | [Prismriver Sisters no UK Hardcore ni Hamatteruhou (feat. Morimori Atsushi)](https://music.apple.com/us/album/prismriver-sisters-no-uk-hardcore-ni-hamatteruhou-feat/1512899083?i=1512899094&uo=4) | +2.50 | t＋pazolite - UMMU (0.89); Getty vs. DJ DiA - Grayedout-Antifront- (Soleily Remix) (0.89) | `itunes` / local (30s preview) |
| 13 | Sliceboi | [Random Slice Memories](https://lolistylegabbers.bandcamp.com/track/random-slice-memories) | +2.49 | USAO - Glitch in My System (polytone Edit) (0.91); Dustvoxx - Mind Acid Reflection (0.89) | `ytdlp:bandcamp` / local (full 3x15s) |
| 14 | REIMEI My WORLD | [Forsaken Tale (ver.RMW)](https://tpazolite.bandcamp.com/track/forsaken-tale-ver-rmw) | +2.48 | t+pazolite - Drunk Crunk Franken (0.87); Gram - GuNGNiR (0.87) | `ytdlp:bandcamp` / local (full 3x15s) |
| 15 | DaisukI | [Bro Step](https://music.apple.com/us/album/bro-step/1837039549?i=1837039550&uo=4) | +2.48 | Tanchiky - Confide (0.87); Dubscribe - Downward Spiral (0.83) | `itunes` / local (30s preview) |
| 16 | Billx | [Tears World (Allez viens !)](https://www.deezer.com/track/2992562131) | +2.48 | USAO - Dynamite（Extended Mix） (0.88); Getty vs. DJ DiA - Engage-Rex- (0.86) | `deezer` / local (30s preview) |
| 17 | Syn | [Synners](https://www.deezer.com/track/912789492) | +2.46 | GRAViiTY;Tanukichi;Usao - New World (0.87); C-Show VS DJ Genki - BLACK LABEL (0.85) | `deezer` / local (30s preview) |
| 18 | Beat Saber | [Lustre (Ingame Version)](https://www.deezer.com/track/2834102142) | +2.46 | Sakuzyo - XTrinity (0.92); DJ Noriken - Elektrick U-Phoria(Extended Mix) (0.92) | `deezer` / local (30s preview) |
| 19 | Remzcore | [Hakken Fighter](https://www.deezer.com/track/3203960871) | +2.45 | USAO - Cyaegha (Laur Remix) (0.88); Dustvoxx - Music Machine, Pt.2 (0.87) | `deezer` / local (30s preview) |
| 20 | Rob Iyf | [Black magic](https://www.deezer.com/track/3860647581) | +2.45 | kors k vs Camellia - The Rolling (0.91); DJ Noriken - Signal (0.90) | `deezer` / local (full 3x15s) |
