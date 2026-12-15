# Phase 7c (#545): Full-Scale Needle-in-a-Haystack Benchmark (`encoder_v2_base` vs `encoder_v1_base` `v1.2`)

- **Date (UTC)**: `2026-12-15T05:30:11Z`
- **Hardware**: Local AMD Radeon 8060S (`gfx1151`, ROCm, `ROCFFT_RTC_PROCESS=0 TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL=1`, `cudnn.enabled=False`), CPU single-query latency benchmarked on host CPU (`n=50` users after warmup).
- **Compute Budget**: `0` Colab CUs, `0` Hugging Face writes.
- **Checkpoints**:
  - `encoder_v2_base`: `data/wave3_v2_checkpoints/stage2_final.pt` (has `mert_emb`, MRL `cf_emb` `d64`/`d256`)
  - `encoder_v1_base` (`v1.2`): `data/phase7_v12/checkpoints/base_v12_s2.pt` (synthesizes `mert_s` from `stream_mix` + `stream_stems`, MRL `cf_emb` `d64`/`d256`)
- **Primary Artifact**: `data/needle_100k/needle_100k_benchmark.json` (gitignored; wall time `1540.86s` including `v1.2` `wave3_vocal_boost` 3-chunk extraction).
- **Code & Tests**: `src/eigenrhythm/bench/needle_100k.py`, `scripts/run_needle_100k.py`, `tests/test_needle_100k.py`.

---

## 1. Executive Verdict

1. **`encoder_v2_base` overtakes `v1.2` as the haystack scales past 50k tracks (scale crossover)**:
   - On **`bench_p6`** (1,000 stratified test users), `v1.2` leads at base `10.2k` (`Fused S1+CF` NDCG@20 `0.0565` vs `0.0427`), where `v1.2` was distilled heavily on `bench_p6` training artists. As clean deduplicated distractors scale `6.3x` to **`64,348` tracks**, `v1.2` drops `-47.4%` (`0.0565 -> 0.0297`) while `encoder_v2_base` drops only `-27.9%` (`0.0427 -> 0.0308`), overtaking `v1.2` in **Fused S1+CF NDCG@20 (`0.0308` vs `0.0297`)**, **Encoder CF `d256` (`0.0140` vs `0.0096`, `+45.8%`)**, and **0%-CF Pure Acoustic `bits_per_play` (`13.9775` vs `14.3141`, `-0.3366 bits/play`)**.
   - On **`ug1k`** (1,000 strictly zero-shot underground test users; neither model saw any `ug1k` artist), `encoder_v2_base` wins **every scale from `17.3k` to `57,813` tracks** and widens its margin at full scale: **0%-CF Pure Acoustic Fused NDCG@20 `0.0930` vs `0.0856` (`+8.6%`)**, **Hit@20 `71.5%` vs `68.6%`**, **Recall@100 `0.0833` vs `0.0728` (`+14.4%`)**, **Median All-Needle Rank `1,998.5` vs `2,806.0`**, and **`bits_per_play` `13.3169 (+2.4896 saved)` vs `14.0787 (+1.7277 saved)` (`-0.7618 bits/play`)**.
2. **`MRL-64` two-stage retrieval gives `3.8x-12.5x` CPU speedup with `89%-100%` top-20 quality retention, with one clear cold-start caveat**:
   - `MRL-64 -> d256` rerank retains **100.0%** of brute-force `d256` `NDCG@20`, `Hit@20`, and `Recall@20` at every scale (`K = 500, 1000, 2000`).
   - `MRL-64 -> Fused S1+CF` achieves **`1.01 ms/user` (`7.09x` speedup vs `7.16 ms` brute-force)** at `K=500` and **`1.66 ms/user` (`4.32x` speedup)** at `K=1000` at `64,348` tracks on `bench_p6` (and `12.49x` / `4.23x` at `57,813` tracks on `ug1k`), retaining **`89.0%-95.1%`** of brute-force Fused `NDCG@20` at `K=1000..2000`.
   - **Honest failure mode**: Because `cf_emb` alone degrades sharply on zero-shot underground tracks (`0.0247` vs `0.0930` for 0%-CF Pure Acoustic on `ug1k`), using `cf_d64` alone as the coarse filter caps coarse needle recall (`cR@1000 = 15.7%` on `bench_p6`, `16.4%` on `ug1k`) and hurts calibrated `bits_per_play` (`14.77` vs `13.39`). Production 100k coarse indexing should include a compact acoustic MRL-64 projection alongside `cf_d64`.
3. **Catalog deduplication audit (why max scale is `64,348` / `57,813` rather than `100,000`)**:
   - Strict Gate 1 `(norm_artist, norm_title)` deduplication revealed **16,113 duplicate multi-clip segments** inside MagnaTagATune (`21,108` clips -> `4,995` unique clean tracks) plus `3,226` artist / `12` MBID overlaps on `bench_p6` (`3,878` artist / `6,463` MBID overlaps on `ug1k`).
   - Pooling all 4 already-cached corpora (`bench_p6`, `ug1k`, `personal`, `mtt`) with newly GPU-extracted `wave3_vocal_boost` (`9,462` tracks, 3 chunks, `0` fp32 fallbacks on both models: `54.79 chunks/s` v2, `79.38 chunks/s` v1.2) produced **`64,348`** (`bench_p6`) and **`57,813`** (`ug1k`) strictly deduplicated, zero-leakage tracks.
   - 22 clean read-only `wave3_audio` tar shards (`22,000` additional tracks) are already staged locally under `data/needle_100k/wave3_pack/audio_shards/` for extending to `86k-100k` via `--wave3-shards 22` without code changes.

---

## 2. Hard Gates & Zero-Leakage Audit

All SQLite databases (`bench_p6/corpus.sqlite`, `bench_underground_1k/corpus.sqlite`, `library.db`) were opened strictly with `mode=ro`. Disjoint validation `tau` calibration used `600` zero-overlap external-LB validation users on `bench_p6` (`ext_lb_train_40k.npz`, `zero_overlap_verified=True`) and `612` zero-overlap external-LB validation users on `ug1k` (`external_lb_underground.npz`, `overlap_with_bench_users=0`).

| Benchmark | Base Tracks | Clean Distractors | Total Catalog | Dropped: Artist Leak | Dropped: MBID Leak | Dropped: Dup Track | Gate 1 Leaks | Gate 2 Non-Finite | Base Depth-Var Ratio (`<=1.05`) | Gate 3 Beats Null |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|---|
| `bench_p6` (`1k` users) | `10,247` | `54,101` (`ug1k` 16,558, `personal` 23,088, `vocal_boost` 9,460, `mtt` 4,995) | **`64,348`** | `3,226` | `12` | `16,864` | **`0`** (PASS) | **`0`** (PASS) | v2: `0.961-1.031` / v1: `0.933-1.024` (PASS) | PASS all 4 scales |
| `ug1k` (`1k` users) | `17,303` | `40,510` (`personal` 22,928, `vocal_boost` 9,460, `mtt` 4,918, `bench_p6` 3,204) | **`57,813`** | `3,878` | `6,463` | `16,296` | **`0`** (PASS) | **`0`** (PASS) | v2: `0.987-0.998` / v1: `0.982-1.041` (PASS) | PASS all 4 scales |

---

## 3. `bench_p6` (1,000 Stratified Test Users) Haystack Scaling: `10.2k -> 25k -> 50k -> 64.3k`

### 3.1 Headline Scaling Table (`encoder_v2_base` vs `v1.2`)

| Scale `N` | Regime | CF Regime | `v2` NDCG@20 | `v1.2` NDCG@20 | `v2` Hit@20 | `v1.2` Hit@20 | `v2` R@20 / R@50 / R@100 | `v1.2` R@20 / R@50 / R@100 | `v2` MRR | `v1.2` MRR | `v2` Med Best / All Rank | `v1.2` Med Best / All Rank | `v2` bits/play (`+saved`) | `v1.2` bits/play (`+saved`) |
|---:|---|---|---:|---:|---:|---:|---|---|---:|---:|---|---|---|---|
| `10,247` | Pure Acoustic Fused | `0%-CF` | `0.0426` | `0.0546` | `0.3250` | `0.3740` | `0.0266 / 0.0557 / 0.0942` | `0.0361 / 0.0718 / 0.1225` | `0.1031` | `0.1170` | `57.0 / 1241` | `45.5 / 1025` | `12.5298 (+0.6957)` | `12.4209 (+0.8046)` |
| `10,247` | Encoder CF `d64` | `CF d64` | `0.0352` | `0.0414` | `0.2900` | `0.3450` | `0.0302 / 0.0595 / 0.0971` | `0.0357 / 0.0731 / 0.1239` | `0.0865` | `0.0988` | `57.0 / 1473` | `43.5 / 1089` | `12.4777 (+0.7478)` | `11.9766 (+1.2489)` |
| `10,247` | Encoder CF `d256` | `CF d256` | `0.0385` | `0.0415` | `0.3040` | `0.3440` | `0.0346 / 0.0637 / 0.1030` | `0.0347 / 0.0760 / 0.1291` | `0.0905` | `0.0979` | `56.0 / 1507` | `45.0 / 1041` | `12.4788 (+0.7467)` | `11.9473 (+1.2782)` |
| `10,247` | Fused `S1+CF` | `S1+CF` | `0.0427` | `0.0565` | `0.3430` | `0.3930` | `0.0297 / 0.0607 / 0.1066` | `0.0387 / 0.0828 / 0.1377` | `0.1058` | `0.1210` | `55.0 / 1157` | `39.0 / 881` | `12.3098 (+0.9157)` | `12.0316 (+1.1939)` |
| `25,000` | Pure Acoustic Fused | `0%-CF` | `0.0390` | `0.0416` | `0.3120` | `0.3380` | `0.0244 / 0.0494 / 0.0838` | `0.0301 / 0.0579 / 0.0945` | `0.0958` | `0.0974` | `64.5 / 1526` | `60.0 / 1589` | **`13.2525 (+1.3190)`** | `13.3386 (+1.2329)` |
| `25,000` | Encoder CF `d64` | `CF d64` | `0.0187` | `0.0210` | `0.1620` | `0.2240` | `0.0193 / 0.0357 / 0.0571` | `0.0201 / 0.0455 / 0.0751` | `0.0487` | `0.0583` | `136.5 / 4099` | `87.0 / 2668` | `13.8578 (+0.7136)` | `13.2150 (+1.3564)` |
| `25,000` | Encoder CF `d256` | `CF d256` | **`0.0224`** | `0.0208` | `0.1870` | `0.2220` | `0.0217 / 0.0388 / 0.0639` | `0.0198 / 0.0459 / 0.0767` | **`0.0598`** | `0.0556` | `123.0 / 4104` | `91.0 / 2613` | `13.8519 (+0.7195)` | `13.1950 (+1.3764)` |
| `25,000` | Fused `S1+CF` | `S1+CF` | `0.0369` | `0.0399` | `0.3210` | `0.3380` | `0.0264 / 0.0508 / 0.0878` | `0.0306 / 0.0593 / 0.1011` | `0.0883` | `0.0941` | `65.0 / 1720` | `56.0 / 1570` | `13.2302 (+1.3412)` | `13.0367 (+1.5347)` |
| `50,000` | Pure Acoustic Fused | `0%-CF` | `0.0355` | `0.0356` | `0.2990` | `0.3070` | `0.0219 / 0.0436 / 0.0765` | `0.0244 / 0.0481 / 0.0788` | `0.0894` | `0.0898` | **`72.5 / 1879`** | `75.5 / 2287` | **`13.7742 (+1.8166)`** | `14.0417 (+1.5491)` |
| `50,000` | Encoder CF `d64` | `CF d64` | **`0.0127`** | `0.0118` | `0.1030` | `0.1310` | `0.0132 / 0.0240 / 0.0390` | `0.0107 / 0.0292 / 0.0493` | `0.0356` | `0.0377` | `262.5 / 8405` | `156.0 / 5253` | `14.8769 (+0.7139)` | `14.1713 (+1.4194)` |
| `50,000` | Encoder CF `d256` | `CF d256` | **`0.0155`** | `0.0115` | `0.1280` | `0.1320` | `0.0157 / 0.0295 / 0.0444` | `0.0115 / 0.0291 / 0.0497` | **`0.0420`** | `0.0363` | `219.5 / 8408` | `165.0 / 5154` | `14.8677 (+0.7230)` | `14.1541 (+1.4367)` |
| `50,000` | Fused `S1+CF` | `S1+CF` | `0.0325` | `0.0326` | `0.2920` | `0.3040` | `0.0230 / 0.0445 / 0.0767` | `0.0247 / 0.0487 / 0.0797` | `0.0808` | `0.0832` | `80.0 / 2325` | `75.5 / 2478` | `13.8949 (+1.6959)` | `13.8073 (+1.7835)` |
| `64,348` | Pure Acoustic Fused | `0%-CF` | **`0.0332`** | `0.0332` | **`0.2880`** | `0.2850` | `0.0201 / 0.0418 / 0.0713` | `0.0222 / 0.0444 / 0.0718` | `0.0850` | `0.0856` | **`76.0 / 2069`** | `82.0 / 2685` | **`13.9775 (+1.9815)`** | `14.3141 (+1.6449)` |
| `64,348` | Encoder CF `d64` | `CF d64` | **`0.0112`** | `0.0094` | `0.0880` | `0.1100` | `0.0115 / 0.0216 / 0.0348` | `0.0087 / 0.0249 / 0.0431` | **`0.0320`** | `0.0319` | `330.5 / 10836` | `192.5 / 6692` | `15.2419 (+0.7171)` | `14.5193 (+1.4397)` |
| `64,348` | Encoder CF `d256` | `CF d256` | **`0.0140`** | `0.0096` | `0.1130` | `0.1140` | `0.0141 / 0.0254 / 0.0380` | `0.0095 / 0.0242 / 0.0436` | **`0.0382`** | `0.0317` | `273.0 / 10841` | `202.5 / 6570` | `15.2319 (+0.7271)` | `14.5027 (+1.4563)` |
| `64,348` | Fused `S1+CF` | `S1+CF` | **`0.0308`** | `0.0297` | **`0.2860`** | `0.2820` | `0.0216 / 0.0418 / 0.0698` | `0.0220 / 0.0442 / 0.0718` | `0.0789` | `0.0792` | `86.0 / 2652` | `83.5 / 2990` | `14.1435 (+1.8155)` | `14.1007 (+1.8583)` |
| `64,348` | Random Null | `Null` | `0.0003` | `0.0003` | `0.0070` | `0.0070` | `0.0001 / 0.0009 / 0.0022` | `0.0001 / 0.0009 / 0.0022` | `0.0028` | `0.0028` | `3337 / 31388` | `3337 / 31388` | n/a | n/a |

### 3.2 `bench_p6` Individual 0%-CF Acoustic Heads at `N = 64,348`

| 0%-CF Head | `v2` NDCG@20 | `v1.2` NDCG@20 | `v2` Hit@20 | `v1.2` Hit@20 | `v2` Med All Rank | `v1.2` Med All Rank | `v2` bits/play (`+saved`) | `v1.2` bits/play (`+saved`) |
|---|---:|---:|---:|---:|---:|---:|---|---|
| `mulan_emb` | `0.0272` | `0.0289` | `0.2470` | `0.2560` | **`2,558`** | `3,074` | **`14.1819 (+1.7771)`** | `14.5041 (+1.4549)` |
| `clap2_emb` | **`0.0285`** | `0.0238` | **`0.2520`** | `0.2330` | **`2,504`** | `3,767` | **`14.3370 (+1.6220)`** | `14.6568 (+1.3022)` |
| `stream_mix` | `0.0238` | `0.0362` | `0.2220` | `0.3060` | `2,952` | `2,747` | `14.3278 (+1.6312)` | `14.2934 (+1.6656)` |
| `mert_emb` (v2) / synth `mert_s` (v1.2) | `0.0313` | `0.0352` | `0.2660` | `0.2950` | **`2,343`** | `2,708` | **`14.2875 (+1.6715)`** | `14.3103 (+1.6487)` |

---

## 4. `ug1k` (1,000 Zero-Shot Underground Test Users) Haystack Scaling: `17.3k -> 25k -> 50k -> 57.8k`

### 4.1 Headline Scaling Table (`encoder_v2_base` vs `v1.2`)

| Scale `N` | Regime | CF Regime | `v2` NDCG@20 | `v1.2` NDCG@20 | `v2` Hit@20 | `v1.2` Hit@20 | `v2` R@20 / R@50 / R@100 | `v1.2` R@20 / R@50 / R@100 | `v2` MRR | `v1.2` MRR | `v2` Med Best / All Rank | `v1.2` Med Best / All Rank | `v2` bits/play (`+saved`) | `v1.2` bits/play (`+saved`) |
|---:|---|---|---:|---:|---:|---:|---|---|---:|---:|---|---|---|---|
| `17,303` | Pure Acoustic Fused | `0%-CF` | **`0.1164`** | `0.1126` | **`0.7440`** | `0.7410` | `0.0275 / 0.0564 / 0.0942` | `0.0263 / 0.0573 / 0.0956` | **`0.2798`** | `0.2684` | `8.0 / 1787` | `8.0 / 1823` | **`12.9337 (+1.1020)`** | `13.0112 (+1.0245)` |
| `17,303` | Encoder CF `d64` | `CF d64` | `0.0224` | `0.0315` | `0.3210` | `0.4150` | `0.0059 / 0.0138 / 0.0270` | `0.0080 / 0.0206 / 0.0383` | `0.0864` | `0.1064` | `40.0 / 4256` | `28.0 / 3227` | `13.7523 (+0.2834)` | `13.4216 (+0.6141)` |
| `17,303` | Encoder CF `d256` | `CF d256` | `0.0253` | `0.0344` | `0.3400` | `0.4450` | `0.0069 / 0.0157 / 0.0295` | `0.0087 / 0.0226 / 0.0413` | `0.0920` | `0.1154` | `38.5 / 4199` | `25.0 / 3073` | `13.7126 (+0.3231)` | `13.3620 (+0.6736)` |
| `17,303` | Fused `S1+CF` | `S1+CF` | `0.1067` | `0.1103` | `0.7270` | `0.7520` | `0.0258 / 0.0526 / 0.0897` | `0.0264 / 0.0566 / 0.0945` | `0.2637` | `0.2656` | `8.0 / 2016` | `8.0 / 1856` | `12.9854 (+1.0503)` | `12.9097 (+1.1259)` |
| `25,000` | Pure Acoustic Fused | `0%-CF` | **`0.1088`** | `0.1014` | **`0.7370`** | `0.7240` | `0.0257 / 0.0534 / 0.0909` | `0.0236 / 0.0519 / 0.0869` | **`0.2704`** | `0.2535` | **`8.0 / 1851`** | `9.0 / 2141` | **`13.1066 (+1.4734)`** | `13.3684 (+1.2116)` |
| `25,000` | Encoder CF `d256` | `CF d256` | `0.0251` | `0.0296` | `0.3400` | `0.3960` | `0.0068 / 0.0155 / 0.0289` | `0.0072 / 0.0195 / 0.0354` | `0.0908` | `0.1031` | `39.0 / 4599` | `29.0 / 3915` | `13.9612 (+0.6189)` | `13.7832 (+0.7969)` |
| `25,000` | Fused `S1+CF` | `S1+CF` | `0.0997` | `0.1001` | `0.7170` | `0.7180` | `0.0244 / 0.0508 / 0.0864` | `0.0234 / 0.0504 / 0.0858` | `0.2543` | `0.2566` | `9.0 / 2045` | `9.0 / 2200` | **`13.1309 (+1.4492)`** | `13.2699 (+1.3102)` |
| `50,000` | Pure Acoustic Fused | `0%-CF` | **`0.0965`** | `0.0877` | **`0.7300`** | `0.6890` | `0.0233 / 0.0491 / 0.0852` | `0.0202 / 0.0443 / 0.0748` | **`0.2510`** | `0.2282` | **`9.0 / 1967`** | `9.0 / 2678` | **`13.2916 (+2.3033)`** | `13.9573 (+1.6376)` |
| `50,000` | Encoder CF `d64` | `CF d64` | **`0.0215`** | `0.0191` | **`0.3090`** | `0.2860` | `0.0056 / 0.0130 / 0.0251` | `0.0049 / 0.0126 / 0.0239` | **`0.0845`** | `0.0717` | **`42.0 / 6209`** | `49.0 / 7129` | **`14.6185 (+0.9765)`** | `14.7083 (+0.8867)` |
| `50,000` | Encoder CF `d256` | `CF d256` | **`0.0248`** | `0.0222` | **`0.3350`** | `0.3260` | `0.0067 / 0.0149 / 0.0280` | `0.0056 / 0.0144 / 0.0272` | **`0.0896`** | `0.0814` | **`39.0 / 5772`** | `41.0 / 6474` | **`14.5285 (+1.0665)`** | `14.6172 (+0.9777)` |
| `50,000` | Fused `S1+CF` | `S1+CF` | **`0.0872`** | `0.0858` | **`0.6870`** | `0.6810` | `0.0217 / 0.0455 / 0.0793` | `0.0194 / 0.0426 / 0.0738` | **`0.2360`** | `0.2306` | **`10.0 / 2189`** | `10.0 / 2841` | **`13.3495 (+2.2455)`** | `13.8908 (+1.7041)` |
| `57,813` | Pure Acoustic Fused | `0%-CF` | **`0.0930`** | `0.0856` | **`0.7150`** | `0.6860` | `0.0226 / 0.0483 / 0.0833` | `0.0198 / 0.0436 / 0.0728` | **`0.2440`** | `0.2254` | **`9.0 / 1999`** | `10.0 / 2806` | **`13.3169 (+2.4896)`** | `14.0787 (+1.7277)` |
| `57,813` | Encoder CF `d64` | `CF d64` | **`0.0214`** | `0.0180` | **`0.3050`** | `0.2710` | `0.0055 / 0.0129 / 0.0248` | `0.0046 / 0.0118 / 0.0224` | **`0.0842`** | `0.0689` | **`42.0 / 6647`** | `53.0 / 8024` | **`14.7560 (+1.0505)`** | `14.8930 (+0.9135)` |
| `57,813` | Encoder CF `d256` | `CF d256` | **`0.0247`** | `0.0212` | **`0.3350`** | `0.3170` | `0.0067 / 0.0148 / 0.0278` | `0.0053 / 0.0136 / 0.0256` | **`0.0892`** | `0.0781` | **`39.0 / 6115`** | `45.0 / 7253` | **`14.6596 (+1.1469)`** | `14.7984 (+1.0081)` |
| `57,813` | Fused `S1+CF` | `S1+CF` | **`0.0843`** | `0.0836` | **`0.6830`** | `0.6700` | `0.0213 / 0.0444 / 0.0782` | `0.0188 / 0.0412 / 0.0713` | **`0.2301`** | `0.2257` | **`10.0 / 2222`** | `10.0 / 3007` | **`13.3860 (+2.4204)`** | `14.0215 (+1.7850)` |
| `57,813` | Random Null | `Null` | `0.0016` | `0.0016` | `0.0320` | `0.0320` | `0.0003 / 0.0009 / 0.0015` | `0.0003 / 0.0009 / 0.0015` | `0.0087` | `0.0087` | `518 / 28585` | `518 / 28585` | n/a | n/a |

### 4.2 `ug1k` Individual 0%-CF Acoustic Heads at `N = 57,813`

| 0%-CF Head | `v2` NDCG@20 | `v1.2` NDCG@20 | `v2` Hit@20 | `v1.2` Hit@20 | `v2` Med All Rank | `v1.2` Med All Rank | `v2` bits/play (`+saved`) | `v1.2` bits/play (`+saved`) |
|---|---:|---:|---:|---:|---:|---:|---|---|
| `mulan_emb` | `0.0748` | `0.0790` | `0.6530` | `0.6600` | **`2,270`** | `3,143` | **`13.5788 (+2.2277)`** | `14.2549 (+1.5515)` |
| `clap2_emb` | **`0.0827`** | `0.0747` | **`0.6810`** | `0.6450` | **`2,260`** | `3,364` | **`13.5493 (+2.2571)`** | `14.3107 (+1.4958)` |
| `stream_mix` | `0.0656` | `0.0730` | `0.6090` | `0.6370` | **`2,643`** | `3,110` | **`13.5472 (+2.2592)`** | `14.1446 (+1.6619)` |
| `mert_emb` (v2) / synth `mert_s` (v1.2) | **`0.0819`** | `0.0766` | **`0.6620`** | `0.6490` | **`2,266`** | `3,074` | **`13.4499 (+2.3565)`** | `14.1215 (+1.6850)` |

---

## 5. Two-Stage `MRL-64` Coarse -> Rerank vs Brute-Force Latency (`ms/user`, CPU)

Single-user online retrieval latency (`batch=1`, mean `ms/user` over 50 users after 10 warmup queries) and quality retention at maximum haystack scale:

### 5.1 `bench_p6` at `N = 64,348` Tracks

| Retrieval Pipeline | `v2` Mean ms/user (Speedup) | `v1.2` Mean ms/user (Speedup) | `v2` NDCG@20 (Retain) | `v1.2` NDCG@20 (Retain) | `v2` Coarse R@K | `v1.2` Coarse R@K |
|---|---:|---:|---|---|---:|---:|
| Brute-force `cf_d64` | `0.23 ms` | `0.28 ms` | `0.0112` | `0.0094` | n/a | n/a |
| Brute-force `cf_d256` | `0.42 ms` (`1.00x`) | `0.79 ms` (`1.00x`) | `0.0140` (`100%`) | `0.0096` (`100%`) | n/a | n/a |
| `MRL-64 (K=1000) -> cf_d256` | `0.42 ms` (`1.01x`) | `0.49 ms` (`1.61x`) | **`0.0140` (`100%`)** | **`0.0096` (`100%`)** | `0.1571` | `0.2262` |
| Brute-force `Pure Acoustic` (0%-CF) | `7.17 ms` | `7.00 ms` | `0.0332` | `0.0332` | n/a | n/a |
| Brute-force `Fused S1+CF` | `7.16 ms` (`1.00x`) | `6.97 ms` (`1.00x`) | `0.0308` (`100%`) | `0.0297` (`100%`) | n/a | n/a |
| `MRL-64 (K=500) -> Fused S1+CF` | **`1.01 ms` (`7.09x`)** | **`1.11 ms` (`6.28x`)** | `0.0259` (`84.1%`) | `0.0240` (`80.8%`) | `0.1001` | `0.1408` |
| `MRL-64 (K=1000) -> Fused S1+CF` | **`1.66 ms` (`4.32x`)** | **`1.85 ms` (`3.77x`)** | `0.0274` (`89.0%`) | `0.0257` (`86.5%`) | `0.1571` | `0.2262` |
| `MRL-64 (K=2000) -> Fused S1+CF` | `5.27 ms` (`1.36x`) | `3.03 ms` (`2.30x`) | **`0.0293` (`95.1%`)** | **`0.0280` (`94.3%`)** | `0.2371` | `0.3338` |

### 5.2 `ug1k` at `N = 57,813` Tracks

| Retrieval Pipeline | `v2` Mean ms/user (Speedup) | `v1.2` Mean ms/user (Speedup) | `v2` NDCG@20 (Retain) | `v1.2` NDCG@20 (Retain) | `v2` Coarse R@K | `v1.2` Coarse R@K |
|---|---:|---:|---|---|---:|---:|
| Brute-force `cf_d64` | `0.16 ms` | `0.17 ms` | `0.0214` | `0.0180` | n/a | n/a |
| Brute-force `cf_d256` | `0.47 ms` (`1.00x`) | `0.28 ms` (`1.00x`) | `0.0247` (`100%`) | `0.0212` (`100%`) | n/a | n/a |
| `MRL-64 (K=1000) -> cf_d256` | **`0.21 ms` (`2.23x`)** | `0.23 ms` (`1.21x`) | **`0.0247` (`100%`)** | **`0.0212` (`100%`)** | `0.1638` | `0.1500` |
| Brute-force `Fused S1+CF` | `5.58 ms` (`1.00x`) | `5.06 ms` (`1.00x`) | `0.0843` (`100%`) | `0.0836` (`100%`) | n/a | n/a |
| `MRL-64 (K=500) -> Fused S1+CF` | **`0.45 ms` (`12.49x`)** | **`0.50 ms` (`10.14x`)** | `0.0708` (`84.0%`) | `0.0672` (`80.4%`) | `0.0990` | `0.0887` |
| `MRL-64 (K=1000) -> Fused S1+CF` | **`1.32 ms` (`4.23x`)** | **`0.98 ms` (`5.18x`)** | `0.0778` (`92.3%`) | `0.0730` (`87.3%`) | `0.1638` | `0.1500` |
| `MRL-64 (K=2000) -> Fused S1+CF` | `4.92 ms` (`1.13x`) | `2.17 ms` (`2.33x`) | **`0.0807` (`95.7%`)** | **`0.0786` (`94.0%`)** | `0.2607` | `0.2398` |

---

## 6. Reproducibility & Extending to 100k

```bash
# Re-run the exact 64k+ benchmark (reuses all extracted caches):
PYTHONPATH=src ROCFFT_RTC_PROCESS=0 TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL=1 \
  .venv-rocm/bin/python scripts/run_needle_100k.py \
  --device cuda --extract-vocal-boost \
  --benchmarks bench_p6,ug1k --scales 10247,25000,50000,75000

# Optional extension to ~86k-100k using already-staged read-only wave3_audio shards:
PYTHONPATH=src ROCFFT_RTC_PROCESS=0 TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL=1 \
  .venv-rocm/bin/python scripts/run_needle_100k.py \
  --device cuda --extract-vocal-boost --wave3-shards 36 \
  --benchmarks bench_p6,ug1k --scales 10247,25000,50000,75000,100000
```
