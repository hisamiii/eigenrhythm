# eigenrhythm-encoder-v1 (phase 7 foundation audio encoder)

`src/eigenrhythm/encoder_v1/` implements a standalone, genre-agnostic, two-tier foundation audio encoder that replaces the heavy multi-model teacher stack (`HTDemucs` 4-stem separation + `OMAR-RQ` x 5 streams + `MuQ-MuLan`) with a **single forward pass** and **zero `HTDemucs` at inference**.

---

## 1. two-tier standalone architecture

both tiers share the exact same stereo acoustic front-end, RoPE Macaron Conformer architecture, and 5 factorized output heads (`src/eigenrhythm/encoder_v1/model.py`):

| tier | target deployment | `d_model` | layers | heads | `ffn_dim` | serving params | stage-1 teacher heads | total train params |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| **`base`** | desktop / laptop CPU, GPU, NPU, ONNX | 768 | 12 | 12 | 1536 | **114,928,100 (114.93M)** | 2,124,288 (2.12M) | 117,052,388 (117.05M) |
| **`nano`** | phone / ultra-fast local ONNX INT8 | 320 | 10 | 5 | 640 | **17,965,524 (17.97M)** | 2,124,288 (2.12M) | 20,089,812 (20.09M) |

parameter breakdown:
- **`base` serving (114.93M)**: frontend + conv stem `1.94M`, 12-layer RoPE Conformer backbone `106.55M`, 5 factorized serving heads `6.44M`.
- **`nano` serving (17.97M)**: frontend + conv stem `0.72M`, 10-layer RoPE Conformer backbone `15.49M`, 5 factorized serving heads `1.76M`.
- stage-1 teacher adaptor heads (`TeacherDistillProjector`: compact 256-d -> OMAR-RQ 3-depth-group 1024-d, plus 64-d `svd_head`) follow the `AM-RADIO` pattern and are omitted from serving / ONNX graphs.

### stereo + multi-resolution acoustic front-end (`frontend.py`)
accepts stereo `(B, 2, T)` or mono `(B, T)` / `(B, 1, T)` 24 kHz audio (`15 s = 360,000` samples; mono is broadcast to `(x, x)` so `mid = x, side = 0` with exact mono invariance):
1. **Mid log-Mel** (`96` bins, `n_fft=1024`, `hop=250` -> 96 Hz / 1,440 frames): core timbre, vocals, transients.
2. **Side log-Mel** (`48` bins, `n_fft=1024`, `hop=250`): stereo width, panning, spatial reverb.
3. **CQT-like log-frequency harmonic bank** (`84` semitone bins, C1 32.7 Hz to B7 3,951 Hz, `n_fft=2048`, `hop=250`): pitch-equivariant harmony, chords, basslines.
4. **Multi-scale frame energy & crest descriptors** (`12` channels): short/100ms/500ms log-RMS, peak-to-RMS crest factor (mastering punch), short-minus-long transient jump, 4 frequency-band log energies (sub/bass/mid/air), log-Mel onset spectral flux, stereo width ratio, and L/R balance.

total front-end channels: `240` at 96 Hz (`1,440` frames per 15s chunk), subsampled 6x via a 2-stage strided `ConvSubsamplingStem` (stride 2 + stride 3) to `240` Conformer tokens at 16 Hz (`62.5 ms/token`, exact `6 x 40` partition for `K=6` temporal sub-tokens).

### order-aware RoPE Conformer backbone
- Macaron half-step FFNs + real-valued Rotary Positional Embeddings (`RoPE`, zero complex ops for clean ONNX FP32/FP16/INT8 export) + depthwise-separable ConvModule (`kernel_size=15`, LayerNorm, zero BatchNorm).

### single-pass factorized heads (zero `HTDemucs` at inference)
1. **5-stream disentangled temporal embeddings** (`stream_compact`: `(B, 5, K=6, 256)`, L2-normalized): streams in canonical order `("mix", "drums", "bass", "other", "vocals")`, extracted via learned stream queries attending over the `40` Conformer frames inside each of the `K=6` temporal windows. During Stage 1, `TeacherDistillProjector` maps `stream_compact` -> `(B, 5, K=6, G=3, 1024)` and `(B, 5, K=6, 1024)`.
2. **Per-stem, per-token RMS activity gate head** (`stem_active`: `(B, K=6, 4)` in `[0, 1]`): trained via BCE + MSE against `HTDemucs` ground-truth stem energy gates so instrumental tracks output `vocal_activity ~= 0` with zero stem separation.
3. **`MuQ-MuLan` music-text alignment head** (`mulan_emb`: `(B, 512)`, L2-normalized): preserves offline zero-shot text vibe search (`eigenrhythm find --vibe`).
4. **Global CF taste-aligned track head** (`cf_emb`: `(B, 256)`, L2-normalized): Stage 2 `ListenBrainz` `SigLIP` target for ultra-fast coarse retrieval over 1M+ tracks (`256 MB` int8 for 1M tracks).
5. **Intra-track structural & dynamicity heads**:
   - `dynamics_16`: `(B, 16)` matching `encoders_v2.compute_chunk_dynamics` for drop-in `SignedMaxSimMember` & `--no-vocals` compatibility.
   - `trajectory`: `(B, 6)` universal structural scalars: `bar_switchup`, `section_evolution`, `peak_drop_jump`, `stem_breathing`, `crest_punch`, `stereo_width`.

---

## 2. two-stage training & distillation pipeline

### stage 1: `AM-RADIO`-style multi-teacher distillation (`distill.py`, `augs.py`)
- **Objective (`AMRadioMultiTeacherLoss`)**: joint `0.7 * cosine + 0.3 * smooth_l1` across full-mix `OMAR-RQ` (`K=6 x G=3 x 1024`), 4-stem `OMAR-RQ` (strictly masked by ground-truth `stem_active` so silent stems never corrupt stem heads), `MuQ-MuLan` (`512-d`), stem RMS activity gates (`0.65 * BCE + 0.35 * MSE`), 16-d dynamics + 6-d trajectory (`Smooth-L1`), and compact 256-d pairwise relational affinity preservation.
- **Balanced weighting**: learned homoscedastic uncertainty weighting (`exp(-log_var) * L + 0.5 * (log_var - lo)`) prevents any single teacher from dominating gradients.
- **Domain-invariance audio augmentations (`augs.py`)**: pure-PyTorch randomized lossy codec/bitrate simulation (64k-192k spectral lowpass + psychoacoustic STFT quantization + joint-stereo HF side attenuation), +/-6 dB loudness jitter with smooth soft limiter, +/-4 dB EQ tilt, stereo-width jitter / mono fold-down, and random 15s crop / time shift. Eliminates preview-vs-lossless domain leakage.

### stage 2: global `ListenBrainz` `SigLIP` taste alignment (`distill.py`)
- **Objective (`Stage2SigLIPTasteLoss`)**: graded pairwise `SigLIP` loss (`arXiv:2303.15343`) over global `ListenBrainz` `similar-recordings` / `similar-artists` + `MusicBrainz` catalog edges, masking same-artist off-diagonal pairs.
- **Optional spectral PureSVD / ELSA macro-anchor** (`cf_svd`: 64-d cosine alignment).
- **Stage 1 acoustic anchor regularization**: anchors `stream_compact`, `mulan_emb`, `stem_active`, and `dynamics_16` to a frozen Stage 1 checkpoint so end-to-end CF fine-tuning closes the MIR-to-RecSys gap without degrading timbre, vocal gating, or stem disentanglement.

### zero-gate open CC datasets & resumable colab runner (`datasets.py`, `train_colab.py`)
- **`FMALargeDataset` / `build_fma_manifest`**: zero-gate loader for `FMA-large` (106k CC tracks; supports official 3-header `fma_metadata/tracks.csv` or direct directory scan).
- **`MTGJamendoDataset` / `build_mtg_jamendo_manifest`**: zero-gate loader for `MTG-Jamendo` (55k full CC tracks; parses `autotagging.tsv` while ignoring genre tags to stay 100% genre-agnostic).
- **`EmbeddingsV2TeacherDataset`**: streams paired audio + precomputed `data/embeddings_v2/` memmaps + `MuQ-MuLan` for immediate Stage 1 distillation on existing teacher caches.
- **`ShardedTarDistillDataset`**: sequential `.tar` shard streamer for high-throughput Colab A100/H100 training.
- **`train_colab.py`**: resumable Colab A100/H100/G4 driver with finite-checkpoint verification and strict named-session cleanup (`stop_named_colab_session(cfg, session)` in `finally:`; never `--all`, never touches unnamed `[?]` or foreign sessions).

---

## 3. drop-in `Signed MaxSim` & `find` CLI compatibility (`compat.py`)

- `to_signed_maxsim_inputs(...)` & `make_signed_maxsim_for_encoder_v1(...)` adapt compact 256-d 5-stream outputs directly into `SignedMaxSimMember` (`omar_dim=256, n_groups=1, temporal_k=6, use_stems=True, cf_dim=256`).
- `EncoderV1Store` stores symmetric per-vector INT8 codes + fp16 scales on disk (`>0.999` cosine fidelity) and implements the exact `EmbeddingStore` / `get_v2_arrays` interface consumed by `eigenrhythm.find.find_tracks` (`--drums-like`, `--melody-like`, `--vocals-like`, `--no-vocals`, `--vibe`).

---

## 4. real local CPU benchmarks & storage math (`flowz13`)

measured locally under `nice -n 10` on **AMD Ryzen AI MAX+ 395** (16 physical cores / 32 threads, `onnxruntime==1.32.0`, `CPUExecutionProvider`, `intra_op_num_threads=16`, `opset=18`, 2 warmup + 5 timed runs):

### ONNX file sizes, parity vs PyTorch, and CPU latency

| tier | precision | ONNX size (MB) | min cosine vs PyTorch (all 6 heads) | 15s stereo chunk median (ms) | 3x15s track batched median (ms) | chunk RTF | track RTF |
|---|---|---:|---:|---:|---:|---:|---:|
| **`nano`** (17.97M) | FP32 | 70.75 | 1.000000 | **99.93** | **289.89** | 150.1x | 155.2x |
| **`nano`** (17.97M) | FP16 (weights) | 36.24 | 1.000000 | - | - | - | - |
| **`nano`** (17.97M) | INT8 (dynamic) | **21.26** | **0.999721** | **115.17** | **306.28** | 130.2x | 146.9x |
| **`base`** (114.93M) | FP32 | 440.56 | 1.000000 | **134.88** | **371.73** | 111.2x | 121.1x |
| **`base`** (114.93M) | FP16 (weights) | 221.27 | 1.000000 | - | - | - | - |
| **`base`** (114.93M) | INT8 (dynamic) | **117.89** | **0.999664** | **160.67** | **340.21** | 93.4x | **132.3x** |

notes on measured latency:
- both `nano` and `base` exceed the `>0.999` FP32 and `>0.99` INT8 parity bars by a wide margin (`0.9997`+ min cosine across all 6 output tensors even after dynamic INT8 quantization).
- for full 3x15s tracks, **`base` INT8 runs in 340.21 ms/track (132.3x realtime)** (~10x faster than the legacy ~3.5 s/track CPU OMAR-RQ + MuLan pipeline, while additionally outputting 4-stem disentanglement, stem gates, CF taste vector, and dynamics with zero `HTDemucs`).
- on single 15s chunks, STFT front-end DFT ops account for ~70 ms of fixed overhead; batching 3 chunks amortizes front-end + VNNI INT8 matmul overhead cleanly (`base` INT8 `340.21 ms` beats `base` FP32 `371.73 ms`).

### exact compact INT8 disk footprint (100,000 tracks)

| index layout | 5-stream INT8 tensor / track | total bytes / track (all heads + scales) | 100k tracks total | vs `embeddings_v2` fp16 (17.46 GiB / 100k) |
|---|---:|---:|---:|---:|
| **`track_compact`** (`S=1, K=6`, 2 tokens/section) | **7,680 B (7.50 KiB)** | **8,580 B (8.38 KiB)** | **818.25 MiB (0.799 GiB)** | **21.85x smaller** |
| **`section_full`** (`S=3, K=6`, all 3x6 tokens) | 23,040 B (22.50 KiB) | 25,224 B (24.63 KiB) | 2,405.55 MiB (2.349 GiB) | **7.43x smaller** |

breakdown for `track_compact` (`8,580 B/track`):
- `stream_q`: `5 * 6 * 256 * 1 B = 7,680 B` (`7.50 KiB`)
- `stream_scale`: `5 * 6 * 2 B = 60 B`
- `stem_active_q`: `6 * 4 * 1 B = 24 B`
- `mulan_q + scale`: `512 + 2 = 514 B`
- `cf_q + scale`: `256 + 2 = 258 B`
- `dynamics_16 + trajectory_6` (fp16): `(16 + 6) * 2 = 44 B`

---

## 5. usage

```bash
# export & benchmark both tiers locally (strictly CPU, zero Colab usage)
nice -n 10 uv run python -m eigenrhythm.encoder_v1.export_onnx --tiers nano base --out-dir /tmp/enc_v1_onnx

# run full unit test suite
nice -n 10 uv run pytest tests/test_encoder_v1.py
```
