# Implementation Plan: Sub-Label AI v3 (Rekomendasi PM) di Notebook Standalone Baru

## Overview

Proyek ini membangun notebook standalone baru (`Senpro/siglip_sublabel_v3_colab.ipynb`) untuk mengganti taksonomi sub-label lama (`v2`) dengan taksonomi **`v3` final (13 sub-label di 3 kategori, masing-masing dilengkapi safe zone resmi + abstention threshold)** sesuai rekomendasi PM di [PilahYuk Rekomendasi Sub-label AI.md](file:///d:/UGM/Semester%205/Senpro/Project/Senpro/Rekomendasi%20PM/PilahYuk%20Rekomendasi%20Sub-label%20AI.md) dan keputusan desain yang sudah dikunci bersama user. Seluruh arsitektur head, loss function, regularisasi, dan training/evaluation loop dipertahankan **100% identik** dengan [siglip_embedding_probe_colab(updated loss function etc).ipynb](file:///d:/UGM/Semester%205/Senpro/Project/Senpro/siglip_embedding_probe_colab(updated%20loss%20function%20etc).ipynb), sementara seluruh output disimpan ke **folder baru di Google Drive** tanpa menimpa artefak `v2` maupun model 3-kelas. Penyalinan model terpilih ke `Senpro/siglip_api/artifacts/` dijadwalkan di akhir **hanya setelah train & test matang dan mendapat konfirmasi user**.

## Architecture Decisions (Locked via `/grill-me`)

### 1. Taksonomi Final `v3` (13 Sub-Label — Langsung Dikunci, Tanpa Fase Audit Awal)

| Kategori | Sub-Label `v3` (Final) | Safe Zone | Perubahan dari `v2` |
|---|---|---|---|
| **Recylable (5)** | `Tekstil`, `Kertas_Karton`, `Plastik_Kemasan`, `Kaca_Logam`, `Anorganik_Lainnya` | `Anorganik_Lainnya` | Hapus `Plastik_Campuran` (pola diserap `Plastik_Kemasan`); hapus `Minyak_Jelantah` dari model (aturan manual/fitur terpisah); tambah `Kaca_Logam`; pertahankan `Anorganik_Lainnya` sebagai safe zone (JANGAN di-merge ke `Plastik_Kemasan`). |
| **Organik (3)** | `Limbah_Biologis`, `Sisa_Makanan`, `Residu_Organik` | `Residu_Organik` | Hapus `Sampah_Kebun` & gabung langsung ke `Sisa_Makanan`; tambah `Residu_Organik` sebagai safe zone resmi (menampung 819 gambar organik `lainnya` + residu organik). |
| **B3 (5)** | `Baterai`, `Medis_Farmasi`, `Aerosol`, `Elektronik`, `B3_Lainnya` | `B3_Lainnya` | Hapus `B3_Rumah_Tangga` (0 data); pecah `Aerosol_Elektronik` menjadi `Aerosol` dan `Elektronik`; tambah `B3_Lainnya` sebagai safe zone resmi B3. |

### 2. Mekanisme Safe Zone Hybrid (Anti Prediksi Paksa Probabilitas Rendah)
- **Dua lapis perlindungan** agar aplikasi tidak memaksa masuk ke sub-label spesifik saat probabilitas rendah (mis. ~0.20):
  1. **Kelas eksplisit safe zone di taksonomi & Sub_Head**: `Anorganik_Lainnya` (Recylable), `Residu_Organik` (Organik), `B3_Lainnya` (B3). Apabila suatu safe zone punya sampel terverifikasi `< MIN_TRAIN_SUBHEAD` (mis. `B3_Lainnya` pada awal run), kebijakan `kelas_kecil` tetap menjaga training sehat sementara lapis #2 tetap aktif saat inferensi.
  2. **Confidence/Margin Abstention Threshold (dikalibrasi murni di VAL)**: Pada evaluasi/inferensi (`S6c`, `S6d`, `S6e`), jika `max_prob < tau_conf[kat]` atau `margin < tau_margin[kat]` (nilai threshold dikalibrasi khusus di VAL tanpa menyentuh test, disimpan ke `sub_abstention_thresholds_<SUB_RUN_NAME>.json`), prediksi otomatis diarahkan ke safe zone kategorinya (`SAFE_ZONE_BY_KAT = {'Recylable': 'Anorganik_Lainnya', 'Organik': 'Residu_Organik', 'B3': 'B3_Lainnya'}`).
- **Pemisahan Token Internal vs Safe Zone Resmi**: Token internal `'lainnya'` tetap khusus untuk *belum terlabeli* pada tahap S3/S4 agar mekanisme `validate_taxonomy`, `sl_rebuild_verified`, `sl_train_rows`, dan `sv_s5` bekerja tanpa konflik, sedangkan kelas safe zone resmi (`Anorganik_Lainnya`, `Residu_Organik`, `B3_Lainnya`) merupakan sub-label sah penuh yang dapat dilatih dan dievaluasi.

### 3. Perbaikan `Baterai` (B3 — Prioritas Keselamatan)
- Pola `^(battery|baterai)` tetap dipertahankan sebagai `sumber='gold'` di `S0a`.
- Pipeline `S1c`/`S1d` menyertakan deteksi/laporan file `battery*` bermasalah (termasuk 6 file yang sebelumnya gagal spot-check di v2 + cluster `B3_c0`) agar user dapat melakukan spot-check ulang & membersihkan/relabel file `battery*` yang salah melalui audit/spot-check hingga precision `Baterai` ≥ `0.95` (lolos `GOLD_MIN_PRECISION`).

### 4. Bootstrap Read-Only dari `sublabel_v2/audit_log.csv`
- Sediakan fungsi opsional `run_s4_bootstrap_from_v2()` (100% **read-only** terhadap `sublabel_v2/`, idempoten, menulis ke `sublabel_v3/audit_log.csv` dengan `tahap='bootstrap_v2'`).
- **Hanya** memigrasikan keputusan manusia terverifikasi untuk kelas yang definisinya tetap:
  - `Tekstil` → `Tekstil`
  - `Kertas_Karton` → `Kertas_Karton`
  - `Plastik_Kemasan` → `Plastik_Kemasan`
  - `Limbah_Biologis` → `Limbah_Biologis`
  - `Medis_Farmasi` → `Medis_Farmasi`
  - `Sisa_Makanan` → `Sisa_Makanan` dan `Sampah_Kebun` → `Sisa_Makanan`
- **Dikecualikan total (wajib verifikasi ulang penuh):** `Anorganik_Lainnya`, `Kaca_Logam`, `Residu_Organik`, `Baterai`, `Aerosol`, `Elektronik`, `B3_Lainnya`, `Minyak_Jelantah`, `Plastik_Campuran`, `B3_Rumah_Tangga`, serta seluruh baris `tahap='llm_label'` v2.

### 5. Notebook Standalone Baru & Isolasi Path Google Drive (Zero Overwrite)
- **File baru:** `Senpro/siglip_sublabel_v3_colab.ipynb` (file lama `siglip_embedding_probe_colab(updated loss function etc).ipynb` tidak diubah).
- **Struktur ramping khusus sub-label v3:**
  - Mount Drive, Config Path Baru + Pre-flight Anti-Overwrite Check, Cek GPU & Dependency (`pillow>=10,<12`), Import & Reproducibility.
  - Read-only loader: Manifest (`train/val/test.csv`), Embedding `.npz` (`siglip-so400m-patch14-384_naug_2_2_5_v3clean`), dan **5-seed Main Head 3-kelas** (`head_runs/mlp_head_v3clean_ce_ls_mixup/best_head_*__mlp2*.pt`) untuk mengisi probabilitas routing `hier_e2e` & `recall_base` B3 tanpa melatih ulang head 3-kelas.
  - Tidak ada sel redundan Tahap 1 ekstraksi embedding maupun Cell 12b–21 eksperimen 3-kelas.
- **Path baru di Google Drive (otomatis dibuat sebagai folder baru):**
  - `TAXONOMY_VERSION = 'v3'`
  - `SL_DIR = /content/drive/MyDrive/Senpro/preprocessing_output/sublabel_v3`
  - `SUB_RUN_NAME = 'sublabel_head_v3_v3clean_r1_macrof1'`
  - `SUB_HEAD_DIR = /content/drive/MyDrive/Senpro/head_runs/sublabel_head_v3_v3clean_r1_macrof1`
- **Hardened `sl_guard_write(path)`:** hanya mengizinkan tulis di bawah `SL_DIR` (`sublabel_v3`) atau `SUB_HEAD_DIR` (`sublabel_head_v3_*`), serta memblokir keras `DATASET_DIR`, `ARCHIVE_DIR`, `sublabel_v2`, `sublabel_head_v2_*`, dan `head_runs/mlp_head_*`.

### 6. Paritas 100% Arsitektur Head, Loss Function & Training Loop
- **Arsitektur (`build_head`)**: `('linear', 'mlp', 'mlp_norm', 'mlp2', 'resmlp')` dengan `RMSNorm`, `ResBlock`, `ResMLPHead`, `HEAD_ACT='gelu'`, `DROPOUT_RATE=0.3`, inisialisasi `xavier_uniform_` + zero bias.
- **Loss & Pembobotan**: `CrossEntropyLoss` (`USE_FOCAL_LOSS=False`, `FocalLoss` tersedia opsional) + `LABEL_SMOOTHING=0.05` + class weight efektif `N/(C*N_c)` + per-sample weighting (`_weighted_loss_vec`: verified=`1.0`, pseudo=`0.50`, merged=`0.35`).
- **Regularisasi & Optimizer**: `INPUT_NORM='standardize'`, Embedding Mixup (`MIXUP_ALPHA=0.2`), grad clip `max_norm=1.0`, `AdamW(lr=1e-3, weight_decay=1e-4)`, `CosineAnnealingLR(T_max=60, eta_min=1e-6)`, `HEAD_BATCH_SIZE=256`, `HEAD_EPOCHS=60`, `EARLY_STOP_PATIENCE=8`.
- **Loop Seleksi & Evaluasi (`S6a–S6e`)**: `select_by='val_macro_f1'` (tie-break `val_loss`), 5-seed ensemble (`SUB_ENSEMBLE_SEEDS=[42..46]`, `SUB_ENSEMBLE_HEADS=['mlp2', 'resmlp']`), VAL-only coordinate-ascent prior scaling (`SUB_TUNE_PRIORS=True`) + VAL-only safe-zone abstention calibration, perbandingan mode (`hier_oracle`, `hier_e2e`, `hier_e2e_tuned`, `hier_e2e_safe`, `flat`) diurutkan `macro_F1_sub ↓` lalu `minR_B3sub ↓` + cek `B3_turun`, dan test disentuh **sekali** (`mark_test_use(..., tracker=_SUB_TEST_REPORTED)`) + confusion matrix asli (CSV & PNG).

### 7. Batas Scope (Fokus Notebook → Handoff Terkendali ke `siglip_api/artifacts/`)
- Fokus utama adalah menyelesaikan notebook `v3` sampai matang di train, val, dan test (tidak termasuk sel foto HP OD-3 maupun modifikasi kode web saat ini).
- Setelah hasil train & test matang dan **mendapat konfirmasi eksplisit dari user**, model pemenang disalin ke `Senpro/siglip_api/artifacts/` (dengan backup/konfirmasi sebelum mengganti file lama) dan `Senpro/model_mapping.json` diperbarui.

## Dependency Graph

```text
Phase 1: Notebook Scaffold, Isolasi Path Drive & Paritas Arsitektur/Loop
  T1 (Scaffold Notebook Baru + Path Baru Drive + Hardened Guard + 3-Class Read-Only Loader)
     │
     ├──► T2 (Port Arsitektur Head, Loss, Mixup, Sample Weighting & train_head Identik)
     │       │
     │       └──► T3 (Implementasi S0: TAXONOMY_SPEC v3 Final 13-Kelas, Safe Zone Map, S0b Helpers)
     │               │
                     ▼ [Checkpoint 1: Foundation & Parity]
Phase 2: Auto-Labeling Pipeline S1–S5 + Bootstrap v2→v3
  T4 (Port S1–S3: Heuristik v3, Baterai Gold Spot-Check Helper, Clustering, Zero-Shot & Kalibrasi τ)
     │
     └──► T5 (Port S4–S5: Bootstrap Read-Only v2→v3, LLM Queue, AL, Eval Set, sublabels.csv, SV-S5)
             │
             ▼ [Checkpoint 2: Pipeline S0–S5 Dry-Run]
Phase 3: Sub-Head Training Loop, Safe Zone Calibration & Driver S7 (S6–S7)
  T6 (Port S6a–S6c: Sub_Head, Dynamic Flat_Head, 5-Seed Ensemble, Prior & Abstention Calibration VAL)
     │
     └──► T7 (Upgrade S6d–S6e + S7 Driver: Evaluasi Test Sekali + Confusion Matrix Asli + Two-Pass Driver)
             │
             ▼ [Checkpoint 3: Notebook Complete & Verified Locally]
Phase 4: Eksekusi Colab & Deploy Terkendali ke siglip_api/artifacts/
  T8 (Eksekusi End-to-End Colab GPU: Gate Review + Baterai >= 0.95 + Training S6 + Test Sekali)
     │
     └──► T9 [GATED - Menunggu Konfirmasi User] (Salin Model Terpilih ke siglip_api/artifacts/ & Update model_mapping.json)
             │
             ▼ [Checkpoint 4: Production Artifacts Ready]
```

## Task List

### Phase 1: Notebook Scaffold, Isolasi Path Drive & Paritas Arsitektur/Loop
- [ ] Task 1: Scaffold notebook standalone `Senpro/siglip_sublabel_v3_colab.ipynb` dengan folder Drive baru, overwrite guard, dan loader 3-kelas read-only
- [ ] Task 2: Port arsitektur head, loss function, mixup, sample weighting, dan `train_head` identik dari Cell 11–12 referensi
- [ ] Task 3: Implementasi `S0a`/`SV-S0a`/`S0b` untuk taksonomi final `v3` (13 sub-label, safe zone per kategori, tanpa hardcode lama)

### Checkpoint 1: Foundation & Parity
- [ ] Seluruh sel Phase 1 lolos `ast.parse`
- [ ] Unit test `sl_guard_write` menolak semua path `v2`, `Dataset/`, `Archive/`, dan `head_runs/mlp_head_*`
- [ ] Uji paritas `build_head`, `make_criterion`, `_weighted_loss_vec`, dan `train_head` identik dengan notebook referensi

### Phase 2: Auto-Labeling Pipeline S1–S5 + Bootstrap v2→v3
- [ ] Task 4: Port `S1–S3` (heuristik v3, spot-check `Baterai` gold + helper deteksi file salah, k-means cluster, SigLIP zero-shot, kalibrasi τ)
- [ ] Task 5: Port `S4–S5` (bootstrap read-only `v2→v3` khusus kelas tetap, LLM queue, Active Learning, Eval Set, `sublabels.csv`, `validate_outputs`)

### Checkpoint 2: Pipeline S0–S5 Dry-Run
- [ ] Uji fungsi murni `S0–S5` lulus (validasi taksonomi, round-trip CSV, `V2_TO_V3_SAFE_MAP`, resolusi prioritas, propagasi view)
- [ ] Dry-run Pass 1 menghasilkan artefak awal eksklusif di folder baru `sublabel_v3/` tanpa mengubah `sublabel_v2/`

### Phase 3: Sub-Head Training Loop, Safe Zone Calibration & Driver S7 (S6–S7)
- [ ] Task 6: Port `S6a–S6c` (Sub_Head per kategori, Flat_Head dinamis, 5-seed ensemble, VAL prior scaling + VAL safe-zone abstention threshold, routing 3-kelas `hier_e2e`)
- [ ] Task 7: Upgrade `S6d–S6e` (evaluasi test sekali + simpan confusion matrix asli CSV/PNG + classification report) dan port `S7` two-pass driver

### Checkpoint 3: Notebook Complete & Verified Locally
- [ ] AST/syntax check seluruh notebook lulus (0 error)
- [ ] Smoke test lokal `S6a–S6c` (data sintetis, 2 epoch) memverifikasi seluruh checkpoint & JSON masuk ke `sublabel_head_v3_v3clean_r1_macrof1` dan `test` tidak pernah diakses
- [ ] Notebook siap diunggah/dijalankan di Google Colab GPU

### Phase 4: Eksekusi Colab & Deploy Terkendali ke `siglip_api/artifacts/`
- [ ] Task 8: Eksekusi end-to-end di Google Colab GPU (gate review + perbaikan spot-check `Baterai` ≥ 0.95 + training `S6a–S6c` + pemilihan model dari VAL + evaluasi test sekali `S6d–S6e`)
- [ ] Task 9: **[MENUNGGU KONFIRMASI USER]** Salin checkpoint model `v3` terpilih (+ JSON prior/abstention) ke `Senpro/siglip_api/artifacts/` dan perbarui `Senpro/model_mapping.json` & `Senpro/documentation.md`

### Checkpoint 4: Production Artifacts Ready
- [ ] Folder `sublabel_v2/` dan `head_runs/sublabel_head_v2_*` di Drive utuh 100%
- [ ] Spot-check `Baterai` ≥ 0.95, `B3_turun == False`, confusion matrix test asli tersimpan
- [ ] Artefak model pemenang masuk `Senpro/siglip_api/artifacts/` sesuai konfirmasi user

## Risks and Mitigations

| Risk | Impact | Mitigation |
|---|---|---|
| **Tertimpanya artefak `v2` atau checkpoint 3-kelas di Drive** | High | Folder output baru (`preprocessing_output/sublabel_v3` & `head_runs/sublabel_head_v3_v3clean_r1_macrof1`) + pre-flight assertion + `sl_guard_write` denylist (`sublabel_v2`, `sublabel_head_v2`, `mlp_head_v3clean`, `Dataset/`, `Archive/`) diuji lewat unit test. |
| **Jumlah sampel `Aerosol`, `Elektronik`, atau `B3_Lainnya` di bawah ambang `MIN_TRAIN_SUBHEAD=30` / `MIN_EVAL_SUBLABEL=20`** | High | Mekanisme `kelas_kecil.csv` di `S5a` dan `sl_macro_f1_reliable` di `S6c` otomatis mendeteksi dan menandai `tidak_reliabel`; bila `B3_Lainnya` belum cukup data latih, safe zone tetap bekerja lewat abstention threshold VAL pada inferensi. |
| **Spot-check `Baterai` kembali < 0.95** | High | Sediakan helper inspeksi di `S1c` yang menyorot file `battery*` terindikasi salah dari histori `v2` (`B3_c0` & 6 file gagal spot-check) sehingga bisa ditinjau & dibersihkan/relabel lewat audit sampai precision ≥ `0.95`. |
| **Data leakage ke test set saat kalibrasi prior scaling & safe-zone threshold** | High | Seluruh tuning (`sub_prior_scales_*.json` & `sub_abstention_thresholds_*.json`) dikunci 100% pada `Eval_Set_Terverifikasi` VAL; `run_s6d` terpisah dari `S7` Run All dan dijaga `mark_test_use(..., tracker=_SUB_TEST_REPORTED)`. |
| **Konflik format checkpoint dengan `siglip_api/app.py`** | Med | `save_head()` mempertahankan skema `.pt` yang persis sama (`state_dict`, `head_type`, `in_dim`, `num_classes`, `dropout`, `act`, `input_norm`, `label_to_idx`, `model_checkpoint`); Task 9 hanya menyalin setelah konfirmasi user. |
| **Ketidakcocokan format saat `siglip_api/app.py` memakai 5-seed ensemble / safe-zone threshold** | Med | Dicatat jelas di Task 9; saat konfirmasi salin ke `siglip_api/artifacts/`, pastikan disepakati apakah menyalin single best head atau 5-seed ensemble + threshold JSON (sesuai catatan di `model_mapping.json`). |

## Decisions Resolved (No Open Questions Remaining)

Semua keputusan desain sudah dikunci via `/grill-me`:
1. **Tanpa fase audit awal** — langsung kunci taksonomi `v3` & bangun notebook baru.
2. **Recylable (5):** `Tekstil`, `Kertas_Karton`, `Plastik_Kemasan`, `Kaca_Logam`, `Anorganik_Lainnya` (safe zone). `Plastik_Campuran` & `Minyak_Jelantah` dihapus dari model.
3. **Organik (3):** `Limbah_Biologis`, `Sisa_Makanan` (menyerap `Sampah_Kebun`), `Residu_Organik` (safe zone).
4. **B3 (5):** `Baterai`, `Medis_Farmasi`, `Aerosol`, `Elektronik`, `B3_Lainnya` (safe zone). `B3_Rumah_Tangga` dihapus.
5. **Safe Zone:** Hybrid (kelas eksplisit per kategori + confidence/margin abstention threshold dikalibrasi di VAL).
6. **`Baterai`:** Tetap `sumber='gold'`, lakukan spot-check ulang & bersihkan/relabel file `battery*` bermasalah sampai precision ≥ `0.95`.
7. **Bootstrap `v2→v3`:** Read-only dari `sublabel_v2/audit_log.csv` khusus kelas tetap (`Tekstil`, `Kertas_Karton`, `Plastik_Kemasan`, `Limbah_Biologis`, `Medis_Farmasi`, `Sisa_Makanan`+`Sampah_Kebun`).
8. **Notebook:** Standalone baru khusus sub-label `v3` (load `.npz` & checkpoint 5-seed 3-kelas read-only).
9. **Path Drive:** Folder baru `preprocessing_output/sublabel_v3` & `head_runs/sublabel_head_v3_v3clean_r1_macrof1`.
10. **Scope Akhir:** Fokus murni di notebook dulu (`S0–S7` + confusion matrix test asli); setelah matang, salin model terpilih ke `Senpro/siglip_api/artifacts/` **menunggu konfirmasi user**.
