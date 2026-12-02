# Task Breakdown: Sub-Label AI v3 (Rekomendasi PM) di Notebook Standalone Baru

Plan document: [plan.md](file:///d:/UGM/Semester%205/Senpro/Project/Senpro/tasks/plan.md)

---

## Phase 1: Notebook Scaffold, Isolasi Path Drive & Paritas Arsitektur/Loop

### [x] Task 1: Scaffold notebook standalone `Senpro/siglip_sublabel_v3_colab.ipynb` dengan folder Drive baru, overwrite guard, dan loader 3-kelas read-only

**Description:** Buat file notebook baru `Senpro/siglip_sublabel_v3_colab.ipynb` (JSON nbformat v4) dengan struktur ramping khusus sub-label `v3`: Mount Google Drive (Colab-only), Konfigurasi Utama (`ENV='auto'|'local'|'colab'`, `DATA_VERSION='v3clean'`, `TAXONOMY_VERSION='v3'`), Cek GPU & Dependency (`pillow>=10,<12`), Import & Reproducibility (`RANDOM_SEED=42`), Manifest & Embedding Loader (`.npz` `v3clean` read-only), serta Loader 5-seed Main Head 3-kelas (`head_runs/mlp_head_v3clean_ce_ls_mixup/best_head_*__mlp2*.pt` read-only) untuk mengisi `results['ens_seed_mlp2']` (`val_probs` & `test_probs` hanya saat evaluasi test manual) agar routing `hier_e2e` akurat tanpa melatih ulang head 3-kelas. Pastikan folder baru Drive (`preprocessing_output/sublabel_v3` dan `head_runs/sublabel_head_v3_v3clean_r1_macrof1`) dibuat otomatis dan dijaga pre-flight assertion anti-timpa.

**Acceptance criteria:**
- [ ] `Senpro/siglip_sublabel_v3_colab.ipynb` terbentuk sebagai `.ipynb` valid; file lama `siglip_embedding_probe_colab(updated loss function etc).ipynb` tidak berubah sama sekali.
- [ ] Folder output baru terkonfigurasi eksplisit: `SL_DIR = os.path.join(OUTPUT_DIR, 'sublabel_v3')` dan `SUB_HEAD_DIR = os.path.join(ROOT_DIR, 'head_runs', 'sublabel_head_v3_v3clean_r1_macrof1')`, lengkap dengan `os.makedirs(..., exist_ok=True)` dan assertion bahwa `SL_DIR` ≠ `sublabel_v2` serta `SUB_HEAD_DIR` tidak mengandung `sublabel_head_v2` maupun `mlp_head_v3clean`.
- [ ] Loader 3-kelas membaca 5 checkpoint `mlp2` (`seed 42` + `s43..s46`) secara read-only, mendukung fallback pencarian di `MAIN_HEAD_DIR` (Drive) maupun `siglip_api/artifacts/` (lokal), dan menghitung `val_probs` sejajar `val` View_0 tanpa menyentuh `test` saat Run All.

**Verification:**
- [ ] Script validasi JSON/AST: seluruh sel kode di `siglip_sublabel_v3_colab.ipynb` lolos `ast.parse`.
- [ ] Smoke check lokal (`ENV='local'`): semua path input (`TRAIN_CSV`, `VAL_CSV`, `TEST_CSV`, `EMBEDDING_DIR`, 5 checkpoint 3-kelas) terverifikasi ada, dan path output menunjuk folder `v3` baru.

**Dependencies:** None

**Files likely touched:**
- `Senpro/siglip_sublabel_v3_colab.ipynb` (baru)

**Estimated scope:** Small (1 file)

---

### [x] Task 2: Port arsitektur head, loss function, mixup, sample weighting, dan `train_head` identik

**Description:** Salin dan integrasikan definisi inti arsitektur dan loop training dari Cell 11–12 notebook referensi ke `Senpro/siglip_sublabel_v3_colab.ipynb` secara 100% identik: `RMSNorm`, `make_act`, `ResBlock`, `ResMLPHead`, `build_head` (`linear`, `mlp`, `mlp_norm`, `mlp2`, `resmlp`, Xavier uniform + zero bias), `FocalLoss`, `make_criterion`, `fit_input_norm`, `apply_input_norm`, `_weighted_loss_vec`, `train_one_epoch_head` (embedding Mixup `MIXUP_ALPHA=0.2` + grad clip `max_norm=1.0`), `train_head` (`AdamW`, `CosineAnnealingLR`, `select_by='val_macro_f1'`, early stopping), `evaluate_head`, `metrics_from_preds`, `predict_proba`, `save_head`/`load_head`, `register_result`/`register_neural`, dan `mark_test_use`.

**Acceptance criteria:**
- [ ] Semua hyperparameter & arsitektur identik dengan notebook referensi (`HEAD_BATCH_SIZE=256`, `HEAD_EPOCHS=60`, `HEAD_LR=1e-3`, `HEAD_WEIGHT_DECAY=1e-4`, `DROPOUT_RATE=0.3`, `INPUT_NORM='standardize'`, `HEAD_ACT='gelu'`, `USE_FOCAL_LOSS=False`, `LABEL_SMOOTHING=0.05`, `MIXUP_ALPHA=0.2`, `EARLY_STOP_PATIENCE=8`, `SUB_SELECT_BY='val_macro_f1'`, `SUB_PSEUDO_WEIGHT=0.50`, `SUB_MERGED_WEIGHT=0.35`, `SUB_ENSEMBLE_SEEDS=[42..46]`, `SUB_ENSEMBLE_HEADS=['mlp2', 'resmlp']`).
- [ ] Tidak ada penulisan `run_config_*.json` ke `HEAD_DIR` 3-kelas lama; seluruh checkpoint/history hanya boleh ditulis ke `SUB_HEAD_DIR`.
- [ ] Skema file `.pt` hasil `save_head()` 100% kompatibel dengan `_load_ckpt()` di `Senpro/siglip_api/app.py`.

**Verification:**
- [ ] Script uji paritas Python di lokal: verifikasi parameter count & output shape tiap `build_head(ht, 1152, C)` untuk $C \in \{3, 5, 13\}$ identik dengan referensi, dan 2 epoch `train_head` pada tensor sintetis dengan `sample_weight` & Mixup berjalan sukses + round-trip `save_head` → `load_head`.

**Dependencies:** Task 1

**Files likely touched:**
- `Senpro/siglip_sublabel_v3_colab.ipynb`

**Estimated scope:** Small (1 file)

---

### [x] Task 3: Implementasi `S0a`/`SV-S0a`/`S0b` untuk taksonomi final `v3` (13 sub-label, safe zone per kategori)

**Description:** Implementasikan sel `S0a`, `SV-S0a`, dan `S0b` di `Senpro/siglip_sublabel_v3_colab.ipynb` dengan `TAXONOMY_SPEC` final `v3`:
- **Recylable (5):** `Tekstil`, `Kertas_Karton`, `Plastik_Kemasan` (menyerap pola `Plastik_Campuran`), `Kaca_Logam`, `Anorganik_Lainnya` (safe zone, `kelas_kecil_policy='latih'`, tidak di-merge ke `Plastik_Kemasan`). `Minyak_Jelantah` dan `Plastik_Campuran` dihapus.
- **Organik (3):** `Limbah_Biologis`, `Sisa_Makanan` (menyerap `Sampah_Kebun`), `Residu_Organik` (safe zone). `Sampah_Kebun` dihapus.
- **B3 (5):** `Baterai` (`sumber='gold'`), `Medis_Farmasi` (`sumber='gold'`), `Aerosol`, `Elektronik`, `B3_Lainnya` (safe zone). `B3_Rumah_Tangga` dihapus.

Tambahkan konfigurasi `SAFE_ZONE_BY_KAT = {'Recylable': 'Anorganik_Lainnya', 'Organik': 'Residu_Organik', 'B3': 'B3_Lainnya'}`, prompt Bahasa Inggris berkualitas (≥ 3 prompt kontras per sub-label termasuk `Kaca_Logam`, `Aerosol`, `Elektronik`, dan ketiga safe zone), teks panduan lengkap (`tindakan_konsumen_pra_buang` & `rute_penyaluran_pengolahan`, tanpa placeholder), `EVAL_N_OVERRIDE` yang sesuai 13 sub-label `v3`, serta `sl_guard_write` yang diperketat dengan denylist path `v2` & 3-kelas.

**Acceptance criteria:**
- [ ] `validate_taxonomy(TAXONOMY_SPEC)` dan `build_taxonomy()` lulus dan menulis `taxonomy.json` valid (`taxonomy_version == 'v3'`, 13 sub-label sesuai tabel locked di `plan.md`, tanpa `Plastik_Campuran`, `Minyak_Jelantah`, `Sampah_Kebun`, `B3_Rumah_Tangga`, `Aerosol_Elektronik`).
- [ ] `SV-S0a` memverifikasi jumlah sub-label secara dinamis dari `TAXONOMY_SPEC` dan memverifikasi keberadaan `SAFE_ZONE_BY_KAT` untuk seluruh 3 kategori.
- [ ] `sl_guard_write` menolak penulisan ke `DATASET_DIR`, `ARCHIVE_DIR`, `sublabel_v2`, `sublabel_head_v2_*`, `mlp_head_*`, serta path traversal `..` keluar `SL_DIR`/`SUB_HEAD_DIR`.

**Verification:**
- [ ] Jalankan uji unit lokal (mengadaptasi Property 1–5 & 11): round-trip `taxonomy.json`, validasi penolakan taksonomi cacat, stabilitas `taxonomy_hash`/`prompt_hash`, normalisasi `sl_path_key`, dan `sl_guard_write` denylist.

**Dependencies:** Task 2

**Files likely touched:**
- `Senpro/siglip_sublabel_v3_colab.ipynb`

**Estimated scope:** Small (1 file)

---

## Checkpoint 1: After Tasks 1–3 (Foundation & Parity)
- [ ] Seluruh sel Phase 1 lolos `ast.parse`
- [ ] Uji paritas arsitektur & `train_head` terhadap notebook referensi lulus
- [ ] Uji keamanan `sl_guard_write` dan validasi `TAXONOMY_SPEC` v3 lulus
- [ ] Tidak ada perubahan pada file lama (`siglip_embedding_probe_colab(updated loss function etc).ipynb` maupun `sublabel_v2/`)

---

## Phase 2: Auto-Labeling Pipeline S1–S5 + Bootstrap v2→v3

### [x] Task 4: Port `S1–S3` (Heuristik v3, Spot-Check `Baterai` Gold, Clustering, Zero-Shot & Kalibrasi τ)

**Description:** Port sel `S1a–S1d`, `S2a–S2b`, `S3a–S3d`, dan `SV-S3` dari notebook referensi ke `Senpro/siglip_sublabel_v3_colab.ipynb`. Pastikan `S1b` memakai heuristik `v3` (pola `^(Image_|images)` Recylable masuk `Plastik_Kemasan` sebagai prior; tidak ada pola `Minyak_Jelantah`/`Plastik_Campuran`/`B3_Rumah_Tangga`; `^(battery|baterai)` tetap `gold`). Pada `S1c`/`S1d`, tambahkan ringkasan/peringatan khusus untuk `Baterai` yang memuat daftar file `battery*` bermasalah dari referensi v2 (`spotcheck_gold.csv` & cluster `B3_c0`, baca-saja opsional) agar user mudah memeriksa & membersihkan/relabel file `battery*` hingga precision `Baterai` ≥ `0.95`. Pastikan `S3a–S3d` & `SV-S3` menulis semua cache (`train_stats_view0.npz`, `text_prototypes_<hash>.npz`) dan skor eksklusif ke `sublabel_v3/`.

**Acceptance criteria:**
- [ ] `S1a` dan `S1b` sinkron penuh dengan manifest `v3clean` (28.965 gambar) dan menulis `index_view0.csv`, `label_awal.csv`, `ringkasan_label_awal.csv`, `lintas_split_sumber.csv` hanya ke `sublabel_v3/`.
- [ ] `S1c`/`S1d` mendukung spot-check ulang semua sub-label `filename_gold` (`Tekstil`, `Kertas_Karton`, `Limbah_Biologis`, `Baterai`, `Medis_Farmasi`) dengan target `GOLD_MIN_PRECISION=0.95` dan mencetak laporan khusus bila `Baterai` < 0.95 beserta panduan koreksi.
- [ ] `S3a–S3d` & `SV-S3` berjalan dinamis untuk 13 sub-label `v3` (termasuk `Kaca_Logam`, `Aerosol`, `Elektronik`, dan ketiga safe zone) serta hanya memuat vision encoder sekali di `S3b` (opsional) dengan guard pembebasan VRAM.

**Verification:**
- [ ] Uji unit lokal pada fungsi murni S1–S3: `sl_classify_filename` (uji pola v3), `sl_gold_status`, `sl_select_seeds`, `sl_proto`, `sl_scores`, `sl_decide_constrained`, `sl_calibrate_tau`, `sl_decide_global`, dan monotonisitas `SV-S3`.
- [ ] Dry-run `run_s1a()` & `run_s1b()` di lokal memverifikasi seluruh output keluar hanya di `sublabel_v3/` dan `sublabel_v2/` tidak berubah.

**Dependencies:** Task 3

**Files likely touched:**
- `Senpro/siglip_sublabel_v3_colab.ipynb`

**Estimated scope:** Small (1 file)

---

### [x] Task 5: Port `S4–S5` (Bootstrap Read-Only `v2→v3`, LLM Queue, Active Learning, Eval Set, `sublabels.csv`)

**Description:** Port sel `S4-core`, `S4a–S4g`, `S5a–S5b`, dan `SV-S5` ke `Senpro/siglip_sublabel_v3_colab.ipynb`. Tambahkan sel/fungsi opsional `run_s4_bootstrap_from_v2()` (dijalankan opsional sebelum `S4e`/`S4a`/`S4c`, 100% read-only dari `sublabel_v2/audit_log.csv`) yang hanya memigrasikan keputusan verifikasi manusia untuk kelas dengan semantik tetap (`Tekstil`, `Kertas_Karton`, `Plastik_Kemasan`, `Limbah_Biologis`, `Medis_Farmasi`, `Sisa_Makanan` + `Sampah_Kebun`→`Sisa_Makanan`) ke `sublabel_v3/audit_log.csv` (`tahap='bootstrap_v2'`), sambil mengecualikan total kelas baru/dipecah/bermasalah (`Kaca_Logam`, `Anorganik_Lainnya`, `Residu_Organik`, `Baterai`, `Aerosol`, `Elektronik`, `B3_Lainnya`) dan mengecualikan baris `llm_label` lama. Pastikan `sl_rebuild_verified`, `sl_compose`, `sl_train_rows`, `sl_output_classes`, dan `validate_outputs` memperlakukan ketiga kelas safe zone sebagai kelas sah penuh (tidak dibuang seperti token internal `'lainnya'`).

**Acceptance criteria:**
- [ ] `run_s4_bootstrap_from_v2()` idempoten, 100% read-only terhadap `sublabel_v2/`, dan terverifikasi hanya memetakan kelas dalam `V2_TO_V3_SAFE_MAP` (0 baris `Anorganik_Lainnya`, `Baterai`, `Aerosol_Elektronik`, `Minyak_Jelantah`, atau `llm_label` v2 yang lolos).
- [ ] `sl_rebuild_verified`, `sl_compose`, `sl_train_rows`, dan `validate_outputs` menerima `Anorganik_Lainnya`, `Residu_Organik`, dan `B3_Lainnya` sebagai sub-label resmi yang bisa terverifikasi & dilatih, sementara label `llm` tetap train-only (tidak bocor ke val/test).
- [ ] `run_s5a()` dan `sv_s5()` menghasilkan serta memvalidasi 7 file wajib + `output_manifest.json` di `sublabel_v3/`.

**Verification:**
- [ ] Uji unit lokal pada `sl_resolve`, `sl_propagate`, `sl_rebuild_verified`, `V2_TO_V3_SAFE_MAP`, `sl_select_al`, `sl_al_precision`, `sl_al_done`, `sl_build_eval_queue`, `sl_output_classes`, `sl_train_rows`, `sl_class_weights`, dan `sl_macro_f1_reliable`.
- [ ] Verifikasi hash/timestamp file di `sublabel_v2/` tidak berubah sama sekali setelah pengujian bootstrap.

**Dependencies:** Task 4

**Files likely touched:**
- `Senpro/siglip_sublabel_v3_colab.ipynb`

**Estimated scope:** Small (1 file)

---

## Checkpoint 2: After Tasks 4–5 (Pipeline S0–S5 Dry-Run)
- [ ] Seluruh unit test fungsi murni `S0–S5` lulus
- [ ] Dry-run Pass 1 menghasilkan artefak awal eksklusif di folder baru `sublabel_v3/`
- [ ] Folder `sublabel_v2/` terkonfirmasi 100% utuh (tidak tersentuh)

---

## Phase 3: Sub-Head Training Loop, Safe Zone Calibration & Driver S7 (S6–S7)

### [x] Task 6: Port `S6a–S6c` (Sub_Head, Dynamic Flat_Head, 5-Seed Ensemble, Prior & Safe-Zone Abstention Calibration VAL)

**Description:** Port sel `S6-core`, `S6a`, `S6b`, dan `S6c` ke `Senpro/siglip_sublabel_v3_colab.ipynb` dengan loop training dan evaluasi yang identik (`SUB_HEADS_TO_COMPARE=['linear','mlp','mlp_norm','mlp2','resmlp']`, 5-seed ensemble `['mlp2','resmlp']`, `select_by='val_macro_f1'`, `sample_weight`, VAL-only coordinate-ascent prior scaling). Hilangkan hardcode teks "10 kelas" pada `S6b` menjadi dinamis sesuai `len(classes)`. Tambahkan fungsi kalibrasi **safe-zone abstention threshold** (`_s6c_tune_abstention_thresholds`) murni di VAL: jika `max_prob < tau_conf` atau `margin < tau_margin`, prediksi otomatis jatuh ke `SAFE_ZONE_BY_KAT[kat]` (`Anorganik_Lainnya` / `Residu_Organik` / `B3_Lainnya`), lalu simpan threshold ke `sub_abstention_thresholds_<SUB_RUN_NAME>.json` di `SUB_HEAD_DIR`. Bandingkan mode `hier_oracle`, `hier_e2e`, `hier_e2e_tuned`, `hier_e2e_safe`, dan `flat` pada `Eval_Set_Terverifikasi` VAL menggunakan prediksi 3-kelas asli dari Task 1.

**Acceptance criteria:**
- [ ] `run_s6a()` dan `run_s6b()` melatih semua Sub_Head per kategori & Flat_Head (dinamis N-kelas) beserta 5-seed ensemble menggunakan `train_head` identik, dan seluruh file `.pt`, `history_*.json`, `run_config_*.json` masuk ke `SUB_HEAD_DIR` (`head_runs/sublabel_head_v3_v3clean_r1_macrof1`).
- [ ] `run_s6c()` menggunakan probabilitas 3-kelas read-only untuk `hier_e2e` dan `recall_base` B3, menyimpan `perbandingan_subhead_<SUB_RUN_NAME>.csv`, `sub_prior_scales_<SUB_RUN_NAME>.json`, dan `sub_abstention_thresholds_<SUB_RUN_NAME>.json` di `SUB_HEAD_DIR`.
- [ ] Split `test` tidak pernah dimuat atau dievaluasi di seluruh `S6a–S6c`.

**Verification:**
- [ ] Uji unit lokal pada `sl_route_hier`, `sl_sort_comparison`, `sl_b3_turun`, `_s6c_tune_prior_scales`, `_s6c_tune_abstention_thresholds`, dan `_s6c_apply_abstention` (pastikan prob rendah ~0.20 jatuh ke `SAFE_ZONE_BY_KAT[kat]`).
- [ ] Smoke test lokal `S6a–S6c` (`HEAD_EPOCHS=2`, data sintetis di tmp dir) memverifikasi output lengkap & zero access ke `test`.

**Dependencies:** Task 5

**Files likely touched:**
- `Senpro/siglip_sublabel_v3_colab.ipynb`

**Estimated scope:** Small (1 file)

---

### [x] Task 7: Upgrade `S6d–S6e` (Evaluasi Test Sekali + Confusion Matrix Asli) dan Port `S7` Two-Pass Driver

**Description:** Port dan lengkapi `S6d`, `S6e`, serta driver two-pass `S7` (`sl_run_pipeline`, `sl_pipeline_status`) di `Senpro/siglip_sublabel_v3_colab.ipynb`. Upgrade `run_s6d(SUBHEAD_FINAL_MODEL)` agar bukan lagi stub print: jalankan inferensi test **sekali** untuk model pemenang dari tabel VAL (dijaga `mark_test_use(..., tracker=_SUB_TEST_REPORTED)`, mendukung mode `hier_e2e_safe`, `hier_e2e_tuned`, `hier_e2e`, `hier_oracle`, `flat`), hitung serta simpan **classification report JSON**, **confusion matrix mentah CSV & heatmap PNG**, dan ringkasan `minR_B3sub` / `recall_kat_B3` ke `SUB_HEAD_DIR/eval_test/`. Port `S6e` (visualisasi sampel benar/salah di `SUB_HEAD_DIR/viz_test/`). Pastikan `S7` (`sl_run_pipeline`) mengorkestrasi seluruh gate `S1–S6c` secara idempoten (termasuk opsi flag `SL_BOOTSTRAP_V2=True/False`) dan **tidak pernah** mengeksekusi `run_s6d` saat Run All.

**Acceptance criteria:**
- [ ] `run_s6d(SUBHEAD_FINAL_MODEL)` menghitung & menyimpan `test_classification_report_<SUB_RUN_NAME>.json`, `test_confusion_matrix_<SUB_RUN_NAME>.csv`, dan `test_confusion_matrix_<SUB_RUN_NAME>.png` ke `SUB_HEAD_DIR/eval_test/`, dengan guard `mark_test_use` aktif.
- [ ] `S6e` mendukung seluruh mode termasuk `hier_e2e_safe` (menerapkan prior scaling + safe-zone abstention threshold dari VAL) dan menyimpan grid visualisasi ke `SUB_HEAD_DIR/viz_test/`.
- [ ] `S7` (`sl_run_pipeline()`) berhenti rapi di setiap gate review dan tidak pernah menyentuh `test` saat Run All.

**Verification:**
- [ ] Validasi AST/syntax seluruh notebook `Senpro/siglip_sublabel_v3_colab.ipynb` (0 error).
- [ ] Smoke test `sl_pipeline_status()` dan dry-run fungsi prediksi `S6d`/`S6e` pada data sintetis untuk memastikan semua mode (`hier_e2e_safe`, `hier_e2e_tuned`, `flat`) berjalan tanpa error.

**Dependencies:** Task 6

**Files likely touched:**
- `Senpro/siglip_sublabel_v3_colab.ipynb`

**Estimated scope:** Small (1 file)

---

## Checkpoint 3: After Tasks 6–7 (Notebook Complete & Verified Locally)
- [ ] Seluruh sel di `Senpro/siglip_sublabel_v3_colab.ipynb` lolos `ast.parse`
- [ ] Semua uji unit & smoke test lokal (paritas arsitektur, overwrite guard, bootstrap v2→v3, safe-zone abstention, S6a–S6e) lulus
- [ ] File notebook lama & folder `sublabel_v2/` terkonfirmasi tidak berubah

---

## Phase 4: Eksekusi Colab & Deploy Terkendali ke `siglip_api/artifacts/`

### Task 8: Eksekusi End-to-End di Google Colab GPU (Gate Review, `Baterai` ≥ 0.95, Training S6 & Evaluasi Test Sekali)

**Description:** Jalankan `Senpro/siglip_sublabel_v3_colab.ipynb` di Google Colab GPU melalui siklus two-pass `sl_run_pipeline()`:
1. Pass 1 (`S1–S1c`): jalankan spot-check gold, perbaiki/relabel file `battery*` bermasalah hingga precision `Baterai` ≥ `0.95` di `spotcheck_precision.csv`.
2. Pass 2 (`S2–S3`): review cluster (terutama `Kaca_Logam`, `Anorganik_Lainnya`, `Residu_Organik`, `Aerosol`, `Elektronik`, `B3_Lainnya`), jalankan zero-shot & kalibrasi τ.
3. Pass 3 (`S4` + opsional bootstrap `v2→v3`): isi `llm_label_queue.csv`, putaran Active Learning (`al_round_*.csv`), dan `eval_val.csv` / `eval_test.csv`.
4. Pass 4 (`S5–S6c`): hasilkan `sublabels.csv`, latih semua Sub_Head & Flat_Head (`S6a–S6b`), lalu pilih model terbaik dari tabel VAL (`perbandingan_subhead_sublabel_head_v3_v3clean_r1_macrof1.csv`).
5. Manual (`S6d–S6e`): jalankan evaluasi test **sekali** untuk model terpilih dan tinjau confusion matrix asli + error analysis.

**Acceptance criteria:**
- [ ] Seluruh output tersimpan lengkap di folder baru Drive: `/content/drive/MyDrive/Senpro/preprocessing_output/sublabel_v3/` dan `/content/drive/MyDrive/Senpro/head_runs/sublabel_head_v3_v3clean_r1_macrof1/`.
- [ ] Folder lama (`sublabel_v2/` & `head_runs/sublabel_head_v2_*`) utuh 100% tanpa perubahan.
- [ ] Spot-check `Baterai` ≥ `0.95`, `B3_turun == False`, `validate_outputs()` lulus, dan confusion matrix asli test + metrik final sudah dilaporkan ke user.

**Verification:**
- [ ] Jalankan `validate_outputs()` & `sv_s5()` di Colab: lulus.
- [ ] Verifikasi tabel `perbandingan_subhead_sublabel_head_v3_v3clean_r1_macrof1.csv` dan output `run_s6d` (`test_classification_report_*.json`, `test_confusion_matrix_*.csv`).
- [ ] Manual check Google Drive: pastikan folder `v2` tidak berubah dan folder `v3` lengkap.

**Dependencies:** Task 7

**Files likely touched:**
- Output Drive baru `/content/drive/MyDrive/Senpro/preprocessing_output/sublabel_v3/*`
- Output Drive baru `/content/drive/MyDrive/Senpro/head_runs/sublabel_head_v3_v3clean_r1_macrof1/*`

**Estimated scope:** Medium (eksekusi Colab & gate review manusia)

---

### Task 9: [MENUNGGU KONFIRMASI USER] Salin Model `v3` Terpilih ke `Senpro/siglip_api/artifacts/` & Perbarui Mapping/Dokumentasi

**Description:** **HANYA dijalankan setelah hasil Task 8 (train, val, dan test) matang dan user memberikan konfirmasi eksplisit atas model pemenang.** Salin file checkpoint `.pt` model sub-head `v3` terpilih (plus `sub_prior_scales_*.json` dan `sub_abstention_thresholds_*.json` bila memakai mode tuned/safe) dari Drive ke `Senpro/siglip_api/artifacts/` tanpa menghapus checkpoint lama secara destruktif tanpa izin (backup/rename bila perlu sesuai arahan user). Perbarui `Senpro/model_mapping.json` dan `Senpro/documentation.md` dengan metrik & path final `v3`.

**Acceptance criteria:**
- [ ] Ada konfirmasi eksplisit dari user sebelum menyalin/mengganti artefak apa pun di `Senpro/siglip_api/artifacts/`.
- [ ] Checkpoint sub-head `v3` terpilih tersimpan rapi di `Senpro/siglip_api/artifacts/` dan lolos uji load dengan `_load_ckpt()` (`siglip_api/app.py`).
- [ ] `Senpro/model_mapping.json` dan `Senpro/documentation.md` tercatat rapi dengan versi `v3`, daftar kelas final, path Drive baru, dan metrik val/test.

**Verification:**
- [ ] Script verifikasi lokal: muat setiap file `.pt` baru di `Senpro/siglip_api/artifacts/` menggunakan helper `_load_ckpt()` dari `siglip_api/app.py`, cek `idx_to_label` cocok dengan taksonomi `v3` dan forward pass dummy `(1, 1152)` menghasilkan probabilitas valid (sum = 1.0).
- [ ] Cek `git status` dan review diff `model_mapping.json` & `documentation.md`.

**Dependencies:** Task 8 + **Konfirmasi eksplisit user**

**Files likely touched:**
- `Senpro/siglip_api/artifacts/*` (menunggu konfirmasi user)
- `Senpro/model_mapping.json`
- `Senpro/documentation.md`

**Estimated scope:** Small (3-5 files)

---

## Checkpoint 4: After Tasks 8–9 (Production Artifacts Ready)
- [ ] Semua acceptance criteria Task 1–9 terpenuhi
- [ ] Artefak `v2` & model 3-kelas di Drive 100% utuh
- [ ] Model pemenang `v3` terverifikasi di `Senpro/siglip_api/artifacts/` atas persetujuan user
