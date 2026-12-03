# Task Breakdown: Pembersihan Data & Perbaikan Error Model 3-Kelas (`v4clean` -> `v5clean`)

---

## Task 1: Perbaiki Threshold Noise (Cell 30) & Lengkapi Pasangan Error (Cell 48)

**Description:** Memperbarui logika deteksi kandidat noise di Cell 30 `siglip_embedding_probe_colab(updated loss function etc).ipynb` agar tidak tertahan oleh `LABEL_SMOOTHING=0.05` + `MIXUP_ALPHA=0.2` (menangkap seluruh ~275 OOF error dengan prioritas `skor = p_pred - p_label`), mengekspor pasangan near-duplicate berlabel beda di dalam train, serta menambahkan `('Recylable', 'B3')` dan `('Organik', 'B3')` ke `ERR_PAIRS` di Cell 48.

**Acceptance criteria:**
- [ ] Cell 30 menghasilkan `label_noise_candidates_full.csv` yang mencakup semua OOF error dengan `p_pred - p_label >= 0.25` beserta kolom `saran_relabel` dan `tier_prioritas`.
- [ ] Cell 30 mengekspor `train_label_conflict_dups.csv` untuk pasangan near-duplicate dalam train (`nn1_cos >= 0.95`) yang labelnya berbeda.
- [ ] Cell 48 memvisualisasikan seluruh pasangan error yang jumlahnya > 0, termasuk `Recylable -> B3` dan `Organik -> B3`.

**Verification:**
- [ ] `ast.parse()` lulus pada seluruh cell `siglip_embedding_probe_colab(updated loss function etc).ipynb`.
- [ ] Dry-run logika flagging pada `oof_predictions_train.csv` `v4clean` mengonfirmasi jumlah kandidat meningkat dari 14 menjadi ~200–275 terurut berdasarkan skor.

**Dependencies:** None

**Files likely touched:**
- `siglip_embedding_probe_colab(updated loss function etc).ipynb`

**Estimated scope:** Small (1 file)

---

## Task 2: Audit Terstruktur 275 OOF Error + 238 Centroid Outliers + Prefix Baru (`tissue_*`, `Image_*`, `oil`)

**Description:** Menjalankan audit terarah (dibantu visual grid dan filter zero-shot untuk non-sampah/clipart/poster/infografis) terhadap: (a) seluruh ~275 OOF error `v4clean`, (b) 238 baris `centroid_outliers.csv`, (c) seluruh 138 file `tissue_*` di `1_Organik`, (d) 11 file `oil*` di `0_Recylable`, dan (e) botol detergen `Image_*` di `2_B3`.

**Acceptance criteria:**
- [ ] Dihasilkan `preprocessing_output/review_v4clean_cleaning.csv` berformat standar Tahap 1.5 (`path`, `keputusan`: `buang` | `relabel:<Kelas>` | `ok`, `saran_relabel`, `alasan`).
- [ ] 100% kandidat OOF error `B3` (39 gambar) dan `Recylable -> B3` (61 gambar) memiliki keputusan eksplisit.
- [ ] File off-topic di `tissue_*` (mis. `tissue_00118.jpg`), poster/infografis (`R_8257`, `O_769`, `O_318`, `f0163f91cc`, `0ce94b0586`), dan popok (`trash20`, `trash3`) ditandai `buang` atau `relabel`.

**Verification:**
- [ ] Skrip validasi CSV memastikan 0 baris tanpa keputusan valid pada subset prioritas dan 100% `path` cocok dengan file dataset.
- [ ] Spot-check visual pada 20 sampel acak dari tiap keputusan (`buang`, `relabel:Recylable`, `relabel:Organik`, `relabel:B3`).

**Dependencies:** Task 1

**Files likely touched:**
- `preprocessing_output/review_v4clean_cleaning.csv` (baru)

**Estimated scope:** Medium (1–2 files + review visual)

---

## Task 3: Finalisasi Aturan Batas Kelas Ambigu (Detergen, Minyak/Oli, Plastik di Organik, Kemasan "Organic")

**Description:** Memastikan konsistensi aturan label untuk 4 area tabrakan utama: (1) pindahkan `oil`/jerigen kimia dari `0_Recylable` ke `2_B3`, (2) tetapkan penempatan botol detergen plastik kosong `Image_*` (`0_Recylable` vs `2_B3`), (3) pindahkan `trash_*` plastik kresek dari `1_Organik` ke `0_Recylable`, dan (4) keluarkan kemasan sereal/yogurt/snack berlabel "Organic" (`O_415`, `O_1379`, `O_525`, dll.) dari `1_Organik` ke `0_Recylable`.

**Acceptance criteria:**
- [ ] Keputusan batas kelas tertulis jelas dan seluruh gambar terkait tercatat di `preprocessing_output/review_v4clean_cleaning.csv`.
- [ ] Tidak ada lagi pasangan near-duplicate (`cos >= 0.97`) dengan label berbeda di dalam train.

**Verification:**
- [ ] Cek silang `review_v4clean_cleaning.csv` terhadap 4 kategori tabrakan tersebut (0 konflik label tersisa).

**Dependencies:** Task 2

**Files likely touched:**
- `preprocessing_output/review_v4clean_cleaning.csv`

**Estimated scope:** Small (1 file)

---

## Checkpoint 1: Setelah Tasks 1–3
- [ ] `review_v4clean_cleaning.csv` selesai diaudit dan disetujui user (semua `buang` dipindah ke `duplicates_removed/` atau `_quarantine_non_sampah/`, tanpa hapus permanen).
- [ ] Aturan batas kelas untuk botol detergen, minyak/oli, dan tisu disepakati.

---

## Task 4: Terapkan Cleaning + `cross_split_near_duplicates.csv` di `preprocessing_lokal.ipynb`

**Description:** Mengarahkan `CLEANING_CSVS` di `preprocessing_lokal.ipynb` ke `review_v4clean_cleaning.csv` dan `CROSS_SPLIT_DUP_CSV` ke `cross_split_near_duplicates.csv` `v4clean`, lalu menjalankan ulang preprocessing di Colab untuk menghasilkan `Dataset_clean.zip` dan manifest `train.csv`/`val.csv`/`test.csv` baru.

**Acceptance criteria:**
- [ ] `cleaning_log.csv` mencatat seluruh aksi `buang` & `relabel` dengan status `ok`.
- [ ] Zero-leakage assertion lulus: `0` path/MD5/pixel overlap lintas split dan `0` cross-split near-duplicate tersisa dari daftar `v4clean`.
- [ ] `Dataset_clean.zip` terbaru tersimpan di `MyDrive/Senpro/`.

**Verification:**
- [ ] `ast.parse()` pada `preprocessing_lokal.ipynb`.
- [ ] Output Colab menampilkan `[OK] Zero-leakage check passed` dan jumlah sampel per kelas sesuai ekspektasi.

**Dependencies:** Task 3

**Files likely touched:**
- `preprocessing_lokal.ipynb`

**Estimated scope:** Small (1 file)

---

## Task 5: Re-ekstrak Embedding & Retrain 3-Kelas pada `DATA_VERSION = 'v5clean'`

**Description:** Menaikkan `DATA_VERSION = 'v5clean'` di `siglip_embedding_probe_colab(updated loss function etc).ipynb`, mengekstrak ulang embedding dari `Dataset_clean.zip`, dan melatih ulang seluruh head + `ens_lintas_model`.

**Acceptance criteria:**
- [ ] Embedding `embeddings/siglip-so400m-patch14-384_naug_2_2_5_v5clean/` selesai diekstrak tanpa mismatch manifest.
- [ ] OOF train error turun signifikan dari 275 (`v4clean`) dan `val/test macro F1 >= 0.992` serta `recall B3 >= 0.992`.
- [ ] `train_label_conflict_dups` = 0 dan `cross_split_near_duplicates` = 0.

**Verification:**
- [ ] Perbandingan metrik `perbandingan_head_mlp_head_v5clean_ce_ls_mixup.csv` vs `v4clean`.
- [ ] Inspeksi visual grid Cell 48 (termasuk `Recylable -> B3`) memastikan error akibat label noise/clipart sudah hilang.

**Dependencies:** Task 4

**Files likely touched:**
- `siglip_embedding_probe_colab(updated loss function etc).ipynb`

**Estimated scope:** Small (1 file)

---

## Checkpoint 2: Setelah Tasks 4–5
- [ ] Head 3-kelas `v5clean` lulus evaluasi Val/Test dan grid error Cell 48 bebas dari noise label nyata.
- [ ] Review hasil `v5clean` bersama user sebelum lanjut ke sub-label & API.

---

## Task 6: Sinkronkan `siglip_sublabel_v3_colab.ipynb` ke `v5clean` & Patch Bug Kecil `run_s6b`

**Description:** Memperbarui `DATA_VERSION = 'v5clean'` di `siglip_sublabel_v3_colab.ipynb`, menambahkan operan `unique_counts` pada `sl_class_weights(...)` di `run_s6b` (Cell 51), serta memperbarui `filename_patterns` di `S0a` untuk prefix baru (`pcb`, `washing`, `television`, `mobile`, `printer`, `microwave`, `keyboard`, `mouse`, `laptop`, `tissue`, `snack_wrapper`, `drink_packaging`).

**Acceptance criteria:**
- [ ] `run_s6b` meneruskan `unique_counts` ke `sl_class_weights` sama seperti `run_s6a`.
- [ ] `S0a` / `S1b` mengenali prefix baru tanpa bentrok regex, dan `SL_DIR` menunjuk folder baru yang tidak bentrok dengan `orig_idx` lama.

**Verification:**
- [ ] `ast.parse()` lulus seluruh 58 cell dan `SV-S0a` / `SV-S5` lulus saat dijalankan di Colab.

**Dependencies:** Task 5

**Files likely touched:**
- `siglip_sublabel_v3_colab.ipynb`

**Estimated scope:** Small (1 file)

---

## Task 7: Tambahkan Guard Prediksi Ambigu / OOD di Inference API (`siglip_api`)

**Description:** Memastikan `siglip_api` memuat model `v5clean` terbaik (3-kelas + sub-label) dan menambahkan *margin/confidence guard* (jika selisih probabilitas top-1 dan top-2 `< 0.15` pada pasangan `Organik <-> Recylable` atau `B3 <-> Recylable`, sertakan flag `is_ambiguous=True` + saran konfirmasi untuk UI web PilahYuk).

**Acceptance criteria:**
- [ ] Endpoint inference mengembalikan prediksi 3-kelas + sub-label dari checkpoint `v5clean` beserta field confidence/margin.
- [ ] Uji manual pada 15 foto dunia nyata (tisu kotor, kertas HVS, bungkus chiki, laptop/PCB, botol detergen, baterai, makanan sisa) menunjukkan 0 misprediksi fatal ke B3 untuk tisu/kertas/bungkus snack.

**Verification:**
- [ ] Smoke test script inference lokal terhadap 15 foto sampel nyata.

**Dependencies:** Task 6

**Files likely touched:**
- `siglip_api/` (file inference & config)

**Estimated scope:** Small (1–2 files)

---

## Checkpoint 3: Complete
- [ ] Seluruh acceptance criteria Tasks 1–7 terpenuhi.
- [ ] Smoke test dunia nyata pada web/API PilahYuk lulus tanpa false-B3 pada tisu, kertas, dan bungkus snack.
