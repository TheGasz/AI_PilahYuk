# Implementation Plan: Pembersihan Data & Perbaikan Error Model 3-Kelas (`v4clean` -> `v5clean`)

## Overview
Analisis pada `siglip_embedding_probe_colab(updated loss function etc).ipynb` (run `v4clean`: 24.017 train, 5.147 val, 5.147 test) menunjukkan bahwa arsitektur head 3-kelas (`ens_lintas_model` = `ens_seed_mlp2 + knn_cosine + svm_rbf`) sudah mencapai **val macro F1 = 0.9908** (46 error) dan **test macro F1 = 0.99** (62 error), serta **OOF train macro F1 = 0.9881** (275 error). Sekitar 70–80% sisa kesalahan bukan disebabkan oleh kelemahan model, melainkan oleh label noise, gambar off-topic/non-sampah (clipart, poster, infografis, foto orang/mangkok bersih, popok), aturan batas kelas yang belum konsisten (botol detergen, oli/minyak, plastik di Organik, kemasan berlabel "Organic"), serta celah threshold pada Cell 30 yang menyembunyikan 261 dari 275 OOF error.

Rencana ini memecah perbaikan menjadi 7 task terurut dari perbaikan alat diagnostik, audit & pembersihan data terfokus, rebuild dataset `v5clean`, hingga sinkronisasi sub-label v3 dan margin guard di API inference.

## Root-Cause Evidence Summary (`v4clean`)
| Pasangan Error (`Label Asli -> Prediksi`) | OOF Train (24.017) | Val (5.147) | Test (5.147) | Akar Masalah yang Terverifikasi di Grid Error |
|---|---:|---:|---:|---|
| `Organik -> Recylable` | 83 | 19 | 26 | Sampah Kaggle `O_*` kotor (mangkok keramik/kaca `O_572`, `O_289`; rak besi `O_1845`; diagram `O_6371`; foto orang `O_3955`; TPA plastik `O_6852`, `O_6834`) + off-topic data baru (`tissue_00118.jpg` = buku catatan & bolpoin). |
| `Recylable -> Organik` | 77 | 8 | 15 | Label kotor di `0_Recylable` (`R_9828` daging, `Image_23.png` styrofoam berisi nasi, `R_8257` infografis buah) + kebocoran di `1_Organik` (`trash_309`/`trash_310` plastik kresek hitam; `O_415` Froot Loops, `O_1379` Jaggery Powder, `O_525` yogurt cup). |
| `Recylable -> B3` | 61 | 11 | 14 | Aerosol (`R_2610`, `R_2554`), laptop (`R_3733`), dan sikat gigi elektrik (`trash539`) masih berada di `0_Recylable`. Cell 48 juga melewatkan pasangan ini dari `ERR_PAIRS`. |
| `B3 -> Recylable` | 33 | 6 | 6 | Tabrakan batas kelas: botol detergen `Image_88.png` di `2_B3` mirip `plastic*` di `0_Recylable`, jerigen oli `images (6).jpg` di `0_Recylable` menabrak drum kimia `2_B3`, plus popok (`trash20`, `trash3`), kaleng bersih (`24c7e322a6`, `5ffabebed6`), dan clipart (`1d9cdcc48c`) di `2_B3`. |
| `Organik -> B3` | 15 | 0 | 1 | Sisa sampel ambigu/kotor di train. |
| `B3 -> Organik` | 6 | 2 | 0 | Scrap off-topic di `2_B3`: `f0163f91cc.jpg` (pancake whipped cream) dan `0ce94b0586.jpg` (ilustrasi pohon logo recycle). |

## Architecture Decisions
- **Pertahankan arsitektur head 3-kelas (`ens_lintas_model`):** Performa sudah jenuh di batas kualitas label (`0.9908` macro F1); fokus diarahkan ke *data-centric cleaning* dan perbaikan pipeline diagnostik.
- **Perbaiki sensitivitas deteksi noise di Cell 30:** Tidak lagi memfilter dengan `p_pred >= thr[pred0]` (yang tertahan oleh `LABEL_SMOOTHING=0.05` + `MIXUP_ALPHA=0.2`), melainkan mengekspor seluruh OOF mismatch dengan `p_pred - p_label >= 0.25` beserta tier prioritas + konflik near-duplicate dalam train (`nn1_cos >= 0.95`, label berbeda).
- **Lengkapi visualisasi error di Cell 48:** Tambahkan `('Recylable', 'B3')` dan `('Organik', 'B3')` ke `ERR_PAIRS`.
- **Terapkan aturan batas kelas sebelum rebuild `v5clean`:** Konsistensikan penempatan oli/jerigen kimia, botol detergen plastik, plastik kresek di Organik, kemasan berlabel "Organic", dan karantina non-sampah.
- **Isolasi versi data (`v5clean`):** Jangan menimpa `v3clean`/`v4clean`; naikkan `DATA_VERSION = 'v5clean'` pada saat rebuild dan sinkronkan ke `siglip_sublabel_v3_colab.ipynb`.

## Dependency Graph
```text
Task 1 (Fix Cell 30 & Cell 48 di probe notebook)
   │
   └── Task 2 (Audit OOF errors + centroid outliers + prefix baru -> review_v4clean_cleaning.csv)
          │
          └── Task 3 (Finalisasi aturan batas kelas ambigu di review_v4clean_cleaning.csv)
                 │
                 └── Task 4 (Terapkan cleaning + cross_split_near_duplicates di preprocessing_lokal.ipynb)
                        │
                        └── Task 5 (Re-ekstrak embedding & retrain 3-kelas pada DATA_VERSION='v5clean')
                               │
                               ├── Task 6 (Sinkronkan siglip_sublabel_v3_colab.ipynb ke v5clean & patch run_s6b)
                               └── Task 7 (Tambahkan margin/OOD guard & smoke test di siglip_api)
```

## Task List

### Phase 1: Perbaikan Alat Diagnostik Notebook
- [ ] Task 1: Perbaiki Threshold Noise (Cell 30) & Lengkapi Pasangan Error (Cell 48)

### Phase 2: Pembersihan Data Terfokus
- [ ] Task 2: Audit Terstruktur 275 OOF Error + 238 Centroid Outliers + Prefix Baru (`tissue_*`, `Image_*`, `oil`)
- [ ] Task 3: Finalisasi Aturan Batas Kelas Ambigu (Detergen, Minyak/Oli, Plastik di Organik, Kemasan "Organic")

### Checkpoint 1: Setelah Tasks 1–3
- [ ] `review_v4clean_cleaning.csv` selesai diaudit dan disetujui
- [ ] Aturan batas kelas ambigu disepakati sebelum menyentuh dataset

### Phase 3: Rebuild Dataset Bersih (`v5clean`) & Retrain 3-Kelas
- [ ] Task 4: Terapkan Cleaning + `cross_split_near_duplicates.csv` di `preprocessing_lokal.ipynb`
- [ ] Task 5: Re-ekstrak Embedding & Retrain 3-Kelas pada `DATA_VERSION = 'v5clean'`

### Checkpoint 2: Setelah Tasks 4–5
- [ ] Head 3-kelas `v5clean` lulus evaluasi Val/Test dan grid error Cell 48 bersih dari noise nyata
- [ ] Review hasil `v5clean` sebelum lanjut ke sub-label & API

### Phase 4: Sinkronisasi Sub-Label & Proteksi Inference Web PilahYuk
- [ ] Task 6: Sinkronkan `siglip_sublabel_v3_colab.ipynb` ke `v5clean` & Patch Bug Kecil `run_s6b`
- [ ] Task 7: Tambahkan Guard Prediksi Ambigu / OOD di Inference API (`siglip_api`)

### Checkpoint 3: Complete
- [ ] Seluruh acceptance criteria Tasks 1–7 terpenuhi
- [ ] Smoke test dunia nyata pada web/API PilahYuk lulus tanpa false-B3 pada tisu, kertas, dan bungkus snack

## Risks and Mitigations
| Risk | Impact | Mitigation |
|---|---|---|
| Over-cleaning (membuang sampel valid yang memang sulit) | Med | Hanya `buang` untuk non-sampah/clipart/popok/blur ekstrem; sampel sampah valid yang salah folder di-`relabel`, bukan dibuang. |
| Batas kelas botol detergen (`2_B3`) vs botol plastik (`0_Recylable`) tetap ambigu | High | Tetapkan aturan tegas di Task 3 dan tambahkan margin guard di Task 7. |
| Rate limit Google Drive API saat mengunduh banyak file | Low | Kerjakan audit dari `Dataset_clean.zip` di lokal / Colab SSD. |
| Menimpa hasil `v3clean` / `v4clean` | Med | Naikkan `DATA_VERSION = 'v5clean'` dan simpan log cleaning terpisah. |

## Open Questions
- Untuk **botol detergen plastik kosong** (`Image_*` di `2_B3`): apakah tetap dipertahankan di `2_B3` (untuk `B3_Lainnya`) atau dipindahkan ke `0_Recylable` dan `B3_Lainnya` diisi objek B3 yang lebih khas (oli, lampu CFL, kaleng cat/pestisida, bahan kimia)?
- Untuk **file `oil` / jerigen minyak** di `0_Recylable`: apakah seluruhnya dipindahkan ke `2_B3`?
