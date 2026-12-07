# AI_PilahYuk

Repositori pipeline Machine Learning dan layanan API inferensi klasifikasi sampah otomatis berbasis visi komputer untuk aplikasi web [PilahYuk](https://github.com/aurelia-mutiah/pilahYuk). Sistem menggunakan *vision backbone* SigLIP (`google/siglip-so400m-patch14-384`) yang dibekukan (*frozen*) bersama *classification head* hierarkis dua tingkat untuk mengklasifikasikan foto sampah ke dalam 3 kategori utama (`Recylable`, `Organik`, `B3`) dan 12 sub-kategori (taksonomi v3b).

Repositori ini mencakup proses eksplorasi data (EDA), pra-pemrosesan dan pembersihan dataset lokal, pelatihan *embedding probe* untuk kategori utama dan sub-kategori, pencatatan artefak model (`model_mapping.json`), serta layanan REST API inferensi berbasis FastAPI dan Docker (`siglip_api/`).

## Anggota Kelompok

Kelompok Trashformers — Senior Project TI:

| Peran | Nama | NIM |
| --- | --- | --- |
| Ketua Kelompok | Aurelia Mutiah Raudyatuzzahra | 24/534903/TK/59310 |
| Anggota 1 | Shafiyah Nuril Hayya | 24/540586/TK/60019 |
| Anggota 2 | Bagas Adjie Pamungkas | 24/544718/TK/60547 |
| Anggota 3 | Alya Luqyana Nasywa | 24/545645/TK/60716 |

## Fitur Utama

1. **Klasifikasi Hierarkis Dua Tingkat (Satu Kali Ekstraksi Fitur)**
   - Gambar diekstraksi satu kali melalui *vision encoder* `google/siglip-so400m-patch14-384` menjadi vektor *embedding* 1152 dimensi.
   - *Main Head* memprediksi kategori utama (`Recylable`, `Organik`, atau `B3`), lalu hasil tersebut mengarahkan (*routing*) vektor *embedding* yang sama ke *Sub-Head* spesifik kategori untuk memprediksi sub-kategori material tanpa menjalankan ulang *backbone*.

2. **Ensemble Multi-Seed, Prior Scaling, dan Guarded Abstention**
   - *Main Head* menggunakan rata-rata probabilitas (*probability averaging*) dari 5 checkpoint `mlp2` multi-seed (`ens_seed_mlp2`, seed 42 sampai 46).
   - Masing-masing *Sub-Head* kategori menggunakan ensemble 5 checkpoint `resmlp` (`ens_resmlp`, seed 42 sampai 46) yang dilengkapi *prior scaling* terkalibrasi pada set validasi serta mekanisme *guarded abstention* menuju kelas cadangan aman (*safe zone*: `Anorganik_Lainnya`, `Residu_Organik`, `B3_Lainnya`).

3. **Pipeline Pra-pemrosesan Lokal Anti-Leakage**
   - Deduplikasi tiga lapis sebelum *splitting*: hash MD5 (byte mentah), SHA256 (piksel RGB), dan perceptual *difference hash* (dHash) untuk menangkap duplikat lintas format.
   - Pembersihan dan koreksi label teraudit (`cleaning_log.csv`), standardisasi gambar ke RGB, filter gambar rusak atau beresolusi rendah, dan *stratified split* 70% train / 15% validation / 15% test.
   - Augmentasi acak hanya diterapkan pada split `train` (dengan augmentasi tambahan untuk kelas minoritas `B3`), sementara `val` dan `test` tetap murni tanpa augmentasi.

4. **Pipeline Auto-Labeling Sub-Kategori Hybrid (v3b)**
   - Menggabungkan *gold set* berbasis pola nama berkas, clustering k-means per kategori, klasifikasi *zero-shot* menggunakan *text tower* SigLIP, *active learning* iteratif, dan verifikasi manusia pada set evaluasi untuk membangun taksonomi 12 sub-label yang selaras dengan kebutuhan panduan pembuangan di aplikasi web.

5. **Layanan Inferensi Siap Produksi (FastAPI + Docker)**
   - Endpoint `POST /predict` dan `GET /health` berjalan secara sinkron di threadpool FastAPI agar inferensi PyTorch tidak memblokir event loop.
   - Mendeteksi perangkat secara otomatis (GPU CUDA `float16` jika tersedia, atau *fallback* ke CPU `float32`).
   - `Dockerfile` membangun image CPU-only dengan bobot `google/siglip-so400m-patch14-384` yang sudah diunduh ke cache image (`HF_HOME=/app/hf_cache`) sehingga startup kontainer di Azure Container Apps tidak bergantung pada unduhan runtime.

## Arsitektur Sistem

### 1. Pipeline Pelatihan Offline

```text
Dataset Mentah (3 Kelas)
  |
  v
[1] Pra-pemrosesan Lokal (preprocessing_lokal.ipynb)
    - Dedup 3 lapis (MD5 + SHA256 pixel + dHash)
    - Cleaning & relabel teraudit -> filter kualitas & RGB
    - Stratified split 70 / 15 / 15 -> train.csv, val.csv, test.csv
  |
  v
[2] Ekstraksi Embedding Sekali (Frozen SigLIP-SO400M-384)
    - Multi-view augmentasi hanya pada split train
    - Output vektor 1152-d tersimpan sebagai .npz (train, val, test)
  |
  +--------------------------------------+
  |                                      |
  v                                      v
[3a] Training Main Head (3 Kelas)      [3b] Auto-Labeling & Sub-Head (v3b)
    - CrossEntropy + Label Smoothing       - S1..S7: Gold set, k-means,
      + Embedding Mixup                      Zero-shot SigLIP, AL, Eval
    - 5-seed MLP2 (ens_seed_mlp2)          - 5-seed ResMLP per kategori
                                           - Kalibrasi prior scaling &
                                             abstention (VAL)
  |                                      |
  +------------------+-------------------+
                     v
       siglip_api/artifacts/ (22 berkas v4clean)
       + registry di model_mapping.json
```

### 2. Pipeline Inferensi Online (`siglip_api/app.py`)

```text
HTTP POST /predict (multipart/form-data: file)
  |
  v
Decode PIL -> Thumbnail maks. 1024 px -> Convert RGB
  |
  v
Resize 384x384 (Bicubic) + Normalisasi SigLIP
  |
  v
Frozen SiglipVisionModel (google/siglip-so400m-patch14-384)
  |  pooler_output: vektor [1, 1152]
  v
Main Head: EnsembleHead (5x MLP2, rata-rata softmax)
  |  prediksi kategori utama: Recylable | Organik | B3
  v
Routing Hierarkis ke Sub-Head sesuai kategori
  |  EnsembleHead (5x ResMLP, rata-rata softmax)
  |  -> Prior Scaling -> Guarded Abstention (safe_zone)
  v
JSON PredictionResponse (main_label, sub_label, probabilities, inference_time_ms)
```

### 3. Spesifikasi Arsitektur Model

| Komponen | Spesifikasi |
| --- | --- |
| Backbone | `google/siglip-so400m-patch14-384` (frozen, input `384x384`, output `1152` dimensi) |
| Normalisasi Input Head | Disimpan per checkpoint (`standardize` dengan `mu`/`sd` atau `l2`) |
| Main Head (`mlp2`) | `Linear(1152, 512) -> RMSNorm -> Act -> Dropout -> Linear(512, 128) -> RMSNorm -> Act -> Dropout -> Linear(128, 3)` (ensemble 5 seed) |
| Sub-Head (`resmlp`) | `Linear(1152, 256) -> 2x Pre-Norm ResBlock(RMSNorm -> Linear(256, 512) -> Act -> Dropout -> Linear(512, 256) + skip) -> RMSNorm -> Linear(256, C)` (ensemble 5 seed per kategori) |

Catatan arsitektur: eksperimen *fine-tuning* backbone menggunakan LoRA pernah diuji (rank 8 pada 6 blok transformer teratas), namun menghasilkan validasi macro F1 lebih rendah dibanding *frozen backbone* + *embedding probe* dan cenderung mengalami *overfitting* pada batas kelas ambigu. Oleh karena itu, pendekatan *frozen backbone* dipertahankan pada seluruh pipeline produksi.

### 4. Taksonomi Klasifikasi (v3b)

| Kategori Utama (Output API) | Pemetaan di Web Backend | Sub-kategori Dilatih | Safe Zone (Fallback) |
| --- | --- | --- | --- |
| `Recylable` | `Anorganik` | `Anorganik_Lainnya`, `Kaca_Logam`, `Kertas_Karton`, `Plastik_Kemasan`, `Tekstil` | `Anorganik_Lainnya` |
| `Organik` | `Organik` | `Residu_Organik`, `Sisa_Makanan` | `Residu_Organik` |
| `B3` | `B3` | `Aerosol`, `Baterai`, `Elektronik`, `Medis_Farmasi` | `B3_Lainnya` (rule-only) |

Catatan: ejaan `Recylable` dipertahankan secara sengaja sebagai kontrak keluaran model agar selaras dengan seluruh checkpoint, routing sub-head di `siglip_api/app.py`, dan modul `labelMap.js` pada backend aplikasi web PilahYuk.

## Hasil Evaluasi Model (`v4clean`)

Seluruh metrik di bawah ini bersumber dari [model_mapping.json](model_mapping.json) (versi data `v4clean`, taksonomi sub-label `v3b`). Set pengujian (`test`) dijaga terpisah dan hanya dievaluasi pada model final terpilih.

### 1. Main Head (3 Kategori Utama)

Run: `mlp_head_v4clean_ce_ls_mixup` (`ens_lintas_model`: `ens_seed_mlp2` 5-seed + `knn_cosine` + `svm_rbf`).

| Split | Support | Accuracy | Macro F1 | Recall B3 | Precision B3 |
| --- | --- | --- | --- | --- | --- |
| Validation | - | 0.9911 | 0.9908 | 0.9910 | 0.9877 |
| Test | 5.147 | 0.9900 | 0.9900 | 0.9900 | 0.9800 |

Catatan deployment: pada evaluasi offline notebook, model pemenang adalah `ens_lintas_model`, sedangkan `siglip_api/app.py` saat ini memuat 5 checkpoint `ens_seed_mlp2` (`.pt`) karena komponen `knn_cosine` dan `svm_rbf` belum diekspor sebagai artefak terpisah.

### 2. Sub-Head Hierarkis (Taksonomi v3b, 12 Sub-Label)

Run: `sublabel_head_v3b_v4clean_r1_12cls` (`hier_e2e_safe::ens_resmlp`: routing end-to-end dari Main Head + ensemble 5-seed `ResMLP` + *prior scaling* + *guarded abstention*).

| Split | Support | Accuracy (e2e) | Macro F1 (e2e) | Weighted F1 (e2e) | Min Recall Sub-B3 | Recall Kat. B3 | Precision Kat. B3 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Validation | 2.570 | - | 0.9407 | - | - | 0.9898 | 0.9956 |
| Test | 2.479 | 0.9407 | 0.9335 | 0.9435 | 0.9400 | - | - |

Catatan evaluasi: pada set pengujian terdapat 11 sub-label terukur (`B3_Lainnya` berperan sebagai kelas cadangan *safe zone* / `kelas_kecil_rule_only`).

## Struktur Direktori

```text
AI_PilahYuk/
├── EDA/
│   ├── EDA_Senpro.ipynb                # Analisis distribusi kelas, duplikat, kualitas, dan warna HSV
│   └── eda_*.csv / *.png               # Artefak hasil EDA
├── docs/
│   ├── Rekomendasi PM/                 # Dokumen keputusan taksonomi sub-label
│   ├── Panduan_Deploy_SigLIP_API_Azure_ACA.pdf
│   └── Laporan_*.docx                  # Laporan progres dan review dataset
├── preprocessing_output/
│   ├── train.csv / val.csv / test.csv  # Manifest split dataset (path relatif portabel)
│   ├── class_weights.json              # Bobot kelas untuk pelatihan
│   ├── augmentasi_config.json          # Resep augmentasi split train dan kelas B3
│   ├── cleaning_log.csv                # Log audit aksi pembersihan & relabel
│   ├── dedup_log.csv                   # Log deduplikasi gambar
│   └── metadata_kualitas.csv           # Statistik resolusi dan kecerahan gambar
├── siglip_api/
│   ├── artifacts/                      # 22 artefak aktif v4clean (5 main .pt + 15 sub .pt + 2 json kalibrasi)
│   ├── app.py                          # Layanan REST API FastAPI (v1.1.0)
│   ├── Dockerfile                      # Image produksi CPU-only dengan cache SigLIP tertanam
│   └── requirement.txt                 # Dependensi Python layanan API
├── tasks/                              # Rencana kerja dan pelacakan pembersihan data (v4clean -> v5clean)
├── documentation.md                    # Catatan teknis riwayat eksperimen dan keputusan metodologi
├── model_mapping.json                  # Registry resmi checkpoint, metrik, dan mapping taksonomi (v1.1)
├── preprocessing_lokal.ipynb           # Notebook pra-pemrosesan, dedup, cleaning, dan split lokal
├── siglip_embedding_probe_colab(updated loss function etc).ipynb  # Ekstraksi embedding & training Main Head 3-kelas
└── siglip_sublabel_v3_colab.ipynb      # Pipeline auto-labeling & training Sub-Head v3b (12 kelas)
```

Folder berikut sengaja dikecualikan dari Git melalui `.gitignore` karena ukuran data mentah atau sifat sementara: `Dataset/`, `AnotationLabel/`, `Archive/`, `.kiro/`, `__pycache__/`, `.hypothesis/`.

## Menjalankan Layanan API Inferensi (`siglip_api`)

### Prasyarat

- **Mode Lokal**: Python 3.11, `pip`, RAM minimal ~4 GiB (untuk memuat *vision backbone* SigLIP-SO400M pada CPU), serta 22 berkas artefak di `siglip_api/artifacts/`.
- **Mode Container**: Docker Desktop / Docker Engine.

### Variabel Environment (`siglip_api/app.py`)

| Variabel | Default | Keterangan |
| --- | --- | --- |
| `MODEL_CHECKPOINT` | `google/siglip-so400m-patch14-384` | Checkpoint Hugging Face untuk *vision encoder* SigLIP |
| `ARTIFACTS_DIR` | `./artifacts` | Direktori yang memuat checkpoint `.pt` dan file kalibrasi `.json` |
| `HF_HOME` | *(default Hugging Face)* | Direktori cache model Hugging Face (di-set ke `/app/hf_cache` di `Dockerfile`) |

### 1. Menjalankan Secara Lokal

`siglip_api/requirement.txt` tidak mencantumkan `torch` dan `torchvision` karena pemilihannya bergantung pada perangkat keras (CPU vs CUDA). Pasang PyTorch terlebih dahulu sebelum memasang `requirement.txt`.

Bash / macOS / Linux:

```bash
cd siglip_api
python3 -m venv .venv
source .venv/bin/activate

# Untuk CPU-only (sama seperti Dockerfile):
pip install --index-url https://download.pytorch.org/whl/cpu torch==2.4.1 torchvision==0.19.1
# Lalu pasang dependensi API:
pip install -r requirement.txt

uvicorn app:app --host 0.0.0.0 --port 8000 --workers 1
```

Windows PowerShell:

```powershell
cd siglip_api
python -m venv .venv
.\.venv\Scripts\Activate.ps1

# Untuk CPU-only:
pip install --index-url https://download.pytorch.org/whl/cpu torch==2.4.1 torchvision==0.19.1
# Lalu pasang dependensi API:
pip install -r requirement.txt

uvicorn app:app --host 0.0.0.0 --port 8000 --workers 1
```

### 2. Menjalankan dengan Docker

```bash
cd siglip_api
docker build -t pilahyuk-siglip-api:v4clean .
docker run --rm -p 8000:8000 pilahyuk-siglip-api:v4clean
```

Catatan: tahap `docker build` mengunduh bobot `google/siglip-so400m-patch14-384` sekali ke dalam layer image (`/app/hf_cache`), sehingga build pertama memerlukan koneksi internet dan ruang disk yang cukup, namun container selanjutnya dapat langsung siap melayani tanpa mengunduh ulang saat runtime. Gunakan `--workers 1` per replika dan lakukan scaling secara horizontal pada level orkestrator (misalnya Azure Container Apps; panduan lengkap tersedia di [docs/Panduan_Deploy_SigLIP_API_Azure_ACA.pdf](docs/Panduan_Deploy_SigLIP_API_Azure_ACA.pdf)).

## Dokumentasi REST API

Base URL lokal: `http://localhost:8000` (dokumentasi interaktif Swagger tersedia di `/docs`).

| Method | Endpoint | Input | Deskripsi |
| --- | --- | --- | --- |
| `GET` | `/health` | - | Memeriksa kesiapan model, perangkat (`cpu`/`cuda`), jumlah seed Main Head, dan daftar Sub-Head yang termuat |
| `POST` | `/predict` | `multipart/form-data` (field `file`, tipe `image/*`) | Menjalankan inferensi hierarkis dua tingkat dan mengembalikan kategori utama, sub-kategori, distribusi probabilitas, serta waktu inferensi |

### Contoh Request

```bash
# Cek status layanan
curl http://localhost:8000/health

# Klasifikasi gambar
curl -X POST http://localhost:8000/predict \
  -F "file=@contoh_sampah.jpg;type=image/jpeg"
```

### Contoh Respons `GET /health`

```json
{
  "status": "healthy",
  "device": "cpu",
  "ensemble_seeds": 5,
  "sub_heads": ["Recylable", "Organik", "B3"]
}
```

### Contoh Respons `POST /predict`

```json
{
  "main_label": "Recylable",
  "main_confidence": 0.9942,
  "main_probabilities": {
    "Recylable": 0.9942,
    "Organik": 0.0041,
    "B3": 0.0017
  },
  "sub_label": "Plastik_Kemasan",
  "sub_confidence": 0.9618,
  "sub_probabilities": {
    "Anorganik_Lainnya": 0.0154,
    "Kaca_Logam": 0.0082,
    "Kertas_Karton": 0.0101,
    "Plastik_Kemasan": 0.9618,
    "Tekstil": 0.0045
  },
  "inference_time_ms": 412.65,
  "device_used": "cpu"
}
```

Kode status error:
- `400`: tipe berkas bukan `image/*` atau berkas gambar tidak valid/rusak.
- `500`: sub-head untuk kategori prediksi tidak ditemukan pada registry.

## Pipeline Notebook dan Reproduksibilitas

Urutan eksekusi eksperimen dari data mentah hingga artefak produksi:

| Tahap | Notebook | Fungsi Utama | Keluaran Utama |
| --- | --- | --- | --- |
| 1 | `EDA/EDA_Senpro.ipynb` | Analisis distribusi kelas, duplikat piksel, properti teknis, kualitas gambar, dan histogram warna HSV | `EDA/eda_*.csv`, `EDA/eda_histogram_*.png` |
| 2 | `preprocessing_lokal.ipynb` | Deduplikasi (MD5, SHA256, dHash), pembersihan & relabel teraudit, konversi RGB, perhitungan bobot kelas, dan stratified split 70/15/15 | `preprocessing_output/{train,val,test}.csv`, `class_weights.json`, `augmentasi_config.json`, `cleaning_log.csv`, `dedup_log.csv` |
| 3 | `siglip_embedding_probe_colab(updated loss function etc).ipynb` | Ekstraksi embedding SigLIP 1152-d ke `.npz`, pelatihan & perbandingan arsitektur Main Head (3 kelas), diagnostik OOF label noise, dan evaluasi test final | Checkpoint Main Head `best_head_*__mlp2*.pt` dan log evaluasi |
| 4 | `siglip_sublabel_v3_colab.ipynb` | Pipeline sub-labeling hybrid v3b (S1–S7), pelatihan Sub-Head hierarkis 5-seed `ResMLP`, kalibrasi *prior scaling* & *abstention* di VAL, dan evaluasi test end-to-end | Checkpoint Sub-Head `best_head_*__{Recylable,Organik,B3}__resmlp_s*.pt` dan JSON kalibrasi |

Catatan kompatibilitas lingkungan notebook:
- Gunakan `pillow>=10,<12` agar kompatibel dengan `torchvision` (Pillow 12 menghapus simbol internal yang digunakan `torchvision` versi terkait).
- Seluruh pemetaan checkpoint aktif, versi data, dan metrik tercatat di [model_mapping.json](model_mapping.json). Riwayat lengkap eksperimen, keputusan metodologi, dan perbaikan bug didokumentasikan di [documentation.md](documentation.md).

## Repositori Terkait

- Aplikasi web PilahYuk (Frontend React + Backend Express + PostgreSQL): [aurelia-mutiah/pilahYuk](https://github.com/aurelia-mutiah/pilahYuk)
