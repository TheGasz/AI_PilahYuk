# PilahYuk: Rekomendasi Sub-label AI

Dec 1, 2026 · @Shafiyah

## Bagian 1: Sub-label yang dihapus dan yang ditambah

Dari 13 sub-label di taksonomi Bagas, hanya 8 yang benar-benar dilatih; 5 sisanya sebaiknya dihapus, digabung, atau diperbaiki. Dasarnya sederhana: kalau dua label ditangani dengan cara yang sama (dibilas, dikeringkan, disetor ke tempat yang sama), keduanya cukup jadi satu. Kalau satu label isinya campur dan penanganannya berbeda, label itu harus dipecah.

| Sub-label | Data | Saran | Alasan |
| --- | --- | --- | --- |
| Plastik\_Campuran | 0 terverifikasi | Hapus, gabung ke Plastik\_Kemasan | Penanganan sama (bilas, keringkan, setor); datanya kosong. |
| B3\_Rumah\_Tangga | 0 terverifikasi | Hapus dulu | Tidak ada data untuk dilatih; boleh kembali kalau data sudah ada. |
| Minyak\_Jelantah | 9 gambar, spot-check 0,79 | Hapus dari model; jadikan aturan manual atau fitur terpisah | Terlalu sedikit data untuk dipelajari model. |
| Sampah\_Kebun | 2.765 gambar | Gabung ke Sisa\_Makanan jika teks panduan keduanya sama | Sama-sama kompos; pemisahan hanya menambah peluang salah tebak. |
| Anorganik\_Lainnya | 3.106 gambar | Jangan digabung ke Plastik\_Kemasan | Isinya kemungkinan kaca, logam, dan benda lain; pengguna bisa mendapat panduan plastik untuk botol kaca. Isi 3.106 gambar ini belum diperiksa, Bagas perlu mengeceknya. |

### Yang perlu ditambah

1. **Kaca\_Logam**, atau dua label terpisah (Kaca dan Logam) jika tempat setornya berbeda. Ini menutup celah cakupan yang sudah tercatat di dokumen (OD-2).
2. **Residu / Lainnya** sebagai label cadangan resmi. Ada 819 gambar organik `lainnya` yang sekarang tidak punya rumah, dan model sebaiknya boleh menjawab "tidak yakin".
3. **Opsional:** pisahkan Elektronik dari Aerosol\_Elektronik. Kaleng aerosol dikosongkan dulu, sedangkan e-waste diantar ke titik pengumpulan.

### Catatan untuk Bagas

- Spot-check Baterai hanya 0,88, di bawah ambang lolos. Karena Baterai termasuk B3 (berbahaya), perbaiki dulu.
- Minta confusion matrix asli dan foto dari HP (OD-3). Skor makro F1 0,96 diukur pada data dataset, bukan foto pengguna sungguhan.

### Dampak ke sisi web

Kalau daftar label berubah, lima tempat ini ikut berubah, jadi daftar final sebaiknya dikunci sebelum backend membuat migrasi:

1. `PRD §7.2`
2. `labelMap.js`
3. CHECK constraint `detections.sub_category` di database
4. Seed `guidance_content`
5. `utils/labels.js` di frontend
