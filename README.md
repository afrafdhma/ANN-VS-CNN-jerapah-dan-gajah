# Klasifikasi jerapah dan gajah pada CPU

Jalankan dari terminal PowerShell di folder proyek. Mode awal menargetkan **60 foto per kelas dan 3 epoch**. Unduhan pertama mencakup metadata COCO dan foto kandidat. Pada percobaan berikutnya dengan jumlah foto yang sama, program langsung membaca cache, termasuk saat jumlah epoch diubah.

## Mulai di VS Code

1. Pasang Python **3.11 atau 3.10 64-bit** dan ekstensi Python di VS Code. Buka folder proyek melalui **File → Open Folder**, lalu buka terminal.
2. Buat lingkungan virtual. Untuk Python 3.10, ganti `-3.11` menjadi `-3.10`. Jika perintah `py` tidak tersedia tetapi `python --version` menunjukkan versi yang sesuai, gunakan `python -m venv .venv`.

   ```powershell
   py -3.11 -m venv .venv
   .\.venv\Scripts\python.exe -m pip install --upgrade pip
   .\.venv\Scripts\python.exe -m pip install -r requirements.txt
   .\.venv\Scripts\python.exe -m pip check
   ```

3. Di VS Code, buka **Python: Select Interpreter** lewat Ctrl+Shift+P dan pilih `.venv\Scripts\python.exe`. Jalankan percobaan cepat berikut.

   ```powershell
   .\.venv\Scripts\python.exe main.py
   ```

4. Browser membuka `hasil/laporan_ann_vs_cnn.html` setelah grafik selesai ditulis. Untuk memeriksa alurnya dengan data lebih sedikit, gunakan `--per-kelas 20 --epoch 1`. Untuk eksperimen lebih besar, gunakan perintah berikut.

   ```powershell
   .\.venv\Scripts\python.exe main.py --per-kelas 300 --epoch 10
   ```

## Struktur folder

```text
nlp/
├── main.py
├── README.md
├── requirements.txt
├── .venv/
├── data/
│   ├── zoo/                       # metadata COCO dan foto kandidat
│   └── coco2017_v1_seed42_60.npz   # crop RGB, label, ID foto, bagian
└── hasil/
    ├── laporan_ann_vs_cnn.html
    ├── jaringan_ann.png
    ├── jaringan_cnn.png
    ├── kurva.png
    ├── confusion_matrix.png
    └── contoh.png
```

Program membuat folder data dan hasil saat dijalankan. Grafik dan laporan di folder hasil diperbarui setiap percobaan. Salin folder tersebut jika ingin menyimpan perbandingan beberapa percobaan.

## Membaca progres dan laporan

Terminal menunjukkan empat tahap. Tahap pertama mengunduh data melalui FiftyOne atau memuat cache lokal. Tahap kedua dan ketiga mencetak loss serta akurasi latih dan validasi per epoch untuk ANN dan CNN. Tahap keempat menulis PNG dan HTML. Waktu pelatihan di tabel mencakup pemanggilan `fit`, termasuk validasi. Waktu prediksi mengukur satu gambar siap pakai pada CPU setelah pemanasan.

Untuk target hingga 60 per kelas, program memakai split resmi COCO 2017 validation karena metadatanya lebih kecil. Untuk target lebih besar, program memakai split resmi train. Foto sumber lalu dibagi ulang untuk eksperimen ini. Foto yang memiliki anotasi jerapah sekaligus gajah dikeluarkan. Dari setiap foto diambil satu kotak target terbesar dengan lebar dan tinggi masing-masing minimal 24 piksel. Ini membuat setiap ID foto unik dan menjaga pemisahan foto asal. Setelah penyaringan, jumlah foto mengikuti kelas yang lebih sedikit. Per kelas, pembagian mendekati 70/15/15 sesuai pembulatan. Cache menyimpan piksel sebagai uint8 agar hemat ruang. Piksel dibagi 255 saat dimuat untuk model.

Precision, recall, dan F1 pada laporan adalah rata-rata makro. Persentase keyakinan berasal dari softmax model. Pada mode cepat, sedikit foto dapat mengubah peringkat model. Lihat jumlah kesalahan di confusion matrix bersama akurasi.

## Jika muncul kendala

| Gejala | Langkah |
| --- | --- |
| PowerShell memblokir aktivasi venv | Jalankan langsung `.\.venv\Scripts\python.exe` seperti contoh di atas. |
| `ModuleNotFoundError` atau versi paket bertabrakan | Pastikan terminal memakai interpreter proyek. Jalankan kembali instalasi requirements dan `pip check` dengan interpreter tersebut. |
| `No matching distribution` untuk TensorFlow | Periksa versi dan arsitektur dengan `python -c "import sys,struct; print(sys.version, struct.calcsize('P')*8)"`. Buat venv memakai Python 3.10/3.11 x64. |
| Gagal mengunduh COCO atau unduhan tampak diam | Unduhan metadata awal bisa lebih lama daripada training. Periksa koneksi dan ruang disk lalu ulangi perintah. FiftyOne bisa memakai ulang berkas sumber yang sudah tersedia. |
| Training terasa lambat | Mulai dengan `--per-kelas 20 --epoch 1`. Tutup aplikasi yang memakai CPU. Untuk percobaan lanjutan gunakan target foto yang sama agar cache terpakai. |
| Browser tidak terbuka | Buka sendiri `hasil/laporan_ann_vs_cnn.html`. Simpan PNG di samping HTML agar gambar tetap tampil. Untuk sesi terminal saja gunakan `--tanpa-browser`. |

Rincian parameter unduhan parsial tersedia di [dokumentasi COCO 2017 FiftyOne](https://docs.voxel51.com/dataset_zoo/datasets/coco_2017.html).
