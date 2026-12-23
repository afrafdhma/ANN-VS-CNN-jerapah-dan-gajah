"""Eksperimen klasifikasi dua hewan pada CPU. Jalankan python main.py --help."""
import argparse
import json
import os
import tempfile
import time
import webbrowser
from pathlib import Path

os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
HASIL = ROOT / "hasil"
os.environ.setdefault("FIFTYONE_DISABLE_SERVICES", "1")
os.environ.setdefault("FIFTYONE_DATASET_ZOO_DIR", str(DATA / "zoo"))
SEED = 42
KELAS = ("Jerapah", "Gajah")
COCO = ("giraffe", "elephant")
SPLIT = ("Latih", "Validasi", "Uji")


def sumber(target):
    # Split resmi validation lebih ringan untuk dibaca pada percobaan kecil.
    return "validation" if target <= 60 else "train"


def argumen():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--per-kelas", type=int, default=60, help="target 10–300 foto per kelas (awal 60)")
    parser.add_argument("--epoch", type=int, default=3, help="batas 1–10 epoch (awal 3)")
    parser.add_argument("--tanpa-browser", action="store_true", help="cetak lokasi laporan saja")
    args = parser.parse_args()
    if not 10 <= args.per_kelas <= 300 or not 1 <= args.epoch <= 10:
        parser.error("Gunakan --per-kelas 10 sampai 300 dan --epoch 1 sampai 10.")
    return args


def ambil_kelas(indeks, target):
    import fiftyone.zoo as zoo
    import numpy as np
    from PIL import Image
    from tqdm import tqdm

    nama = COCO[indeks]
    print(f"Mengambil kandidat {KELAS[indeks]} dari COCO 2017...", flush=True)
    # FiftyOne menyimpan foto parsial dan anotasi lengkap untuk foto tersebut.
    _, lokasi = zoo.download_zoo_dataset(
        "coco-2017", split=sumber(target), classes=[nama], label_types=["detections"],
        max_samples=min(300, target + max(8, target // 8)), shuffle=True, seed=SEED,
    )
    folder = Path(lokasi) / sumber(target)
    with (folder / "labels.json").open(encoding="utf-8") as berkas:
        meta = json.load(berkas)
    target_id = {c["id"]: c["name"] for c in meta["categories"] if c["name"] in COCO}
    objek = {}
    for ann in meta["annotations"]:
        if ann["category_id"] in target_id:
            objek.setdefault(ann["image_id"], []).append(ann)
    hasil = []
    daftar = sorted(meta["images"], key=lambda foto: foto["id"])
    for i in tqdm(np.random.default_rng(SEED).permutation(len(daftar)), desc=f"Memotong {nama}"):
        foto = daftar[i]
        det = objek.get(foto["id"], [])
        if {target_id[d["category_id"]] for d in det} != {nama}:
            continue
        kandidat = []
        for d in det:
            if d.get("iscrowd", 0):
                continue
            x, y, bw, bh = d["bbox"]
            kiri, atas = max(0, round(x)), max(0, round(y))
            kanan = min(foto["width"], round(x+bw))
            bawah = min(foto["height"], round(y+bh))
            if min(kanan-kiri, bawah-atas) >= 24:
                kandidat.append(((kanan-kiri)*(bawah-atas), (kiri, atas, kanan, bawah)))
        if kandidat:
            # Satu objek terbesar per foto agar setiap foto menyumbang satu suara.
            with Image.open(folder / "data" / foto["file_name"]) as asli:
                crop = asli.crop(max(kandidat)[1]).convert("RGB")
                hasil.append((foto["id"], np.asarray(
                    crop.resize((96, 96), Image.Resampling.BILINEAR))))
        if len(hasil) == target:
            break
    return hasil


def siapkan_data(target):
    import numpy as np

    DATA.mkdir(exist_ok=True)
    lokasi = DATA / f"coco2017_v1_seed{SEED}_{target}.npz"
    if lokasi.exists():
        print(f"Memakai cache {lokasi.name}", flush=True)
    else:
        kelompok = [ambil_kelas(i, target) for i in range(2)]
        n = min(map(len, kelompok))
        if n < 7:
            raise ValueError("Foto layak terlalu sedikit. Naikkan --per-kelas.")
        rng = np.random.default_rng(SEED)
        foto, label, asal, bagian = [], [], [], []
        # Pembulatan kumulatif menjaga jumlah total dan keseimbangan tiap kelas.
        batas1, batas2 = round(.70*n), round(.85*n)
        for kelas, daftar in enumerate(kelompok):
            for urut, idx in enumerate(rng.permutation(len(daftar))[:n]):
                identitas, gambar = daftar[idx]
                asal.append(identitas)
                foto.append(gambar)
                label.append(kelas)
                bagian.append(0 if urut < batas1 else 1 if urut < batas2 else 2)
        if len(set(asal)) != len(asal):
            raise ValueError("ID foto COCO berulang. Periksa sumber data.")
        # Ganti berkas cache hanya sesudah semua data berhasil ditulis.
        with tempfile.NamedTemporaryFile(dir=DATA, suffix=".npz", delete=False) as tmp:
            np.savez(tmp, foto=foto, label=label, asal=asal, bagian=bagian)
        os.replace(tmp.name, lokasi)
    with np.load(lokasi, allow_pickle=False) as d:
        foto, label, asal, bagian = (d[k] for k in ("foto", "label", "asal", "bagian"))
        return [(foto[mask].astype("float32") / 255, label[mask], asal[mask])
                for mask in (bagian == i for i in range(3))]


def buat_model(tf, nama):
    L = tf.keras.layers
    layers = [tf.keras.Input(shape=(96, 96, 3))]
    if nama == "ANN":
        layers.extend([L.Flatten(), L.Dense(128, activation="relu")])
    else:
        for f in (16, 32, 64):
            layers.extend([L.Conv2D(f, 3, padding="same", activation="relu"), L.MaxPooling2D()])
        layers.append(L.GlobalAveragePooling2D())
    layers.extend([L.Dense(64, activation="relu"), L.Dense(2, activation="softmax")])
    model = tf.keras.Sequential(layers, name=nama)
    model.compile(optimizer="adam", loss="sparse_categorical_crossentropy", metrics=["accuracy"])
    return model


def latih(tf, nama, data, epoch):
    import numpy as np
    from sklearn.metrics import accuracy_score, confusion_matrix, precision_recall_fscore_support

    (x, y, _), (xv, yv, _), (xu, yu, _) = data
    tf.keras.backend.clear_session()
    tf.keras.utils.set_random_seed(SEED)
    model = buat_model(tf, nama)
    # Acak urutan dan balik horizontal dengan seed yang sama untuk kedua model.
    train = tf.data.Dataset.from_tensor_slices((x, y)).shuffle(len(y), seed=SEED)
    def augment(i, pasangan):
        gambar, kelas = pasangan
        return tf.image.stateless_random_flip_left_right(gambar, [tf.cast(SEED, i.dtype), i]), kelas
    train = train.enumerate().map(augment).batch(32).prefetch(1)
    stop = tf.keras.callbacks.EarlyStopping(monitor="val_loss", patience=3, restore_best_weights=True)
    mulai = time.perf_counter()
    hist = model.fit(train, validation_data=(xv, yv), validation_batch_size=32,
                     epochs=epoch, callbacks=[stop], verbose=2).history
    durasi = time.perf_counter() - mulai

    # Hangatkan satu inferensi. Ukur setiap gambar termasuk pengambilan probabilitas.
    @tf.function
    def prediksi(gambar):
        return model(gambar, training=False)
    tensor = tf.convert_to_tensor(xu)
    prediksi(tensor[:1]).numpy()
    prob, waktu = [], []
    for gambar in tf.split(tensor, len(yu)):
        awal = time.perf_counter()
        nilai = prediksi(gambar).numpy()[0]
        waktu.append(time.perf_counter() - awal)
        prob.append(nilai)
    prob = np.array(prob)
    pred = prob.argmax(axis=1)
    p, r, f, _ = precision_recall_fscore_support(yu, pred, average="macro", zero_division=0)
    return dict(hist=hist, prob=prob, pred=pred, acc=accuracy_score(yu, pred), p=p, r=r, f=f,
                params=model.count_params(), detik=durasi, ms=1000*np.mean(waktu),
                cm=confusion_matrix(yu, pred, labels=[0, 1]))


def simpan(fig, nama):
    import matplotlib.pyplot as plt
    fig.savefig(HASIL / nama, dpi=135, facecolor="white", bbox_inches="tight")
    plt.close(fig)


def diagram(nama, uji, hasil):
    import matplotlib.pyplot as plt
    from matplotlib.patches import Circle, Rectangle

    gambar, label, asal = uji
    pilih = int(hasil["pred"][0])
    skor = hasil["prob"][0, pilih]
    tinta, samar, aksen = "#272A2C", "#8C9092", "#EADAC3"
    fig, ax = plt.subplots(figsize=(12, 4.35))
    fig.subplots_adjust(left=.012, right=.99, top=.99, bottom=.01)
    ax.set(xlim=(0, 120), ylim=(0, 42), aspect="equal")
    ax.axis("off")

    def teks(x, y, isi, ukuran=11, **opsi):
        ax.text(x, y, isi, fontsize=ukuran, color=tinta, va="center", **opsi)

    def panah(x, y, xx, yy, aktif=False, tepi=0):
        ax.annotate("", xy=(xx, yy), xytext=(x, y), zorder=2 if aktif else 1,
                    arrowprops=dict(arrowstyle="-|>", mutation_scale=10,
                                    shrinkA=tepi, shrinkB=tepi,
                                    color=tinta if aktif else samar, lw=1.7 if aktif else .7))

    def simpul(x, y, aktif=False):
        ax.add_patch(Circle((x, y), 1.22, facecolor=aksen if aktif else "white",
                            edgecolor=tinta, lw=1.15, zorder=3))

    teks(2, 39, "Artificial Neural Network" if nama=="ANN" else "Convolutional Neural Network",
         19, weight="semibold")
    teks(118, 39, f"{KELAS[pilih]}  ·  {skor:.1%}".replace(".", ","), 15, ha="right")
    ax.plot([2,118], [35.6]*2, color="#CCCFD0", lw=.7)
    ax.imshow(gambar[0], extent=(2, 14, 13, 25), interpolation="bilinear")
    teks(8, 30, "Input RGB", ha="center")
    teks(8, 8, "96 × 96 × 3", 10, ha="center")
    yout = [22.5, 15.5]
    if nama == "ANN":
        xs = [27, 50, 73, 98]
        ys = [[26, 21.4, 16.8, 12.2]] * 3 + [yout]
        panah(15, 19, 24, 19)
        for j, (x, lapis, judul, jumlah) in enumerate(zip(
                xs, ys, ["Flatten", "Dense", "Dense", "Softmax"], ["27.648", "128", "64", "2 kelas"])):
            teks(x, 30, judul, ha="center")
            teks(x, 8, jumlah, 10, ha="center")
            for k, y in enumerate(lapis):
                aktif = k == (pilih if j==3 else 1)
                simpul(x, y, aktif)
                if j:
                    for i, yl in enumerate(ys[j-1]):
                        panah(xs[j-1], yl, x, y, aktif and i==1, 9)
    else:
        # Tumpukan mewakili kanal fitur; lebar bidang berkurang sesudah pooling.
        kanan = 14
        for x, sisi, f, sebelum in [(29, 8.4, 16, 96), (50, 6.8, 32, 48), (71, 5.4, 64, 24)]:
            kiri = x-sisi/2
            panah(kanan+1, 19, kiri-1, 19, True)
            for offset in [2.1, 1.4, .7, 0]:
                ax.add_patch(Rectangle((kiri+offset, 19-sisi/2+offset), sisi, sisi,
                                       facecolor="white" if offset else "#F3F1EE", edgecolor=tinta, lw=1))
            teks(x, 30, f"Conv {f} + pool", ha="center")
            teks(x, 8, f"{sebelum//2} × {sebelum//2} × {f}", 10, ha="center")
            kanan = x+sisi/2+2.1
        teks(88, 30, "GAP", ha="center")
        teks(99, 30, "Dense", ha="center")
        teks(110, 30, "Softmax", ha="center")
        for x in [88,99]:
            teks(x, 8, "64", 10, ha="center")
            for y in [25,21,17,13]:
                simpul(x, y, y==21)
        panah(kanan+1,19,86.5,21,True)
        for y in [25,21,17,13]:
            for yy in [25,21,17,13]:
                panah(88,y,99,yy,y==yy==21,9)
            for k, yy in enumerate(yout):
                panah(99,y,110,yy,y==21 and k==pilih,9)
        for k, y in enumerate(yout):
            simpul(110,y,k==pilih)
        teks(110,8,"2 kelas",10,ha="center")
    for k, yy in enumerate(yout):
        teks(101 if nama=="ANN" else 112, yy, KELAS[k], 10, weight="bold" if k==pilih else "normal")
    teks(2, 2.4, f"COCO #{asal[0]}  ·  Label asli {KELAS[label[0]]}", 10)
    simpan(fig, f"jaringan_{nama.lower()}.png")


def grafik(semua, uji):
    import matplotlib.pyplot as plt
    import numpy as np

    x, y, _ = uji
    fig, axes = plt.subplots(2, 2, figsize=(9, 6), constrained_layout=True)
    for baris, (nama, h) in enumerate(semua.items()):
        for ax, k, judul in zip(axes[baris], ["accuracy", "loss"], ["Akurasi", "Loss"]):
            epochs = range(1, len(h["hist"][k])+1)
            for key, label in [(k, "Latih"), ("val_"+k, "Validasi")]:
                ax.plot(epochs, h["hist"][key], marker="o", label=label)
            ax.set(title=f"{nama} · {judul}", xlabel="Epoch", xticks=list(epochs))
            ax.legend()
    simpan(fig, "kurva.png")
    fig, axes = plt.subplots(1, 2, figsize=(7, 3.3), constrained_layout=True)
    batas = max(h["cm"].max() for h in semua.values())
    for ax, (nama, h) in zip(axes, semua.items()):
        ax.imshow(h["cm"], cmap="Blues", vmin=0, vmax=batas)
        ax.set(xticks=[0, 1], yticks=[0, 1], xticklabels=KELAS, yticklabels=KELAS,
               xlabel="Prediksi", ylabel="Label asli", title=nama)
        for (i, j), v in np.ndenumerate(h["cm"]):
            ax.text(j, i, str(v), ha="center", va="center", color="white" if v>batas/2 else "black")
    simpan(fig, "confusion_matrix.png")
    fig, axes = plt.subplots(2, 4, figsize=(10, 5), constrained_layout=True)
    for baris, (nama, h) in enumerate(semua.items()):
        for grup, benar in enumerate([True, False]):
            ids = np.flatnonzero((h["pred"] == y) == benar)
            for pos, ax in enumerate(axes[baris, grup*2:grup*2+2]):
                ax.axis("off")
                status = "benar" if benar else "salah"
                ax.set_title(f"{nama} · {status}")
                if pos < len(ids):
                    i = ids[pos]
                    ax.imshow(x[i])
                    ax.text(.5, -.06, f"{KELAS[y[i]]} → {KELAS[h['pred'][i]]} ({max(h['prob'][i]):.0%})",
                            transform=ax.transAxes, ha="center", va="top", fontsize=9)
                else:
                    ax.text(.5, .5, "Tidak ada contoh lagi", ha="center", transform=ax.transAxes)
    simpan(fig, "contoh.png")


def laporan(data, semua, target):
    import numpy as np
    bagian = ""
    for nama, (_, y, _) in zip(SPLIT, data):
        a, b = np.bincount(y, minlength=2)
        bagian += f"<tr><th>{nama}</th><td>{a}</td><td>{b}</td><td>{len(y)}</td></tr>"
    baris = ""
    for nama, h in semua.items():
        baris += (f"<tr><th>{nama}</th><td>{h['acc']:.2%}</td><td>{h['p']:.2%}</td>"
                  f"<td>{h['r']:.2%}</td><td>{h['f']:.2%}</td><td>{h['params']:,}</td>"
                  f"<td>{h['detik']:.2f}</td><td>{h['ms']:.3f}</td><td>{len(h['hist']['loss'])}</td></tr>")
    a, c = semua["ANN"], semua["CNN"]
    beda = c["acc"] - a["acc"]
    simpulan = (f"Kedua model mencapai akurasi yang sama ({a['acc']:.2%})." if beda == 0 else
                f"{'CNN' if beda > 0 else 'ANN'} unggul {abs(beda)*100:.2f} poin persentase dalam akurasi.")
    html = f"""<!doctype html><html lang="id"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>ANN vs CNN · Jerapah dan Gajah</title>
<style>body{{font:16px/1.55 system-ui;color:#243141;max-width:1120px;margin:auto;padding:24px}}
h1,h2{{color:#48335f}}img{{max-width:100%;height:auto}}table{{border-collapse:collapse}}
td,th{{padding:7px 12px;border-bottom:1px solid #ccd3dc;text-align:right}}th:first-child{{text-align:left}}
.scroll{{overflow:auto}}figure{{margin:1rem 0}}</style><main>
<h1>Jerapah atau gajah? Perbandingan ANN dan CNN</h1>
<h2>Dataset</h2><p>COCO 2017 (split sumber {sumber(target)}) melalui FiftyOne. Setiap foto menyumbang satu potongan objek
terbesar yang berlabel target dan bukan kerumunan. Foto dengan anotasi kedua hewan dibuang.
Kedua sisi kotak minimal 24 piksel. Masukan RGB 96×96 dinormalisasi ke 0–1.</p>
<table><tr><th>Bagian</th><th>Jerapah</th><th>Gajah</th><th>Total foto</th></tr>{bagian}</table>
<p>Pembagian per kelas menargetkan 70% latih, 15% validasi, dan 15% uji dengan pembulatan ke jumlah foto utuh.</p>
<h2>Model dan pelatihan</h2><p><b>ANN</b> · Flatten → Dense 128 → Dense 64 → Softmax 2.</p>
<p><b>CNN</b> · Tiga blok konvolusi 3×3 (16, 32, 64 filter), masing-masing diikuti max pooling 2×2.
Global average pooling → Dense 64 → Softmax 2.</p>
<p>Aktivasi hidden ReLU, Adam (0,001), batch 32, seed {SEED}. Balik horizontal acak hanya saat latih.
Early stopping memilih bobot dengan loss validasi terendah, patience 3 epoch.</p>
<h2>Hasil uji</h2><div class="scroll"><table><tr><th>Model</th><th>Akurasi</th><th>Precision</th>
<th>Recall</th><th>F1-score</th><th>Parameter</th><th>Latih (s)</th><th>Prediksi (ms/gambar)</th>
<th>Epoch</th></tr>{baris}</table></div><p>Precision, recall dan F1 adalah rata-rata makro dua kelas.
Latensi adalah rata-rata inferensi CPU satu per satu setelah pemanasan, dengan gambar sudah di memori.</p>
<h2>Kurva pembelajaran</h2><img src="kurva.png" alt="Akurasi dan loss latih serta validasi">
<h2>Confusion matrix</h2><img src="confusion_matrix.png" alt="Jumlah prediksi tiap pasangan kelas">
<h2>Contoh uji</h2><p>Keterangan gambar menunjukkan label asli → prediksi serta skor softmax.</p>
<img src="contoh.png" alt="Contoh prediksi benar dan salah kedua model">
<h2>Alur jaringan pada foto uji yang sama</h2><p>Node mewakili sebagian unit atau kanal.</p>
<figure><img src="jaringan_ann.png" alt="Diagram prediksi ANN"></figure>
<figure><img src="jaringan_cnn.png" alt="Diagram prediksi CNN"></figure>
<h2>Kesimpulan</h2><p>Pada {len(data[2][1])} foto uji, {simpulan[0].lower()+simpulan[1:] if beda == 0 else simpulan}
F1 makro ANN {a['f']:.2%} dan CNN {c['f']:.2%}. Waktu latih masing-masing
{a['detik']:.2f} dan {c['detik']:.2f} detik. Hasil berlaku untuk sampel, seed, dan CPU pada percobaan ini.</p></main></html>"""
    path = HASIL / "laporan_ann_vs_cnn.html"
    path.write_text(html, encoding="utf-8")
    return path


def main():
    args = argumen()
    print("[1/4] Menyiapkan dataset...", flush=True)
    data = siapkan_data(args.per_kelas)
    print(" | ".join(f"{s}: {len(d[1])} foto" for s, d in zip(SPLIT, data)), flush=True)
    import tensorflow as tf
    import matplotlib
    matplotlib.use("Agg")
    tf.config.threading.set_intra_op_parallelism_threads(min(4, os.cpu_count() or 1))
    tf.config.threading.set_inter_op_parallelism_threads(1)
    tf.config.experimental.enable_op_determinism()
    semua = {}
    for tahap, nama in enumerate(["ANN", "CNN"], start=2):
        print(f"[{tahap}/4] Melatih {nama} pada CPU...", flush=True)
        semua[nama] = latih(tf, nama, data, args.epoch)
    print("[4/4] Menulis grafik dan laporan...", flush=True)
    HASIL.mkdir(exist_ok=True)
    for nama, h in semua.items():
        diagram(nama, data[2], h)
    grafik(semua, data[2])
    path = laporan(data, semua, args.per_kelas)
    print(f"Laporan tersimpan di {path}", flush=True)
    if not args.tanpa_browser:
        webbrowser.open(path.as_uri())


if __name__ == "__main__":
    main()
