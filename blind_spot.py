"""
UAS Visi Komputer - Deteksi Blind Spot (Orang 3: Blind Spot & Warning)
-----------------------------------------------------------------------
Input  : hasil_deteksi_val.csv dari model YOLO (kolom: gambar, kelas,
         confidence, x1, y1, x2, y2). Kalau sudah ada kolom 'jarak_m' dari
         bagian estimasi jarak (Orang 2), kolom itu otomatis dipakai.
Output : - hasil_blind_spot.csv  (setiap deteksi + zona + status peringatan)
         - ringkasan_blind_spot.csv (status per gambar)
         - folder visualisasi/  (gambar zona + kotak deteksi + teks peringatan)

Cara jalan (Anaconda Prompt / terminal VS Code):
    pip install pandas opencv-python matplotlib
    python blind_spot.py
Opsional: isi FOLDER_GAMBAR dengan folder gambar validasi KITTI (image_2)
supaya kotak digambar di atas foto asli. Kalau kosong, digambar di kanvas.
"""
import os
import cv2
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# ===================== PENGATURAN =====================
CSV_INPUT = "hasil_deteksi_val.csv"
FOLDER_GAMBAR = ""            # contoh: r"D:\dataset\kitti\images\val"
FOLDER_OUTPUT = "output_blind_spot"
LEBAR, TINGGI = 1242, 375      # ukuran citra KITTI (kamera depan)
CONF_MIN = 0.5                 # deteksi di bawah ini diabaikan

# Kelas yang dianggap berbahaya kalau masuk blind spot
KELAS_PENTING = ["car", "van", "truck", "tram", "pedestrian",
                 "person_sitting", "cyclist"]

# Zona blind spot = sisi kiri dan kanan citra (sepertiga luar),
# hanya bagian bawah citra (dekat kendaraan), karena objek jauh
# selalu muncul dekat garis horizon.
BATAS_KIRI = 0.30 * LEBAR      # x < ini  -> sisi kiri
BATAS_KANAN = 0.70 * LEBAR     # x > ini  -> sisi kanan
BATAS_ATAS_ZONA = 0.45 * TINGGI  # zona dimulai dari y ini ke bawah

# Kedekatan (selama jarak dari Orang 2 belum ada, dipakai proxy:
# posisi dasar kotak y2 - makin ke bawah citra, makin dekat)
Y2_BAHAYA = 0.80 * TINGGI      # dasar kotak di 20% bawah citra
Y2_WASPADA = 0.62 * TINGGI
JARAK_BAHAYA_M = 8.0           # dipakai kalau kolom jarak_m tersedia
JARAK_WASPADA_M = 15.0

WARNA = {"BAHAYA": (0, 0, 255), "WASPADA": (0, 165, 255), "AMAN": (0, 200, 0)}


def tentukan_zona(row):
    """Zona berdasarkan titik tengah bawah kotak (posisi objek di jalan)."""
    cx = (row.x1 + row.x2) / 2
    if row.y2 < BATAS_ATAS_ZONA:
        return "luar_zona"
    if cx < BATAS_KIRI:
        return "blind_spot_kiri"
    if cx > BATAS_KANAN:
        return "blind_spot_kanan"
    return "depan"


def tentukan_status(row):
    """Status peringatan untuk satu objek."""
    if row.zona not in ("blind_spot_kiri", "blind_spot_kanan"):
        return "AMAN"
    if row.kelas not in KELAS_PENTING:
        return "AMAN"
    if "jarak_m" in row.index and pd.notna(row.jarak_m):
        if row.jarak_m <= JARAK_BAHAYA_M:
            return "BAHAYA"
        if row.jarak_m <= JARAK_WASPADA_M:
            return "WASPADA"
        return "AMAN"
    if row.y2 >= Y2_BAHAYA:
        return "BAHAYA"
    if row.y2 >= Y2_WASPADA:
        return "WASPADA"
    return "AMAN"


def gambar_zona(img):
    """Overlay transparan zona blind spot kiri dan kanan."""
    lapisan = img.copy()
    y0 = int(BATAS_ATAS_ZONA)
    cv2.rectangle(lapisan, (0, y0), (int(BATAS_KIRI), TINGGI), (0, 0, 255), -1)
    cv2.rectangle(lapisan, (int(BATAS_KANAN), y0), (LEBAR, TINGGI), (0, 0, 255), -1)
    img = cv2.addWeighted(lapisan, 0.18, img, 0.82, 0)
    for x in (int(BATAS_KIRI), int(BATAS_KANAN)):
        cv2.line(img, (x, y0), (x, TINGGI), (0, 0, 255), 2)
    cv2.line(img, (0, y0), (LEBAR, y0), (0, 0, 255), 1)
    cv2.line(img, (0, int(Y2_BAHAYA)), (LEBAR, int(Y2_BAHAYA)), (0, 0, 200), 1, cv2.LINE_AA)
    cv2.putText(img, "BLIND SPOT KIRI", (10, y0 + 22), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)
    cv2.putText(img, "BLIND SPOT KANAN", (int(BATAS_KANAN) + 10, y0 + 22),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)
    return img


def visualisasi(nama, det, folder_out):
    path = os.path.join(FOLDER_GAMBAR, nama) if FOLDER_GAMBAR else ""
    img = cv2.imread(path) if path and os.path.exists(path) else None
    if img is None:  # kanvas abu-abu kalau foto asli tidak ada
        img = np.full((TINGGI, LEBAR, 3), 60, np.uint8)
        cv2.line(img, (0, int(0.47 * TINGGI)), (LEBAR, int(0.47 * TINGGI)), (110, 110, 110), 1)
    img = gambar_zona(img)
    for _, r in det.iterrows():
        c = WARNA[r.status]
        cv2.rectangle(img, (int(r.x1), int(r.y1)), (int(r.x2), int(r.y2)), c, 2)
        cv2.putText(img, f"{r.kelas} {r.confidence:.2f}", (int(r.x1), max(12, int(r.y1) - 5)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, c, 1, cv2.LINE_AA)
    status_frame = "BAHAYA" if (det.status == "BAHAYA").any() else \
                   "WASPADA" if (det.status == "WASPADA").any() else "AMAN"
    sisi = sorted(set(det.loc[det.status != "AMAN", "zona"].str.replace("blind_spot_", "")))
    teks = {"BAHAYA": f"PERINGATAN: objek dekat di blind spot {' & '.join(sisi)}!",
            "WASPADA": f"WASPADA: ada objek di blind spot {' & '.join(sisi)}",
            "AMAN": "AMAN: blind spot kosong"}[status_frame]
    cv2.rectangle(img, (0, 0), (LEBAR, 34), (0, 0, 0), -1)
    cv2.putText(img, f"{nama} | {teks}", (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.7,
                WARNA[status_frame], 2, cv2.LINE_AA)
    cv2.imwrite(os.path.join(folder_out, f"bs_{nama}"), img)
    return status_frame, teks


def main():
    os.makedirs(os.path.join(FOLDER_OUTPUT, "visualisasi"), exist_ok=True)

    # 1. Baca hasil deteksi YOLO
    df = pd.read_csv(CSV_INPUT)
    print("Total deteksi:", len(df), "| gambar:", df.gambar.nunique())
    df = df[df.confidence >= CONF_MIN].copy()
    print(f"Setelah filter confidence >= {CONF_MIN}:", len(df))

    # 2. Tentukan zona dan status setiap objek
    df["zona"] = df.apply(tentukan_zona, axis=1)
    df["status"] = df.apply(tentukan_status, axis=1)
    df.to_csv(os.path.join(FOLDER_OUTPUT, "hasil_blind_spot.csv"), index=False)

    # 3. Ringkasan per gambar (status terburuk di gambar itu)
    urut = {"AMAN": 0, "WASPADA": 1, "BAHAYA": 2}
    ringkas = (df.assign(skor=df.status.map(urut))
                 .groupby("gambar")
                 .agg(jumlah_objek=("kelas", "size"),
                      objek_di_blind_spot=("zona", lambda z: z.str.startswith("blind").sum()),
                      skor=("skor", "max")))
    ringkas["status"] = ringkas.skor.map({v: k for k, v in urut.items()})
    ringkas.drop(columns="skor").to_csv(os.path.join(FOLDER_OUTPUT, "ringkasan_blind_spot.csv"))

    print("\nJumlah objek per zona:\n", df.zona.value_counts().to_string())
    print("\nJumlah objek per status:\n", df.status.value_counts().to_string())
    print("\nJumlah gambar per status:\n", ringkas.status.value_counts().to_string())

    # 4. Contoh visualisasi: 2 BAHAYA, 2 WASPADA, 2 AMAN
    contoh = []
    for s in ["BAHAYA", "WASPADA", "AMAN"]:
        contoh += ringkas[ringkas.status == s].sort_values("jumlah_objek", ascending=False).index[:2].tolist()
    for nama in contoh:
        status, teks = visualisasi(nama, df[df.gambar == nama], os.path.join(FOLDER_OUTPUT, "visualisasi"))
        print(f"{nama}: {teks}")

    # 5. Grafik ringkasan
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    df.zona.value_counts().plot.bar(ax=ax[0], color="#4c72b0")
    ax[0].set_title("Jumlah objek per zona"); ax[0].set_ylabel("objek")
    ringkas.status.value_counts().reindex(["AMAN", "WASPADA", "BAHAYA"]).plot.bar(
        ax=ax[1], color=["#2ca02c", "#ff9f1c", "#d62728"])
    ax[1].set_title("Status peringatan per gambar"); ax[1].set_ylabel("gambar")
    for a in ax:
        a.tick_params(axis="x", rotation=0)
    fig.tight_layout()
    fig.savefig(os.path.join(FOLDER_OUTPUT, "grafik_ringkasan.png"), dpi=150)
    print("\nSelesai. Hasil di folder", FOLDER_OUTPUT)


if __name__ == "__main__":
    main()
