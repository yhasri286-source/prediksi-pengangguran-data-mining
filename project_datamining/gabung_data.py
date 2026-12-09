"""
gabung_data.py - menggabungkan file CSV BPS (seluruh kabupaten/kota Indonesia)
menjadi satu file data/dataset.csv (1 baris = 1 kabupaten/kota).

Letakkan file CSV BPS di folder data/ lalu jalankan:  python gabung_data.py
Nama file dikenali dari kata kuncinya (lihat dict FILE di bawah).
Fitur tambahan (opsional) akan otomatis ikut jika file-nya ada di folder data/:
  - IPM kab/kota (kata kunci: 'Indeks_Pembangunan_Manusia')
  - Kepadatan kab/kota seluruh Indonesia (kata kunci: 'Kepadatan' dan 'Kabupaten')
"""
import glob
import os
import re

import pandas as pd

DATA = "data"


def cari(*kata, tanpa=()):
    for f in sorted(glob.glob(os.path.join(DATA, "*.csv"))):
        n = os.path.basename(f).lower()
        if all(k.lower() in n for k in kata) and not any(t.lower() in n for t in tanpa):
            return f
    return None


def baca(path, kolom):
    """Baca tabel BPS: header 3-4 baris, provinsi = HURUF KAPITAL, lalu kab/kota."""
    raw = pd.read_csv(path, encoding="utf-8-sig", header=None, dtype=str)
    # baris data = baris pertama yang kolom ke-2 berupa angka / '-'
    def is_data(row):
        v = str(row.iloc[1]).strip()
        return v == "-" or v.replace(".", "", 1).replace("-", "", 1).isdigit()
    mulai = next(i for i, r in raw.iterrows() if is_data(r))
    d = raw.iloc[mulai:, : 1 + len(kolom)].copy()
    d.columns = ["nama"] + kolom
    rows, prov = [], None
    for _, r in d.iterrows():
        nama = str(r["nama"]).strip()
        if nama.upper() == "INDONESIA":
            break
        if nama in ("", "nan"):
            continue
        if nama.isupper():          # baris provinsi
            prov = nama
            continue
        rows.append({"provinsi": prov or "", "kabkota": nama,
                     **{k: pd.to_numeric(r[k], errors="coerce") for k in kolom}})
    return pd.DataFrame(rows)


def norm(n):
    """Samakan penulisan nama wilayah antar file BPS."""
    n = str(n).lower().replace("kep.", "kepulauan").replace("makasar", "makassar")
    return re.sub(r"[^a-z0-9]", "", n)


def varian(n):
    """'Toba Samosir / Toba' -> dua varian nama."""
    return {norm(p) for p in str(n).split("/") if p.strip()}


def gabung(df, src):
    """Gabungkan src ke df: cocokkan (provinsi+nama) dulu; jika gagal, nama saja (jika unik)."""
    kol = [c for c in src.columns if c not in ("provinsi", "kabkota")]
    exact, byname, dup = {}, {}, set()
    for _, r in src.iterrows():
        for v in varian(r["kabkota"]):
            exact[(r["provinsi"].upper(), v)] = r[kol].tolist()
            if v in byname:
                dup.add(v)
            byname[v] = r[kol].tolist()
    hasil = []
    for _, r in df.iterrows():
        val = None
        for v in varian(r["KabKota"]):
            val = exact.get((r["Provinsi"].upper(), v))
            if val is None and v not in dup:
                val = byname.get(v)
            if val is not None:
                break
        hasil.append(val if val is not None else [float("nan")] * len(kol))
    return pd.concat([df.reset_index(drop=True),
                      pd.DataFrame(hasil, columns=kol)], axis=1)


def main():
    f_tpt = cari("pengangguran_terbuka")
    f_tpak = cari("partisipasi_angkatan_kerja", "jenis_kelamin")
    f_mis = cari("penduduk_miskin")
    f_rls = cari("rata-rata_lama_sekolah")
    assert all([f_tpt, f_tpak, f_mis, f_rls]), "File wajib belum lengkap di folder data/"

    # dasar: TPT (target) + nama wilayah
    tpt = baca(f_tpt, ["TPT_L", "TPT_P", "TPT"])
    tpt["Provinsi"] = tpt["provinsi"]; tpt["KabKota"] = tpt["kabkota"]
    df = tpt[["provinsi", "kabkota", "TPT"]].rename(
        columns={"provinsi": "Provinsi", "kabkota": "KabKota"})

    tpak = baca(f_tpak, ["TPAK_Laki", "TPAK_Perempuan"])
    mis = baca(f_mis, ["Kemiskinan"])
    rls = baca(f_rls, ["Rata_Lama_Sekolah"])
    for t in (tpak, mis, rls):
        df = gabung(df, t)

    f_ipm = cari("indeks_pembangunan_manusia")
    if f_ipm:
        df = gabung(df, baca(f_ipm, ["IPM"]))
    f_pad = cari("kepadatan", "kabupaten", tanpa=("provinsi",))
    if f_pad:
        df = gabung(df, baca(f_pad, ["Kepadatan"]))

    print("Jumlah kab/kota :", len(df))
    print("Data kosong per kolom:\n", df.isna().sum())
    os.makedirs(DATA, exist_ok=True)
    df.to_csv(os.path.join(DATA, "dataset.csv"), index=False)
    print("Tersimpan: data/dataset.csv")


if __name__ == "__main__":
    main()
