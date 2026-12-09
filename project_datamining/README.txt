CARA MENJALANKAN (Project Data Mining - Kelompok Kelas #21)

1. Ekstrak ZIP ini ke folder, misalnya: D:\project_datamining
2. Buka VS Code > File > Open Folder > pilih folder project_datamining
3. Buka Terminal (Terminal > New Terminal), lalu jalankan berurutan:
   pip install -r requirements.txt
   python gabung_data.py
   python train.py --data data/dataset.csv --target TPT
   streamlit run app.py

Folder data/   : file CSV dari BPS dan dataset.csv (hasil gabungan)
Folder output/ : hasil model, grafik, dan tabel evaluasi (untuk laporan)
