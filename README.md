# Eksperimen_SML_Nama-siswa

Repository kriteria 1 untuk eksperimen dan preprocessing dataset **Predict Students' Dropout and Academic Success** (UCI Machine Learning Repository).

Dataset berisi 4424 baris dan 36 fitur akademik/demografis/sosio-ekonomi mahasiswa. Target klasifikasi dibuat biner dari kolom `Target` asli: `Dropout` -> `1`, `Enrolled`/`Graduate` -> `0`.

Sumber dataset: https://archive.ics.uci.edu/dataset/697/predict+students+dropout+and+academic+success

Struktur utama:

- `students_dropout_raw/data.csv`: dataset raw dari UCI Machine Learning Repository.
- `preprocessing/Eksperimen_rendra.ipynb`: notebook eksperimen manual (EDA + preprocessing).
- `preprocessing/automate_rendra.py`: otomasi preprocessing untuk target Skilled.
- `preprocessing/students_dropout_preprocessing/students_dropout_preprocessed.csv`: dataset siap latih.

Jalankan otomasi:

```bash
python preprocessing/automate_rendra.py \
  --input students_dropout_raw/data.csv \
  --output preprocessing/students_dropout_preprocessing
```
