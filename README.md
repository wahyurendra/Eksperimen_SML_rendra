# Eksperimen_SML_Nama-siswa

Repository kriteria 1 untuk eksperimen dan preprocessing dataset Wine Quality Red.

Struktur utama:

- `winequality_raw/winequality-red.csv`: dataset raw dari UCI Machine Learning Repository.
- `preprocessing/Eksperimen_rendra.ipynb`: notebook eksperimen manual.
- `preprocessing/automate_rendra.py`: otomasi preprocessing untuk target Skilled.
- `preprocessing/winequality_preprocessing/winequality_preprocessed.csv`: dataset siap latih.

Jalankan otomasi:

```bash
python preprocessing/automate_rendra.py \
  --input winequality_raw/winequality-red.csv \
  --output preprocessing/winequality_preprocessing
```
