# Dashboard SARIMAX Harga Cabai Rawit

```
pip install -r requirements.txt
streamlit run app.py
```

Data sendiri: CSV/XLSX berisi kolom tanggal, target (Y), dan eksogen (X), interval teratur, tanpa nilai kosong.
Perhitungan mengikuti notebook: OLS dua tahap (AR(4)+X, lalu p 1-2 dan q 0-2), model terbaik dipilih dari AIC.
