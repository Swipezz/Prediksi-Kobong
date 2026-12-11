
## INFORMASI PROYEK

**Judul Proyek:**  
Prediksi Resiko Titik Api Harian Untuk Peringatan Dini Karhutla Di Sumatra Dan Kalimantan

**Nama Mahasiswa:**

Adam Noverian

Fachrozzi Rizky Wibowo

**NIM:**

244311033

244311041

**Program Studi:**
Teknologi Rekayasa Perangkat Lunak

**Mata Kuliah:**
Data Science

**Dosen Pengampu:**
Gus nanang syaifuddiin, S.Kom., M.Kom.

**Tahun Akademik:**
2026 / Semester 5

**Link GitHub Repository:**
https://github.com/Swipezz/Prediksi-Kobong

**Link Video Pembahasan:**

**SDG yang Dipilih:**
SDG 13 – Climate Action

**Target SDG yang Relevan:**
SDG 15 - Life on Land



## 0. KERANGKA ML LIFECYCLE (L-M-O-P)

Laporan ini disusun mengikuti **ML Lifecycle** yang terdiri dari empat tahap berulang (iteratif):

| Tahap | Singkatan | Inti Pertanyaan | Bagian Laporan |
|-------|-----------|-----------------|----------------|
| **Learning Problem** | **L** | Apa target, objective, dan datanya? | Bab 2, 3, 4, 5 |
| **Model Design** | **M** | Model family/arsitektur apa, hypothesis space, dan inductive bias/asumsi apa? | Bab 6 (6.x.1 – 6.x.3) |
| **Optimization** | **O** | Bagaimana model dilatih: loss, optimizer, tuning, regularisasi, konvergensi? | Bab 6 (6.x.4 – 6.x.6) |
| **Predict & Evaluate** | **P** | Seberapa baik prediksi model berdasarkan metrik evaluasi? | Bab 7 |

```
   L (Learning Problem) ──► M (Model Design) ──► O (Optimization) ──► P (Predict & Evaluate)
          ▲                                                                   │
          └─────────────── iterasi / perbaikan berdasarkan hasil evaluasi ────┘
```

**Catatan untuk mahasiswa:** Setiap bagian diberi label **[L]**, **[M]**, **[O]**, atau **[P]**. Pastikan Anda dapat menjelaskan keterkaitan antar tahap, misalnya bagaimana hasil **P** mendorong perbaikan pada **L/M/O** (Bab 7.5).

---

## 1. LEARNING OUTCOMES
Pada proyek ini, mahasiswa diharapkan dapat:
1. **[L]** Mengidentifikasi masalah nyata dari **ide sendiri** yang selaras dengan salah satu tujuan **SDGs** ([Agenda 2030 – sdgs.un.org/2030agenda](https://sdgs.un.org/2030agenda)), lalu merumuskan problem statement (target, objective, data) secara jelas
2. **[L]** Melakukan analisis dan eksplorasi data (EDA) secara komprehensif (**OPSIONAL**)
3. **[L]** Melakukan data preparation yang sesuai dengan karakteristik dataset
4. **[M]** Merancang tiga model machine learning dengan justifikasi hypothesis space dan inductive bias (**WAJIB**):
   - Model baseline
   - Model machine learning / advanced
   - Model deep learning (**WAJIB**)
5. **[O]** Mengoptimasi model secara sistematis (loss function, optimizer, hyperparameter tuning, regularisasi)
6. **[P]** Menggunakan metrik evaluasi yang relevan dengan jenis tugas ML dan menganalisis hasilnya
7. Melaporkan hasil eksperimen secara ilmiah dan sistematis
8. Mengunggah seluruh kode proyek ke GitHub (**WAJIB**)
9. Menerapkan prinsip software engineering dalam pengembangan proyek

---

## 2. PROJECT OVERVIEW  **[L]**

### 2.1 Latar Belakang
Kebakaran hutan dan lahan (karhutla) merupakan permasalahan lingkungan yang sering terjadi di Sumatra dan Kalimantan. Dampaknya meliputi kerusakan ekosistem, pencemaran udara, dan gangguan kesehatan masyarakat. Salah satu faktor yang berkaitan dengan risiko kebakaran adalah suhu udara yang tinggi dan dapat mempercepat pengeringan vegetasi (Aflahah et al., 2019).

Proyek ini bertujuan membangun model machine learning untuk memprediksi risiko kemunculan titik api harian menggunakan data hotspot NASA FIRMS dan suhu udara Open-Meteo Historical Weather (ERA5). Hasil prediksi diharapkan dapat mendukung peringatan dini dan mitigasi karhutla, sekaligus berkontribusi pada SDG 13 (Climate Action) dan SDG 15 (Life on Land).

Referensi:Aflahah, E., et al. (2019). Pendugaan hotspot sebagai indikator kebakaran hutan di Kalimantan berdasarkan faktor iklim. Jurnal Pengelolaan Sumberdaya Alam dan Lingkungan, 9(2), 405–418. https://doi.org/10.29244/jpsl.9.2.405-418

### 2.2 Keterkaitan dengan SDGs (WAJIB)

Ide proyek **berasal dari mahasiswa** dan harus selaras dengan **salah satu** dari 17 Sustainable Development Goals (daftar dan contoh inspirasi ada di Lampiran A).

| Komponen | Pertanyaan Panduan | Jawaban Anda |
|----------|--------------------|--------------|
| **SDG yang dipilih** | Goal nomor berapa dan apa namanya? | [ 	SDG 13 – Climate Action (Penanganan Perubahan Iklim). ] |
| **Target SDG** | Target (misal 3.4, 13.1) mana yang paling relevan? | [ Target 15.3: Memerangi penggurunan, memulihkan lahan dan tanah yang terdegradasi, serta berupaya mencapai kondisi lahan yang bebas dari degradasi, termasuk melalui upaya pencegahan dan deteksi dini kebakaran hutan dan lahan (karhutla). ] |
| **Masalah nyata** | Masalah konkret apa yang diangkat? Siapa yang terdampak? | [ 	Karhutla di Sumatra dan Kalimantan yang menyebabkan kerusakan hutan, pencemaran udara, dan gangguan kesehatan masyarakat. ] |
| **Peran ML** | Mengapa ML/DL cocok? Apa keputusan atau proses yang dibantu? | [ 	Machine Learning digunakan untuk mempelajari pola hotspot dan suhu udara guna memprediksi risiko kemunculan titik api harian sebagai pendukung peringatan dini. ] |
| **Indikator kontribusi** | Bagaimana hasil model berkontribusi pada target SDG (langsung/tidak langsung)? | [ Menghasilkan prediksi risiko berdasarkan lokasi dan tanggal sehingga wilayah berpotensi kebakaran dapat diidentifikasi lebih awal. ] |
| **Pertimbangan etika** | Risiko bias, privasi, atau dampak salah prediksi? | [ Prediksi dapat menghasilkan kesalahan sehingga tidak boleh menjadi satu-satunya dasar pengambilan keputusan. Data satelit juga memiliki keterbatasan deteksi dan cakupan. ] |

**Sumber ide:**

Ide proyek berasal dari permasalahan karhutla yang berulang di Indonesia, khususnya Sumatra dan Kalimantan, serta kebutuhan akan sistem peringatan dini berbasis data untuk mendukung mitigasi kebakaran hutan dan lahan.

### 2.3 Ringkasan Alur Lifecycle Proyek
Proyek ini dimulai dari tahap Learn (L) dengan mengidentifikasi permasalahan karhutla dan mengumpulkan dataset NASA FIRMS serta Open-Meteo Historical Weather (ERA5). Tahap Model (M) dilakukan melalui preprocessing data, penggabungan dataset, dan pelatihan model Machine Learning. Tahap Operationalize (O) mencakup evaluasi dan penyajian hasil prediksi risiko titik api dalam bentuk visualisasi. Terakhir, tahap Product (P) menghasilkan prototipe sistem peringatan dini. Iterasi dilakukan dengan memperbaiki fitur, parameter, dan model berdasarkan hasil evaluasi agar akurasi prediksi meningkat.

## 3. BUSINESS UNDERSTANDING / PROBLEM UNDERSTANDING  **[L]**

### 3.1 Problem Statements

1. Kebakaran hutan dan lahan (karhutla) sering terjadi tanpa peringatan dini yang akurat, sehingga mitigasi terlambat dilakukan.
2. Data titik api (hotspot) dan cuaca harian (seperti suhu, curah hujan, dan kelembapan) belum dimanfaatkan secara optimal untuk memprediksi potensi karhutla.
3. Diperlukan model machine learning dan deep learning yang dapat mempelajari pola historis cuaca dan hotspot untuk mengidentifikasi hari dengan risiko tinggi kemunculan titik api.
4. Model prediktif harus memiliki akurasi dan recall yang baik agar sistem tidak melewatkan peringatan pada hari-hari rawan karhutla.

### 3.2 Formulasi Learning Problem (WAJIB)

Rumuskan masalah dalam kerangka *Learning Problem*:

| Komponen | Pertanyaan Panduan | Jawaban Anda |
|----------|--------------------|--------------|
| **Target** | Apa yang diprediksi? Jenis tugas (klasifikasi biner/multikelas, regresi, forecasting, clustering, dll.)? | [ Klasifikasi biner. Target yang diprediksi adalah apakah akan terjadi kemunculan titik api (hotspot) pada hari dan wilayah tertentu (1 = Ya/Risiko Tinggi, 0 = Tidak/Risiko Rendah). ] |
| **Objective** | Apa yang dioptimalkan/diminimalkan secara matematis (misal: cross-entropy, MSE)? Metrik keberhasilan utama? | [ Meminimalkan Binary Cross-Entropy Loss. Metrik keberhasilan utama adalah F1-Score dan Recall, karena penting untuk meminimalkan False Negatives (gagal memprediksi kebakaran). ] |
| **Data** | Sumber, ukuran, jenis, dan asumsi tentang data (i.i.d.? distribusi train vs test?) | [ Data merupakan gabungan cuaca harian (Open-Meteo Historical Weather (ERA5)) berukuran 17.226 baris dan 11 kolom, serta data titik api (NASA FIRMS) yang bersifat spatiotemporal (tabular). Diasumsikan data terdistribusi secara Independent and Identically Distributed (i.i.d) untuk model klasifikasi standar, dengan rentang waktu 2019-2026. ] |

### 3.3 Goals


1. Membangun model machine learning untuk memprediksi klasifikasi risiko titik api harian dengan metrik F1-Score minimal 80%.

2. Menggabungkan data cuaca spasial dengan data historis titik api untuk mengekstrak fitur yang paling berpengaruh terhadap karhutla.

3. Membandingkan kinerja tiga arsitektur model: Baseline (Logistic Regression), Advanced (XGBoost/Random Forest), dan Deep Learning (Multilayer Perceptron).

4. Menghasilkan purwarupa sistem peringatan dini karhutla untuk mendukung tindakan mitigasi bencana sesuai dengan SDG 13 (Climate Action).

### 3.4 Solution Approach  **[M]**
#### **Model 1 – Baseline (Decision Tree Classifier)**
Pohon keputusan tunggal dengan pembobotan kelas (class_weight). Dipilih sebagai tolok ukur dasar (baseline) yang cepat, non-parametrik, dan mudah diinterpretasikan aturan pemisahannya.

#### **Model 2 – Advanced ML (Support Vector Machine - Kernel RBF)**
Klasifikasi margin maksimal non-linear dengan kalibrasi probabilitas 5-Fold Cross-Validation (CalibratedClassifierCV) dan class_weight. Dipilih karena mampu memetakan interaksi kompleks antar-variabel iklim dalam ruang berdimensi tinggi.

#### **Model 3 – Deep Learning (Multilayer Perceptron / MLP 128-64-32)**
Jaringan saraf tiruan tabular berbasis PyTorch dengan 3 hidden layer (128 -> 64 -> 32 neuron), aktivasi ReLU, regularisasi Dropout (0.3, 0.3, 0.2), dan fungsi kerugian BCEWithLogitsLoss(pos_weight=9.007) yang dilatih selama 40 epoch.

---

## 4. DATA UNDERSTANDING  **[L]**
### 4.1 Informasi Dataset
**Sumber Dataset:**  
https://open-meteo.com/en/docs/historical-weather-api?bounding_box=52.27,13.16,52.77,13.66&latitude=-3.25,-3.75,-1.75,-2.25,-1.75,-2.75&longitude=105.25,105.75,103.75,114.25,110.25,112.75&timezone=GMT&start_date=2019-01-01&hourly=&daily=precipitation_sum,temperature_2m_max,et0_fao_evapotranspiration,relative_humidity_2m_min,wind_speed_10m_max,vapour_pressure_deficit_max,soil_moisture_0_to_7cm_mean,soil_moisture_7_to_28cm_mean

https://firms.modaps.eosdis.nasa.gov/country/

Deskripsi Dataset:

Dataset 1 – Data Cuaca dan Kondisi Lingkungan (Open-Meteo Historical Weather (ERA5))
- Jumlah baris (rows): 17,226 baris.
- Jumlah kolom (features): 11 kolom.
- Tipe data: Tabular / Spatiotemporal.
- Ukuran dataset: 2.32 MB.
- Format file: CSV.

Dataset 2 – Data Titik Panas Kebakaran (NASA FIRMS VIIRS)
- Jumlah baris (rows): 1,213,145 baris.
- Jumlah kolom (features): 16 kolom.
- Tipe data: Tabular / Spatiotemporal.
- Ukuran dataset: 98.99 MB.
- Format file: CSV.

### 4.2 Deskripsi Fitur

 Dataset 1 – Data Cuaca dan Kondisi Lingkungan (Open-Meteo Historical Weather (ERA5))
| Nama Fitur                   | Tipe Data | Deskripsi                                                                        | Contoh Nilai |
| ---------------------------- | --------- | -------------------------------------------------------------------------------- | ------------ |
| latitude                     | Float     | Garis lintang lokasi pengamatan                                                  | -3.26889     |
| longitude                    | Float     | Garis bujur lokasi pengamatan                                                    | 105.26655    |
| date                         | Datetime  | Tanggal pengamatan data cuaca                                                    | 2019-01-01   |
| precipitation_sum            | Float     | Total curah hujan harian (mm)                                                    | 17.5         |
| temperature_2m_max           | Float     | Suhu udara maksimum pada ketinggian 2 meter (°C)                                 | 29.44613     |
| et0_fao_evapotranspiration   | Float     | Estimasi evapotranspirasi referensi harian (mm)                                  | 3.0486076    |
| relative_humidity_2m_min     | Float     | Kelembapan relatif minimum pada ketinggian 2 meter (%)                           | 75.65432     |
| wind_speed_10m_max           | Float     | Kecepatan angin maksimum pada ketinggian 10 meter (km/jam)                       | 15.408671    |
| vapour_pressure_deficit_max  | Float     | Defisit tekanan uap air maksimum yang menunjukkan tingkat kekeringan udara (kPa) | 0.9968748    |
| soil_moisture_0_to_7cm_mean  | Float     | Rata-rata kelembapan tanah pada kedalaman 0–7 cm (m³/m³)                         | 0.418875     |
| soil_moisture_7_to_28cm_mean | Float     | Rata-rata kelembapan tanah pada kedalaman 7–28 cm (m³/m³)                        | 0.38662496   |

Dataset 2 – Data Titik Panas Kebakaran (NASA FIRMS VIIRS)
| Nama Fitur | Tipe Data   | Deskripsi                                                                           | Contoh Nilai |
| ---------- | ----------- | ----------------------------------------------------------------------------------- | ------------ |
| latitude   | Float       | Garis lintang lokasi terdeteksinya titik panas                                      | -8.25284     |
| longitude  | Float       | Garis bujur lokasi terdeteksinya titik panas                                        | 140.32532    |
| bright_ti4 | Float       | Suhu kecerahan pada kanal inframerah I4 untuk mendeteksi anomali panas (Kelvin)     | 337.87       |
| scan       | Float       | Ukuran piksel pemindaian satelit dalam arah lintasan (km)                           | 0.38         |
| track      | Float       | Ukuran piksel pemindaian satelit dalam arah melintang lintasan (km)                 | 0.36         |
| acq_date   | Date        | Tanggal satelit mendeteksi titik panas                                              | 2022-01-01   |
| acq_time   | Integer     | Waktu akuisisi data dalam format UTC HHMM                                           | 408          |
| satellite  | Categorical | Identitas satelit yang melakukan pengamatan                                         | N20          |
| instrument | Categorical | Instrumen pengamatan yang digunakan satelit                                         | VIIRS        |
| confidence | Categorical | Tingkat keyakinan sistem terhadap hasil deteksi titik panas                         | n            |
| version    | String      | Versi produk data FIRMS                                                             | 2            |
| bright_ti5 | Float       | Suhu kecerahan pada kanal inframerah I5 (Kelvin)                                    | 294.9        |
| frp        | Float       | Fire Radiative Power atau estimasi daya radiasi yang dilepaskan oleh kebakaran (MW) | 2.39         |
| daynight   | Categorical | Penanda waktu deteksi, siang (D) atau malam (N)                                     | D            |
| type       | Integer     | Kategori sumber panas yang terdeteksi oleh satelit                                  | 0            |

Catatan:

- Tipe data yang dicantumkan merupakan tipe data berdasarkan karakteristik masing-masing fitur. Tipe aktual dapat berbeda bergantung pada proses pembacaan file CSV.
- Pada Dataset 2, fitur confidence memiliki kategori n (nominal), l (low), dan h (high) untuk menunjukkan tingkat keyakinan deteksi titik panas.
- Fitur type pada Dataset 2 menunjukkan kategori sumber panas yang terdeteksi satelit, bukan tingkat keparahan kebakaran.
- Kedua dataset akan diintegrasikan berdasarkan kesesuaian tanggal dan kedekatan koordinat geografis. Integrasi ini bertujuan menganalisis hubungan antara kondisi cuaca, kelembapan tanah, dan faktor lingkungan lainnya terhadap kemunculan titik panas di Indonesia.

### 4.3 Kondisi Data

Dataset 1 – Data Cuaca dan Kondisi Lingkungan (ERA5-Land)
- **Missing Values:** Tidak
- **Duplicate Data:** Tidak
- **Outliers:** Ada, OUTLIERS (METODE IQR)
  - precipitation_sum: 615 (3.57%)
  - temperature_2m_max: 574 (3.33%)
  - et0_fao_evapotranspiration: 202 (1.17%)
  - relative_humidity_2m_min: 484 (2.81%)
  - wind_speed_10m_max: 137 (0.80%)
  - vapour_pressure_deficit_max: 652 (3.78%)
  - soil_moisture_0_to_7cm_mean: 31 (0.18%)
- **Imbalanced Data:** Tidak, karena belum memiliki label kelas hotspot
- **Noise:** Tidak
- **Data Quality Issues:** Perbedaan satuan dan resolusi spasial dengan VIIRS perlu diperhatikan
- **Asumsi Data (i.i.d., distribusi train-test, potensi data leakage):** Tidak sepenuhnya i.i.d. karena memiliki keterkaitan waktu dan lokasi. Pembagian data dilakukan secara kronologis untuk menghindari kebocoran informasi.

Dataset 2 – Data Titik Panas Kebakaran (NASA FIRMS VIIRS)
- **Missing Values:** Tidak
- **Duplicate Data:** Tidak
- **Outliers:** Ada, OUTLIERS (METODE IQR)
  - longitude: 51518 (4.25%)
  - bright_ti4: 70809 (5.84%)
  - scan: 28425 (2.34%)
  - bright_ti5: 36279 (2.99%)
  - frp: 103548 (8.54%)
  - type: 91459 (7.54%)
- **Imbalanced Data:** Tidak, karena belum memiliki label
- **Noise:** Tidak
- **Data Quality Issues:** Perbedaan satuan dan resolusi spasial dengan VIIRS perlu diperhatikan
- **Asumsi Data (i.i.d., distribusi train-test, potensi data leakage):** Tidak sepenuhnya i.i.d. karena memiliki keterkaitan waktu dan lokasi. Pembagian data dilakukan secara kronologis untuk menghindari kebocoran informasi.

### 4.4 Exploratory Data Analysis (EDA) - (**OPSIONAL**)

Analisis hubungan fitur–target (Visualisasi 3–6) hanya memakai **data train** (Visualisasi 6 juga memuat validasi); **data test tidak dilihat**. Kode: `notebooks/01_learning_problem_eda.ipynb`.

#### Visualisasi 1: Hotspot bulanan 2018–2023 (musiman & variasi antar-tahun)
![Hotspot bulanan](files/project/reports/figures/fig01_hotspot_bulanan.png)

**Insight:**  
Hotspot sangat musiman: puncaknya selalu Agustus–Oktober (musim kemarau), dan nyaris nol pada Desember–Juni. Intensitas antar-tahun berbeda drastis: 2019 (≈391 ribu deteksi nasional) dan 2023 (≈215 ribu) jauh di atas 2020–2022 (≈50–77 ribu per tahun, tahun basah/La Niña). Di 6 titik studi pola yang sama muncul: kebakaran hanya besar pada 2019 dan 2023. Konsekuensi: (1) fitur kalender/musiman (`doy_sin`, `doy_cos`) layak dibuat; (2) proporsi kelas positif sangat bergantung pada tahun sehingga **ada pergeseran distribusi antar-tahun** — split acak akan menutupi masalah ini, sehingga dipakai split kronologis.

#### Visualisasi 2: Sebaran spasial hotspot dan posisi 6 titik studi

![Peta hotspot dan titik studi](files/project/reports/figures/fig02_peta_hotspot_titik.png)

**Insight:**  
Keenam titik berada di pulau Sumatra bagian selatan (L1–L3) dan Kalimantan (L4–L6) — dua kawasan dengan konsentrasi hotspot tertinggi di Indonesia pada peta (sel merah tua), sesuai dengan kawasan lahan gambut/lahan kering rawan karhutla. L2 dan L3 hanya berjarak ≈74 km sehingga buffer 25 km tidak saling tumpang tindih (label tiap titik independen). Model yang dilatih pada data ini hanya mewakili 6 lokasi tersebut; generalisasi ke lokasi lain **tidak** diuji (keterbatasan yang dicatat).

#### Visualisasi 3: Peluang hotspot besok menurut bulan dan lokasi (train)

![Heatmap bulan x lokasi](files/project/reports/figures/fig03_heatmap_bulan_lokasi.png)

**Insight:**  
Ada musim api yang jelas: rata-rata proporsi hari ber-hotspot naik dari ≈2–5% (Jan–Jun) menjadi ≈15% (Jul), 22% (Agu), 27% (Sep), 16% (Okt), 13% (Nov), lalu turun lagi di Des. Puncak Sumatra Selatan (L2, L3) bergeser ke September–Oktober (hingga 0,29–0,33), sedangkan Kalimantan (L4–L6) memuncak Agustus–September. L1 (Jambi) berbeda: api muncul sepanjang tahun (6–25%) sehingga relatif sulit dibedakan dari musimnya saja. Catatan: angka ini dihitung dari data train yang didominasi tahun 2019, sehingga level absolutnya bias ke tahun api besar.

#### Visualisasi 4: Fitur kunci menurut kelas target (train)

![Boxplot fitur vs target](files/project/reports/figures/fig04_boxplot_fitur_vs_target.png)

**Insight:**  
Hari sebelum ada hotspot (kelas 1) memiliki kelembapan tanah 7–28 cm lebih rendah (median 0,31 vs 0,42), VPD lebih tinggi (2,01 vs 1,28 kPa), hujan 30 hari jauh lebih sedikit (median 77,5 vs 260 mm) dan lebih banyak hari kering berturut-turut. Fitur riwayat hotspot paling tajam memisahkan kelas: median hotspot 7 hari terakhir ≈ 0 untuk kelas 0 tetapi ≈ 24 untuk kelas 1, dan hari sejak hotspot terakhir median 31 vs 0. Artinya prediksi sebagian besar berasal dari **persistensi** (api hari ini → api besok) ditambah sinyal kekeringan; Minggu 3 perlu ablation (dengan vs tanpa fitur riwayat) agar kontribusi cuaca sendiri terukur.

#### Visualisasi 5: Korelasi Spearman antar fitur (train)

![Korelasi Spearman](files/project/reports/figures/fig05_korelasi_spearman.png)

**Insight:**  
Korelasi tertinggi dengan target: `hs_count` (0,61), `hs_count_7d` (0,51), `hs_days_since_last` (−0,40), `precip_sum_30d` (−0,37), `water_deficit_14d` (0,36). Banyak fitur redundan: RH minimum vs VPD (|ρ| = 0,99), curah hujan 14 hari vs defisit air (0,996), hotspot 7 hari vs FRP 7 hari (0,996), dan kelembapan tanah dua lapisan (0,98). Multikolinearitas ini tidak merusak model berbasis pohon tetapi membuat koefisien regresi logistik tidak stabil dan membuang kapasitas MLP; karena itu dilakukan seleksi fitur berbasis korelasi (ambang |ρ| > 0,97) **yang dihitung hanya pada train** di notebook 02.

#### Visualisasi 6: Distribusi kelas per tahun dan per lokasi

![Kelas per tahun dan lokasi](files/project/reports/figures/fig06_kelas_per_tahun_lokasi.png)

**Insight:**  
Proporsi target=1 pada train hanya 10,0% (rasio ≈ 9:1), tetapi sangat berbeda antar tahun: 32,0% (2019), 3,1% / 3,7% / 2,9% (2020–2022), dan 20,7% pada validasi 2023. Antar lokasi 7–15% (L1 tertinggi). Jadi (a) kelas positif minoritas → metrik utama PR-AUC/F1, bukan accuracy; (b) distribusi train ≠ validasi: validasi memiliki lebih banyak kelas positif, sehingga skor validasi tidak bisa dibaca sebagai prediksi langsung performa test dan perlu kehati-hatian saat memilih threshold.

---

## 5. DATA PREPARATION  **[L]**

Bagian ini menjelaskan **semua** proses transformasi dan preprocessing data. Artefak preprocessing disimpan pada direktori `data/processed/`, meliputi `dataset_gabungan.csv`, `feature_columns.pkl`, `imputer_medians.pkl`, dan `scaler.pkl`. Hasil transformasi untuk pemodelan disimpan dalam bentuk `X_train_ready.csv`, `X_val_ready.csv`, `X_test_ready.csv`, serta label masing-masing. Eksekusi dan verifikasi dilakukan melalui notebook `colab_rapids_runner.ipynb` dan skrip preprocessing proyek.

**Urutan eksekusi** (sedikit berbeda dari urutan bab, demi mencegah leakage): 5.1 → 5.2 (tanpa parameter yang dipelajari dari data) → **5.4 split** → 5.3 (parameter di-*fit* hanya pada train) → 5.5.

### 5.1 Data Cleaning

```text
Missing Values:
- Pipeline menyediakan artefak imputer_medians.pkl untuk menyimpan nilai median hasil proses imputasi.
- Imputasi menggunakan median agar nilai kosong dapat ditangani sebelum data digunakan oleh model.
- Parameter imputasi disimpan sebagai artefak agar transformasi validation dan test menggunakan nilai yang sama dengan training.
- Nilai median aktual dan jumlah missing value sebelum imputasi tidak ditampilkan pada output Colab yang tersedia.

Duplicates:
- Pemeriksaan dan jumlah duplikat tidak ditampilkan pada output notebook yang diberikan.
- Tidak ada angka penghapusan duplikat yang dapat dipastikan dari log runner.

Noise VIIRS:
- Dataset gabungan disimpan sebagai dataset_gabungan.csv.
- Data tersebut digunakan sebagai sumber pembentukan training, validation, dan test.
- Rincian jumlah baris pada setiap tahap filter VIIRS tidak ditampilkan pada output Colab.

Outliers:
- Penanganan outlier tidak dapat dipastikan hanya dari output runner.
- Artefak scaler.pkl menunjukkan bahwa proses penskalaan fitur dilakukan sebelum data digunakan oleh model.
- Jenis metode penanganan outlier dan jumlah nilai yang terdampak perlu diverifikasi melalui skrip preprocessing.

Konversi tipe & penyelarasan:
- Data gabungan disimpan pada dataset_gabungan.csv.
- Fitur dan label dipisahkan menjadi berkas X dan y untuk masing-masing split.
- Daftar fitur model disimpan pada feature_columns.pkl.
- Dataset akhir yang digunakan model memiliki 10 fitur.
```

**Funnel baris (alasan setiap baris dibuang):**

| Tahap | Baris tersisa | Dibuang |
|---|---:|---:|
| Dataset gabungan (`dataset_gabungan.csv`) | **261.262** | – |
| Training sebelum balancing | **160.615** | – |
| Training setelah balancing | **320.430** | – |
| Validation | **32.487** | – |
| Test | **68.159** | – |
| Total data siap pemodelan | **421.076** | – |

Catatan: jumlah 421.076 merupakan total sampel dari ketiga berkas hasil preprocessing. Training telah melalui balancing, sedangkan validation dan test tetap menggunakan distribusi kelas aslinya.

### 5.2 Feature Engineering

Seluruh fitur yang digunakan model disimpan dalam `feature_columns.pkl`. Berdasarkan output training dan validation pada Google Colab, jumlah fitur yang digunakan untuk pemodelan adalah **10 fitur**.

| Grup | Fitur | Definisi | Alasan |
|---|---|---|---|
| Fitur cuaca dan lingkungan | Termasuk dalam 10 fitur model | Nilai fitur hasil preprocessing dari dataset gabungan | Menggambarkan kondisi lingkungan yang berhubungan dengan risiko hotspot |
| Fitur hasil rekayasa | Termasuk dalam 10 fitur model | Fitur turunan yang telah diproses pada tahap preprocessing | Membantu model menangkap pola yang tidak selalu terlihat dari variabel mentah |
| Riwayat hotspot | Termasuk jika tersedia dalam daftar fitur | Informasi historis hotspot yang telah disiapkan dalam dataset | Menangkap persistensi dan pola kejadian hotspot |

**Total: 10 fitur model.**

Nama dan definisi masing-masing fitur mengikuti urutan yang tersimpan pada `feature_columns.pkl`. Daftar nama fitur tidak ditampilkan pada output runner yang diberikan sehingga tidak dicantumkan satu per satu untuk menghindari ketidaksesuaian dengan input model aktual.

**Feature selection** dilakukan sebelum data siap digunakan oleh model. Daftar fitur terpilih disimpan pada `feature_columns.pkl`. Seluruh model pada eksperimen Colab menggunakan bentuk input yang sama, yaitu 10 fitur. Dimensionality reduction (PCA) tidak ditunjukkan pada output notebook yang tersedia.

**Uji kausalitas (anti-leakage):** output runner tidak menampilkan hasil pengujian pemotongan data berdasarkan tanggal untuk membandingkan fitur. Oleh karena itu, hasil uji kausalitas perlu diverifikasi melalui skrip preprocessing sebelum dinyatakan lolos. Untuk forecasting, fitur yang digunakan harus hanya memuat informasi yang tersedia sampai waktu prediksi dan tidak memasukkan informasi target masa depan.

### 5.3 Data Transformation

**Tabular (deret waktu) — parameter preprocessing disimpan dalam artefak:**

1. **Imputasi:** nilai median disimpan dalam `imputer_medians.pkl`. Artefak ini digunakan untuk mempertahankan konsistensi penanganan missing value pada data yang diproses.
2. **Seleksi fitur:** daftar fitur yang digunakan model disimpan pada `feature_columns.pkl`. Jumlah fitur akhir yang digunakan pada training dan validation adalah 10.
3. **Standardisasi:** parameter penskalaan disimpan dalam `scaler.pkl`. Transformasi dilakukan agar skala fitur lebih sesuai untuk algoritma yang sensitif terhadap perbedaan skala, khususnya SVM dan MLP.
4. **Pemisahan data:** fitur dan label disimpan terpisah dalam berkas `X_train_ready.csv`, `y_train_ready.csv`, `X_val_ready.csv`, `y_val_ready.csv`, `X_test_ready.csv`, dan `y_test_ready.csv`.
5. Implementasi: artefak preprocessing digunakan untuk menghasilkan data siap pemodelan. Hasil akhirnya berupa 10 kolom fitur untuk setiap sampel.

Tokenisasi, augmentasi gambar, dan transformasi khusus data citra tidak relevan karena penelitian menggunakan data tabular.

### 5.4 Data Splitting

**Strategi pembagian data** — menggunakan pembagian berdasarkan waktu agar evaluasi merepresentasikan skenario prediksi terhadap data yang belum pernah dilihat model.

```text
- Training set  : 320.430 samples × 10 fitur (setelah balancing)
                  Proporsi kelas: 50% negatif dan 50% positif.

- Validation set: 32.487 samples × 10 fitur
                  Positif: 54 samples (sekitar 0,166%).

- Test set      : 68.159 samples × 10 fitur
                  Positif: 10 samples (sekitar 0,015%).
                  DIKUNCI untuk evaluasi akhir.

- Total         : 421.076 samples pada berkas hasil preprocessing.
- Jumlah fitur  : 10 fitur.
- Random state  : 42 (sesuai konfigurasi eksperimen).
```

**Mengapa bukan *stratified random split*?** Data merupakan deret waktu spasial. Sampel yang berdekatan dalam waktu dapat memiliki autokorelasi dan fitur historis yang saling berkaitan. Pembagian secara kronologis lebih sesuai dengan skenario penggunaan model, yaitu memprediksi risiko hotspot berdasarkan informasi masa lalu. Distribusi kelas pada validation dan test tetap dilaporkan sesuai kondisi aslinya.

**Diagnostik:** output runner yang tersedia tidak mencantumkan hasil perbandingan split kronologis dengan beberapa pengacakan stratified. Oleh karena itu, hasil diagnostik tersebut tidak dicantumkan sebagai bukti kuantitatif pada bagian ini.

> **Penting:** Test set hanya digunakan pada tahap P (evaluasi akhir). Tuning pada tahap O menggunakan training set melalui 5-Fold Cross-Validation dan validation set untuk membandingkan performa model. Artefak preprocessing, termasuk `imputer_medians.pkl`, `scaler.pkl`, dan `feature_columns.pkl`, disediakan agar proses transformasi konsisten. Pengujian test dilakukan melalui `script/06_evaluasi_test_set.py`.

### 5.5 Data Balancing (jika diperlukan)

**Teknik yang digunakan: balancing pada data training.** Berdasarkan output `05b_dl_training_history.py`, training memiliki 320.430 sampel dengan distribusi positif 50%. Validation dan test tetap menggunakan distribusi kelas aslinya.

```text
Training:
- Total sampel setelah balancing: 320.430
- Kelas negatif: 160.215 (50%)
- Kelas positif: 160.215 (50%)

Validation:
- Total sampel: 32.487
- Kelas positif: 54
- Distribusi kelas: tidak seimbang, dipertahankan sesuai data asli.

Test:
- Total sampel: 68.159
- Kelas positif: 10
- Proporsi positif: sekitar 0,015%.
- Distribusi kelas: dipertahankan sesuai data asli.
```

**Mengapa balancing diterapkan hanya pada training?** (1) Model memerlukan jumlah sampel positif yang memadai agar dapat mempelajari pola kelas hotspot; (2) validation dan test harus mempertahankan distribusi kelas asli agar pengukuran performa lebih mendekati kondisi penggunaan sebenarnya; (3) balancing pada validation atau test dapat menghasilkan evaluasi yang tidak merepresentasikan prevalensi hotspot di lapangan.

Metode balancing spesifik yang menghasilkan 320.430 sampel perlu dipastikan melalui skrip preprocessing. Jumlah akhir menunjukkan bahwa data training telah seimbang, tetapi output runner saja belum cukup untuk memastikan apakah proses tersebut menggunakan SMOTE, undersampling, atau kombinasi metode lain.

### 5.6 Ringkasan Data Preparation

| # | Langkah | **Apa** | **Mengapa** | **Bagaimana** |
|---|---|---|---|---|
| 1 | Penyelarasan data | Dataset cuaca dan hotspot digabungkan dalam `dataset_gabungan.csv` | Menyatukan sumber data untuk pemodelan | Dataset gabungan |
| 2 | Verifikasi kualitas | Pemeriksaan missing value dan duplikat | Menjaga kualitas data sebelum training | Skrip preprocessing |
| 3 | Penanganan missing value | Nilai kosong ditangani menggunakan median | Menghindari nilai kosong pada input model | `imputer_medians.pkl` |
| 4 | Outlier | Penanganan mengikuti pipeline preprocessing | Mengurangi pengaruh nilai ekstrem jika diperlukan | Perlu verifikasi skrip preprocessing |
| 5 | Label & agregasi | Fitur dan target dipisahkan | Memastikan input dan label tersedia untuk supervised learning | Berkas X dan y |
| 6 | Feature engineering | Fitur hasil pengolahan data digunakan sebagai input | Menangkap pola cuaca dan hotspot | Dataset gabungan |
| 7 | Seleksi fitur | 10 fitur digunakan oleh model | Menyamakan dimensi input seluruh model | `feature_columns.pkl` |
| 8 | Transformasi | Fitur diskalakan | Menyesuaikan skala input model | `scaler.pkl` |
| 9 | Split data | Training 320.430, validation 32.487, test 68.159 sampel | Memisahkan pelatihan, pemilihan model, dan evaluasi akhir | Berkas X dan y setiap split |
| 10 | Balancing | Training memiliki 50% kelas positif dan 50% kelas negatif | Mengatasi ketidakseimbangan kelas pada training | Metode sesuai skrip preprocessing |
| 11 | Penyimpanan artefak | Dataset dan parameter preprocessing disimpan | Menjaga konsistensi eksperimen dan inferensi | Direktori `data/processed/` |
| 12 | Data siap pemodelan | 10 fitur untuk setiap sampel | Menyamakan input Decision Tree, SVM, dan MLP | `X_train_ready.csv`, `X_val_ready.csv`, `X_test_ready.csv` |
---

## 6. MODELING  **[M + O]**

### 6.1 Model 1 — Baseline Model

#### 6.1.1 Deskripsi Model  **[M]**

**Nama Model:** Decision Tree Classifier (RAPIDS cuML, dijalankan di GPU melalui `RandomForestClassifier` dengan `n_estimators=1`).

**Teori Singkat:**  
Decision Tree merupakan algoritma supervised learning yang memisahkan data secara rekursif berdasarkan ambang nilai fitur, misalnya \(x_j \leq threshold\), untuk membentuk node-node yang lebih homogen terhadap kelas target. Kriteria pemisahan yang umum adalah Gini Impurity. Pertumbuhan pohon dapat dikendalikan melalui parameter seperti kedalaman maksimum dan jumlah sampel minimum per daun.

**Alasan Pemilihan:**  
Decision Tree dipilih sebagai baseline karena proses pelatihannya relatif cepat. Pada eksperimen ini, 5-Fold Cross-Validation selesai dalam **6,10 detik di GPU NVIDIA Tesla T4**. Model mampu menangkap hubungan non-linear antara variabel cuaca dan hotspot tanpa mengasumsikan hubungan linear. Selain itu, aturan pemisahan berbasis ambang relatif mudah diinterpretasikan.

#### 6.1.2 Hypothesis Space & Inductive Bias  **[M]**

- **Model family / arsitektur:** pohon keputusan biner tunggal yang diimplementasikan menggunakan `RandomForestClassifier` dengan `n_estimators=1`.
- **Hypothesis space:** fungsi klasifikasi piecewise-constant yang membagi ruang 10 fitur melalui aturan ambang pada setiap fitur.
- **Inductive bias / asumsi:** hubungan fitur–target dapat direpresentasikan melalui rangkaian aturan ambang. Pemisahan node dilakukan secara greedy berdasarkan penurunan impurity.
- **Implikasi terhadap dataset:** pohon dapat menangkap pola ambang pada fitur cuaca dan lingkungan. Namun, pohon yang terlalu dalam berpotensi menghafal data training, terutama karena data training telah diseimbangkan. Hal tersebut dapat menyebabkan perbedaan performa antara CV dan validation.

#### 6.1.3 Implementasi (Ringkas)  **[M]**

Implementasi menggunakan `RandomForestClassifier` dari RAPIDS cuML dengan `n_estimators=1` sebagai simulasi pohon tunggal. Eksperimen dilakukan menggunakan data training berukuran **320.430 × 10** setelah balancing dan validation berukuran **32.487 × 10**. Data training memiliki distribusi kelas 50:50, sedangkan validation mempertahankan distribusi asli dengan 54 sampel positif.

Evaluasi dilakukan menggunakan 5-Fold Cross-Validation pada training set, kemudian model dievaluasi pada validation set. Model disimpan di `models/baseline_decision_tree_rapids.pkl`.

```python
from cuml.ensemble import RandomForestClassifier as cuRF

def make_single_tree(max_depth=16, min_samples_leaf=1, random_state=42):
    """Simulasi Decision Tree tunggal menggunakan cuML RandomForest."""
    return cuRF(
        n_estimators=1,
        bootstrap=False,
        max_features=1.0,
        max_depth=max_depth,
        min_samples_leaf=min_samples_leaf,
        random_state=random_state,
    )

# 5-Fold Stratified Cross-Validation
folds = stratified_kfold_indices(
    y_train,
    n_splits=5,
    random_state=42
)

fold_logs = []

for fold_id, (tr_idx, va_idx) in enumerate(folds, start=1):
    clf = make_single_tree(
        max_depth=16,
        min_samples_leaf=1,
        random_state=42 + fold_id
    )

    clf.fit(X_train[tr_idx], y_train[tr_idx])

    va_proba = cp.asarray(
        clf.predict_proba(X_train[va_idx])
    )[:, 1]

    va_pred = cp.asarray(
        clf.predict(X_train[va_idx])
    )

    res_fold = eval_metrics_gpu(
        f"Fold {fold_id}",
        y_train[va_idx],
        va_pred,
        va_proba
    )

    fold_logs.append(res_fold)

# Pelatihan model baseline final
dt_baseline = make_single_tree(
    max_depth=16,
    min_samples_leaf=1,
    random_state=42
)

dt_baseline.fit(X_train, y_train)

# Evaluasi validation set
y_val_proba = cp.asarray(
    dt_baseline.predict_proba(X_val)
)[:, 1]

y_val_pred = cp.asarray(
    dt_baseline.predict(X_val)
)

# Simpan model
joblib.dump(
    dt_baseline,
    MODELS_DIR / "baseline_decision_tree_rapids.pkl"
)
```

Eksperimen ablation tanpa fitur riwayat hotspot tidak diterapkan karena pipeline yang digunakan pada eksperimen ini memakai 10 fitur dan tidak menampilkan kelompok fitur riwayat hotspot sebagai kelompok terpisah.

#### 6.1.4 Optimization: Objective, Hyperparameter & Regularisasi  **[O]**

Pemilihan percabangan dilakukan dengan meminimalkan impurity pada setiap node. Tuning dilakukan menggunakan 5-Fold Cross-Validation dengan PR-AUC sebagai metrik utama. Eksperimen tuning selesai dalam **2,76 detik**.

```text
- criterion       : gini (default)
- search space    : max_depth dan min_samples_leaf
- Best parameters : {'max_depth': 16, 'min_samples_leaf': 50}
- Best CV PR-AUC  : 0.9850
- OOF PR-AUC      : 0.9857
- Regularisasi    : max_depth=16 dan min_samples_leaf=50
```

Parameter `max_depth` membatasi kedalaman pohon, sedangkan `min_samples_leaf` membatasi jumlah minimum sampel pada setiap daun. Kombinasi tersebut dipilih berdasarkan PR-AUC rata-rata pada 5-Fold Cross-Validation.

#### 6.1.5 Hasil Awal  **[O → P]**

**5-Fold CV baseline (train, selesai 6,10 detik):**

| Fold | Accuracy | Precision | Recall | F1-Score | PR-AUC | ROC-AUC |
| --- | --- | --- | --- | --- | --- | --- |
| 1 | 0.9743 | 0.9523 | 0.9987 | 0.9750 | 0.9758 | 0.9857 |
| 2 | 0.9750 | 0.9551 | 0.9969 | 0.9755 | 0.9795 | 0.9876 |
| 3 | 0.9761 | 0.9573 | 0.9967 | 0.9766 | 0.9782 | 0.9873 |
| 4 | 0.9768 | 0.9576 | 0.9977 | 0.9773 | 0.9802 | 0.9881 |
| 5 | 0.9750 | 0.9553 | 0.9965 | 0.9755 | 0.9792 | 0.9873 |
| **Rata-rata** | **0.9754** | **0.9555** | **0.9973** | **0.9760** | **0.9786** | **0.9872** |

**Evaluasi pada Validation Set (32.487 sampel; 54 positif):**

| Model | Accuracy | Precision | Recall | F1-Score | PR-AUC | ROC-AUC |
| --- | --- | --- | --- | --- | --- | --- |
| Baseline DT (script 03) | 0.9528 | 0.0232 | 0.6667 | 0.0448 | 0.0416 | 0.8111 |
| Baseline DT sebelum tuning (script 04) | 0.9885 | 0.0324 | 0.2037 | 0.0558 | 0.0069 | 0.5966 |
| Tuned DT (max_depth=16, min_samples_leaf=50) | 0.9465 | 0.0216 | 0.7037 | 0.0419 | 0.0418 | 0.8762 |


**Confusion Matrix baseline (script 03):**

|  | Prediksi Negatif | Prediksi Positif |
| :-- | :-: | :-: |
| **Aktual Negatif** | 30.916 (TN) | 1.517 (FP) |
| **Aktual Positif** | 18 (FN) | 36 (TP) |

**Confusion Matrix Tuned DT:**

|  | Prediksi Negatif | Prediksi Positif |
| :-- | :-: | :-: |
| **Aktual Negatif** | 30.712 (TN) | 1.721 (FP) |
| **Aktual Positif** | 16 (FN) | 38 (TP) |

**Analisis Awal:**  
Hasil 5-Fold CV baseline menunjukkan PR-AUC rata-rata 0,9786 dan ROC-AUC 0,9872. Namun, pada validation set PR-AUC turun menjadi 0,0416 dan precision hanya 0,0232. Perbedaan ini menunjukkan bahwa performa pada data training yang telah diseimbangkan belum mencerminkan kemampuan generalisasi pada data dengan distribusi kelas asli.

Pada validation set, model mendeteksi 36 dari 54 hotspot dengan 1.517 false positive. Dengan demikian, recall mencapai 0,6667, tetapi precision hanya 2,32%. Accuracy sebesar 0,9528 juga perlu ditafsirkan secara hati-hati karena kelas positif sangat jarang ditemukan pada validation set.

Tuning menghasilkan PR-AUC validation 0,0418 dan recall 0,7037, sedikit lebih tinggi daripada baseline script 03. Namun, precision turun menjadi 0,0216 dan false positive meningkat menjadi 1.721. Hasil tersebut menunjukkan bahwa tuning meningkatkan jumlah hotspot yang terdeteksi, tetapi belum berhasil mengurangi alarm palsu secara berarti.

---

### 6.2 Model 2 — ML / Advanced Model

#### 6.2.1 Deskripsi Model  **[M]**

**Nama Model:** Support Vector Machine (SVM) dengan Kernel Radial Basis Function (RBF), RAPIDS cuML SVC (GPU), dengan keluaran probabilitas.

**Teori Singkat:**  
SVM mencari hyperplane yang memaksimalkan margin antarkelas. Kernel RBF memungkinkan model membentuk batas keputusan non-linear dengan memetakan data ke ruang fitur berdimensi lebih tinggi. Parameter C mengatur penalti terhadap kesalahan klasifikasi, sedangkan gamma mengatur jangkauan pengaruh setiap titik pada kernel. Probabilitas keluaran digunakan untuk pemeringkatan risiko dan perhitungan PR-AUC serta ROC-AUC.

**Alasan Pemilihan:**  
SVM RBF dipilih untuk menguji apakah batas keputusan non-linear dapat meningkatkan pemisahan kelas dibandingkan Decision Tree. Model ini sesuai untuk menguji hubungan kompleks antarvariabel cuaca dan lingkungan yang tidak harus bersifat linear.

**Keunggulan:**

- Mampu menangkap pola non-linear pada data tabular.
- Menghasilkan ROC-AUC validation sebesar 0,9382 pada eksperimen baseline.
- Recall validation mencapai 0,8704 pada threshold 0,50 sehingga mampu mendeteksi sebagian besar sampel hotspot.

**Kelemahan:**

- Waktu pelatihan lebih lama dibandingkan Decision Tree. 5-Fold CV baseline membutuhkan 161,99 detik.
- Precision validation sangat rendah, yaitu 0,0140 pada eksperimen baseline.
- PR-AUC validation sebesar 0,0180 menunjukkan bahwa pemeringkatan kelas positif masih memiliki keterbatasan.
- Performa sensitif terhadap pemilihan hyperparameter C dan gamma.

#### 6.2.2 Hypothesis Space & Inductive Bias  **[M]**

- **Model family / arsitektur:** kernelized maximum-margin classifier dengan kernel RBF.
- **Hypothesis space:** fungsi keputusan non-linear yang merupakan kombinasi fungsi kernel Gaussian terhadap support vectors.
- **Inductive bias / asumsi:** observasi yang berdekatan di ruang fitur cenderung memiliki kelas yang sama. Kelancaran batas keputusan diatur oleh parameter gamma, sedangkan C mengatur toleransi terhadap kesalahan klasifikasi.
- **Perbandingan dengan baseline (validation):** ROC-AUC SVM sebesar 0,9382 lebih tinggi daripada Decision Tree sebesar 0,8111. Recall SVM sebesar 0,8704 juga lebih tinggi daripada Decision Tree sebesar 0,6667. Namun, precision SVM sebesar 0,0140 lebih rendah daripada Decision Tree sebesar 0,0232. PR-AUC SVM sebesar 0,0180 juga lebih rendah daripada Decision Tree sebesar 0,0416. Dengan demikian, SVM lebih baik dalam menjaring hotspot berdasarkan recall dan ROC-AUC, tetapi menghasilkan lebih banyak alarm palsu relatif terhadap jumlah prediksi positif yang benar.

#### 6.2.3 Implementasi (Ringkas)  **[M]**

Implementasi menggunakan `SVC` kernel RBF dari RAPIDS cuML pada `script/03_model_design_advanced_ml.py`. Data training yang digunakan berukuran 320.430 × 10, sedangkan validation berukuran 32.487 × 10. 5-Fold Cross-Validation baseline menghasilkan rata-rata PR-AUC 0,9490 dengan waktu komputasi 161,99 detik.

Model baseline disimpan di `models/advanced_svm_rbf_5fold_rapids.pkl`. Tuning dilakukan pada `script/04_tuning_advanced_ml.py`, dengan model hasil tuning disimpan di `models/tuned_svm_rbf_5fold_rapids.pkl`.

```python
from cuml.svm import SVC

# 5-Fold Stratified Cross-Validation
folds = stratified_kfold_indices(
    y_train,
    n_splits=5,
    random_state=42
)

svm_cv_prauc = []

for fold_id, (tr_idx, va_idx) in enumerate(folds):
    svc = SVC(
        kernel="rbf",
        C=1.0,
        gamma="scale",
        probability=True,
        cache_size=1024,
        random_state=42 + fold_id,
    )

    svc.fit(X_train[tr_idx], y_train[tr_idx])

    va_proba = cp.asarray(
        svc.predict_proba(X_train[va_idx])
    )[:, 1]

    svm_cv_prauc.append(
        pr_auc_gpu(y_train[va_idx], va_proba)
    )

# Pelatihan model SVM final menggunakan seluruh data train
svm_full = SVC(
    kernel="rbf",
    C=1.0,
    gamma="scale",
    probability=True,
    cache_size=1024,
    random_state=42
)

svm_full.fit(X_train, y_train)

# Evaluasi validation set
y_val_proba_svm = cp.asarray(
    svm_full.predict_proba(X_val)
)[:, 1]

y_val_pred_svm = (
    y_val_proba_svm >= 0.5
).astype(cp.int32)

# Simpan model
joblib.dump(
    svm_full,
    MODELS_DIR / "advanced_svm_rbf_5fold_rapids.pkl"
)
```

#### 6.2.4 Optimization: Hyperparameter Tuning  **[O]**

Tuning menggunakan grid search dengan 5-Fold Cross-Validation dan PR-AUC sebagai skor utama. Ruang pencarian terdiri dari tiga nilai C dan tiga nilai gamma, sehingga menghasilkan sembilan kombinasi eksperimen.

- C: [0.5, 1.0, 5.0]
- gamma: ['scale', 0.01, 0.05]

| C | Gamma | CV PR-AUC |
| :-: | :-: | :-: |
| 0.5 | scale | 0.9440 |
| 0.5 | 0.01 | 0.9372 |
| 0.5 | 0.05 | 0.9446 |
| 1.0 | scale | 0.9490 |
| 1.0 | 0.01 | 0.9421 |
| 1.0 | 0.05 | 0.9494 |
| 5.0 | scale | 0.9569 |
| 5.0 | 0.01 | 0.9451 |
| 5.0 | 0.05 | 0.9571 |

Kombinasi terbaik adalah **C = 5.0 dan gamma = 0.05**, dengan rata-rata CV PR-AUC sebesar 0,9571. Nilai C tertinggi pada grid terpilih menunjukkan bahwa pencarian lanjutan dengan nilai C yang lebih besar dapat dipertimbangkan, tetapi belum dapat dinyatakan sebagai konfigurasi yang lebih baik tanpa eksperimen tambahan.

**Threshold optimization:** threshold dipilih berdasarkan prediksi Out-of-Fold (OOF) pada data training dengan kriteria F1 tertinggi. Hasil optimasi menghasilkan **threshold 0,72** dengan OOF F1 sebesar 0,9522.

#### 6.2.5 Kontrol Overfitting  **[O]**

Kontrol dilakukan melalui 5-Fold Cross-Validation untuk memilih hyperparameter dan prediksi OOF untuk menentukan threshold. Validation set digunakan untuk mengukur generalisasi model setelah proses tuning.

Hasil menunjukkan bahwa CV PR-AUC meningkat dari 0,9490 pada konfigurasi baseline menjadi 0,9571 setelah tuning. Namun, PR-AUC validation justru berubah dari 0,0180 menjadi 0,0172. Hal ini menunjukkan bahwa peningkatan skor CV tidak otomatis menghasilkan peningkatan performa pada data validation.

Salah satu faktor yang perlu diperhatikan adalah perbedaan distribusi kelas. Data training telah diseimbangkan menjadi 50% kelas positif dan 50% kelas negatif, sedangkan validation mempertahankan distribusi asli dengan hanya 54 sampel positif dari 32.487 sampel. Selain itu, pembagian fold yang tidak memperhitungkan urutan waktu atau lokasi dapat membuat hasil CV terlalu optimistis apabila terdapat ketergantungan antarobservasi.

Oleh karena itu, skor CV perlu ditafsirkan bersama hasil validation. Pemeriksaan lebih lanjut terhadap pembagian fold dan kemungkinan data leakage tetap diperlukan.

#### 6.2.6 Hasil Model  **[O → P]**

**Perbandingan hasil validation set:**

| Metrik | Sebelum Tuning (C=1.0, gamma=scale, th=0.50) | Sesudah Tuning (th=0.50) | Tuning + Optimal Threshold (th=0.72) |
| :-- | :-: | :-: | :-: |
| Accuracy | 0.9009 | 0.9230 | 0.9438 |
| Precision | 0.0141 | 0.0162 | 0.0185 |
| Recall | 0.8519 | 0.7593 | 0.6296 |
| F1-Score | 0.0278 | 0.0318 | 0.0359 |
| PR-AUC | 0.0179 | 0.0172 | 0.0172 |
| ROC-AUC | 0.9382 | 0.9367 | 0.9367 |

**Confusion Matrix (Tuned Model + Optimal Threshold):**

|  | Prediksi Negatif | Prediksi Positif |
| :-- | :-: | :-: |
| **Aktual Negatif** | 30.626 (TN) | 1.807 (FP) |
| **Aktual Positif** | 20 (FN) | 34 (TP) |

**Classification Report** (dibulatkan dari confusion matrix):

| Kelas | Precision | Recall | F1-Score | Support |
| :-- | :-: | :-: | :-: | :-: |
| 0 | 1,00 | 0,94 | 0,97 | 32.433 |
| 1 | 0,02 | 0,63 | 0,04 | 54 |
| Macro Avg | 0,51 | 0,78 | 0,50 | 32.487 |
| Weighted Avg | 1,00 | 0,94 | 0,97 | 32.487 |

**Analisis Hasil:**  
Pada threshold 0,50, tuning meningkatkan precision dari 0,0141 menjadi 0,0162 dan F1 dari 0,0278 menjadi 0,0318. Namun, recall turun dari 0,8519 menjadi 0,7593. Setelah threshold dinaikkan menjadi 0,72, precision meningkat menjadi 0,0185 dan F1 menjadi 0,0359, sedangkan recall turun menjadi 0,6296 atau 34 dari 54 hotspot terdeteksi.

PR-AUC dan ROC-AUC tidak berubah akibat perubahan threshold karena kedua metrik tersebut dihitung dari skor probabilitas, bukan label prediksi pada satu threshold tertentu.

Model tuned dengan threshold 0,72 menghasilkan 1.807 false positive untuk 34 true positive. Artinya, model masih menghasilkan sekitar 53 alarm palsu untuk setiap satu hotspot yang berhasil dideteksi. Dengan demikian, threshold 0,72 meningkatkan keseimbangan precision dan recall dibandingkan konfigurasi tuned pada threshold 0,50, tetapi masalah false positive masih menjadi keterbatasan utama.

---

### 6.3 Model 3 — Deep Learning Model (WAJIB)

#### 6.3.1 Deskripsi Model  **[M]**

**Nama Model:** Multilayer Perceptron (MLP) Arsitektur Piramida 128 – 64 – 32 (PyTorch, CUDA), ensemble 5-Fold.

**(Centang) Jenis Deep Learning:**

- [x] Multilayer Perceptron (MLP) - untuk tabular
- [ ] Convolutional Neural Network (CNN) - untuk image
- [ ] Recurrent Neural Network (LSTM/GRU) - untuk sequential/text
- [ ] Transfer Learning - untuk image
- [ ] Transformer-based - untuk NLP
- [ ] Autoencoder - untuk unsupervised
- [ ] Neural Collaborative Filtering - untuk recommender

**Alasan Pemilihan:**  
Data penelitian berbentuk tabular dengan 10 fitur numerik. MLP dengan tiga hidden layer yang menyempit (128, 64, 32) digunakan untuk mempelajari interaksi non-linear antarfitur cuaca dan lingkungan. Batch Normalization membantu menstabilkan pelatihan, ReLU memberikan kemampuan non-linear, sedangkan Dropout digunakan untuk mengurangi risiko overfitting.

Model dilatih menggunakan GPU dan 5-Fold Cross-Validation. Prediksi akhir menggunakan ensemble lima model fold dengan menghitung rata-rata probabilitas sigmoid.

#### 6.3.2 Arsitektur Model, Hypothesis Space & Inductive Bias  **[M]**

**Inductive bias arsitektur:** MLP tidak mengasumsikan struktur spasial seperti CNN atau hubungan urutan seperti RNN. Seluruh fitur diperlakukan sebagai vektor numerik, kemudian hubungan antarfitur dipelajari melalui transformasi linear bertingkat dengan aktivasi non-linear. Ensemble lima fold digunakan untuk mengurangi varians prediksi.

**Hypothesis space:** fungsi non-linear yang memetakan 10 fitur input menjadi satu nilai logit, dibentuk oleh empat lapisan linear dengan arsitektur 10 → 128 → 64 → 32 → 1.

**Deskripsi Layer** (sesuai kelas `TabularMLP`):

```text
1. Input Layer  : shape (batch_size, 10)

2. Dense Layer 1:
   Linear(10 -> 128) + BatchNorm1d(128)
   + ReLU + Dropout(p=0.3)
   Parameter: 1.664

3. Dense Layer 2:
   Linear(128 -> 64) + BatchNorm1d(64)
   + ReLU + Dropout(p=0.3)
   Parameter: 8.384

4. Dense Layer 3:
   Linear(64 -> 32) + BatchNorm1d(32)
   + ReLU + Dropout(p=0.2)
   Parameter: 2.144

5. Output Layer:
   Linear(32 -> 1)
   Output berupa logit; sigmoid digunakan saat inferensi.
   Parameter: 33

Trainable parameters    : 12.225
Non-trainable (buffer)  : 448
Total parameters        : 12.673
```

#### 6.3.3 Input & Preprocessing Khusus **[M]**

**Input shape:**

- Training: **(320.430, 10)** setelah balancing.
- Validation: **(32.487, 10)** dengan 54 sampel positif.
- Test: **(68.159, 10)** dengan 10 sampel positif.
- Tipe data input: `float32`.

Fitur diproses menggunakan artefak preprocessing dari Bab 5, yaitu `imputer_medians.pkl`, `scaler.pkl`, dan `feature_columns.pkl`.

**Preprocessing khusus untuk DL:**

- Data dimuat ke GPU melalui pipeline RAPIDS dan PyTorch.
- Fitur dikonversi menjadi tensor `torch.float32`.
- Ketidakseimbangan kelas pada training ditangani melalui data training yang telah diseimbangkan.
- Validation dan test tetap mempertahankan distribusi kelas asli agar evaluasi mencerminkan kondisi data sebenarnya.
- Model menghasilkan logit melalui output layer. Fungsi sigmoid digunakan saat mengubah logit menjadi probabilitas untuk inferensi.

#### 6.3.4 Optimization: Konfigurasi Training  **[O]**

**Training Configuration:**

```text
- Framework        : PyTorch
- Optimizer        : Adam
- Learning rate    : 0.001
- Loss function    : BCEWithLogitsLoss
- Metrics          : PR-AUC, ROC-AUC, F1
- Batch size       : 256
- Epochs           : 30 pada eksperimen training history
- Validation       : 5-Fold Cross-Validation pada training
                      dan validation set terpisah
- Regularisasi     : Dropout (0.3, 0.3, 0.2) + BatchNorm
- Device           : CUDA (NVIDIA Tesla T4)
- Ensemble         : Rata-rata probabilitas dari 5 model fold
- Optimal threshold: 0.78 (OOF F1 = 0.9773)
- OOF PR-AUC       : 0.9897
- Model output     : models/dl_mlp_5fold.pt
```

**Eksperimen optimasi (minimal 2 konfigurasi dibandingkan):**

| Eksperimen | Script | Perbedaan konfigurasi | Val PR-AUC awal | Val PR-AUC akhir |
|---|---|---|---:|---:|
| MLP konfigurasi A | `05b_dl_training_history.py` | Learning rate 0,001; batch size 256; dropout 0,3/0,3/0,2 | 0,0743 | 0,0642 |
| MLP konfigurasi B | `05b_dl_training_history.py` | Learning rate 0,0003; batch size 256; dropout 0,3/0,3/0,2 | 0,0814 | 0,0716 |

Kedua konfigurasi dijalankan selama 30 epoch. Hasil menunjukkan bahwa konfigurasi B menghasilkan PR-AUC validation yang lebih tinggi dibandingkan konfigurasi A pada awal maupun akhir training history.

**Hasil pemilihan threshold:**

Threshold dipilih berdasarkan prediksi OOF pada data training. Hasil eksperimen 5-Fold MLP menghasilkan threshold **0,78**, dengan OOF F1 sebesar **0,9773** dan OOF PR-AUC sebesar **0,9897**. Nilai threshold tersebut kemudian digunakan untuk mengevaluasi model pada validation set.

#### 6.3.5 Implementasi (Ringkas)  **[M + O]**

```python
import torch
import torch.nn as nn

class TabularMLP(nn.Module):
    def __init__(self, input_dim: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, 128),
            nn.BatchNorm1d(128),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(128, 64),
            nn.BatchNorm1d(64),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(64, 32),
            nn.BatchNorm1d(32),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(32, 1),
        )

    def forward(self, x):
        return self.net(x)
```

Inferensi menggunakan ensemble lima model fold. Setiap model menghasilkan logit yang diubah menjadi probabilitas melalui sigmoid. Probabilitas dari kelima model kemudian dirata-rata. Prediksi dikategorikan positif apabila probabilitas rata-rata lebih besar atau sama dengan threshold 0,78.

#### 6.3.6 Training Process & Diagnosis Optimasi **[O]**

**Training Time:**  
300,17 detik untuk proses 5-Fold Cross-Validation MLP pada eksperimen terbaru.

**Computational Resource:**  
Google Colab dengan GPU NVIDIA Tesla T4 (15 GB), menggunakan PyTorch CUDA dan RAPIDS cuML.

**Hasil per fold (5-Fold Cross-Validation):**

| Fold | CV PR-AUC | CV ROC-AUC |
| :-: | :-: | :-: |
| 1 | 0.9903 | 0.9935 |
| 2 | 0.9903 | 0.9932 |
| 3 | 0.9896 | 0.9925 |
| 4 | 0.9890 | 0.9926 |
| 5 | 0.9900 | 0.9929 |
| **Rata-rata** | **0.9898** | **0.9929** |

**Training History Visualization:**  
Riwayat training dan validation loss serta metrik per epoch divisualisasikan melalui script `05b_dl_training_history.py`.

- Gambar: `reports/figures/fig_dl_training_history.png`
- Data riwayat training: `reports/dl_history`

**Analisis Training:**

- Hasil 5-Fold CV menunjukkan PR-AUC berada pada rentang 0,9890–0,9903 dan ROC-AUC pada rentang 0,9925–0,9935. Nilai tersebut menunjukkan performa yang stabil antar-fold pada data training yang telah diseimbangkan.
- Meskipun demikian, PR-AUC validation hanya 0,0791. Perbedaan yang besar antara CV dan validation menunjukkan bahwa performa pada data training belum sepenuhnya menggambarkan kemampuan generalisasi model.
- Pada konfigurasi A dengan learning rate 0,001, training loss turun dari 0,2265 pada epoch pertama menjadi 0,1121 pada epoch ke-30. Validation loss turun dari 0,2472 menjadi 0,1401, dengan nilai minimum 0,1400. Namun, PR-AUC validation turun dari 0,0743 menjadi 0,0642.
- Pada konfigurasi B dengan learning rate 0,0003, training loss turun dari 0,2725 menjadi 0,1246. Validation loss berakhir pada 0,1713 dengan nilai minimum 0,1571. PR-AUC validation turun dari 0,0814 menjadi 0,0716.
- Kedua konfigurasi menunjukkan bahwa training loss terus menurun, tetapi PR-AUC validation tidak meningkat secara konsisten. Hal ini mengindikasikan bahwa penurunan loss pada training tidak selalu diikuti peningkatan kemampuan deteksi kelas positif.
- Hasil tersebut mengindikasikan kemungkinan overfitting atau perbedaan distribusi antara training dan validation. Pemeriksaan terhadap pembagian fold, distribusi kelas, dan konsistensi preprocessing diperlukan untuk menjelaskan kesenjangan skor CV dan validation.

#### 6.3.7 Model Summary

```text
TabularMLP(
  (net): Sequential(
    (0): Linear(in_features=10, out_features=128, bias=True)
    (1): BatchNorm1d(128, eps=1e-05, momentum=0.1, affine=True, track_running_stats=True)
    (2): ReLU()
    (3): Dropout(p=0.3, inplace=False)
    (4): Linear(in_features=128, out_features=64, bias=True)
    (5): BatchNorm1d(64, eps=1e-05, momentum=0.1, affine=True, track_running_stats=True)
    (6): ReLU()
    (7): Dropout(p=0.3, inplace=False)
    (8): Linear(in_features=64, out_features=32, bias=True)
    (9): BatchNorm1d(32, eps=1e-05, momentum=0.1, affine=True, track_running_stats=True)
    (10): ReLU()
    (11): Dropout(p=0.2, inplace=False)
    (12): Linear(in_features=32, out_features=1, bias=True)
  )
)
================================================================
Total params: 12,673
Trainable params: 12,225
Non-trainable params: 448
================================================================
```

---

## 7. EVALUATION  **[P]**

### 7.1 Metrik Evaluasi

**Pilih metrik yang sesuai dengan jenis tugas:**

#### **Untuk Klasifikasi:**

- **Accuracy**: Proporsi prediksi yang benar
- **Precision**: TP / (TP + FP)
- **Recall**: TP / (TP + FN)
- **F1-Score**: Harmonic mean dari precision dan recall
- **PR-AUC**: Area under Precision-Recall curve
- **ROC-AUC**: Area under ROC curve
- **Confusion Matrix**: Visualisasi prediksi

#### **Untuk Regresi:**

- **MSE (Mean Squared Error)**: Rata-rata kuadrat error
- **RMSE (Root Mean Squared Error)**: Akar dari MSE
- **MAE (Mean Absolute Error)**: Rata-rata absolute error
- **R² Score**: Koefisien determinasi
- **MAPE (Mean Absolute Percentage Error)**: Error dalam persentase

#### **Untuk NLP (Text Classification):**

- **Accuracy**
- **F1-Score** (terutama untuk imbalanced data)
- **Precision & Recall**
- **Perplexity** (untuk language models)

#### **Untuk Computer Vision:**

- **Accuracy**
- **IoU (Intersection over Union)** - untuk object detection/segmentation
- **Dice Coefficient** - untuk segmentation
- **mAP (mean Average Precision)** - untuk object detection

#### **Untuk Clustering:**

- **Silhouette Score**
- **Davies-Bouldin Index**
- **Calinski-Harabasz Index**

#### **Untuk Recommender System:**

- **RMSE**
- **Precision@K**
- **Recall@K**
- **NDCG (Normalized Discounted Cumulative Gain)**

**Justifikasi pemilihan metrik:** Proyek ini merupakan klasifikasi biner dengan kelas positif yang sangat minoritas. Pada validation set terdapat **32.487 sampel dengan 54 hotspot positif**, sedangkan test set memiliki **68.159 sampel dengan 10 hotspot positif**. Distribusi kelas yang tidak seimbang menyebabkan model yang selalu menebak negatif dapat memperoleh accuracy tinggi tanpa berhasil mendeteksi hotspot.

Oleh karena itu, accuracy tidak cukup untuk menggambarkan performa model. Metrik utama yang digunakan adalah **PR-AUC** untuk mengukur kualitas pemeringkatan kelas positif, **Recall** untuk mengukur kemampuan model mendeteksi hotspot, dan **F1-Score** untuk menilai keseimbangan antara precision dan recall. **ROC-AUC** digunakan sebagai metrik tambahan untuk mengukur kemampuan pemisahan kedua kelas, sedangkan **Confusion Matrix** digunakan untuk melihat distribusi True Positive, True Negative, False Positive, dan False Negative.

### 7.2 Hasil Evaluasi Model (pada Test Set)

Evaluasi dilakukan menggunakan `script/06_evaluasi_test_set.py` dengan model final Decision Tree tuned, SVM RBF tuned menggunakan threshold 0,72, dan MLP 5-Fold ensemble menggunakan threshold 0,78.

**Catatan penting:** Test set berukuran **68.159 sampel dengan 10 sampel positif** (sekitar 0,015%). Berbeda dengan hasil yang sebelumnya dicantumkan, test set bukan berisi seluruh label negatif. Dengan adanya 10 sampel positif, Recall dan F1-Score dapat dihitung. Namun, jumlah positif yang sangat sedikit membuat estimasi performa deteksi hotspot pada test set masih tidak stabil. Satu kesalahan prediksi saja dapat mengubah Recall sebesar 0,10.

#### 7.2.1 Model 1 (Baseline)

**Metrik:**

```text
Model       : Decision Tree (tuned)
Threshold   : 0.50
Accuracy    : 0.9241
Precision   : 0.0015
Recall      : 0.8000
F1-Score    : 0.0031
PR-AUC      : 0.0020
ROC-AUC     : 0.9054
TN          : 62.976
FP          : 5.173
FN          : 2
TP          : 8
```

**Confusion Matrix / Visualization:**

```text
                  Prediksi
                Negatif  Positif
Aktual Negatif   62.976    5.173
Aktual Positif        2        8
```

Decision Tree tuned berhasil mendeteksi 8 dari 10 hotspot pada test set, dengan 2 false negative. Namun, model juga menghasilkan 5.173 false positive. Precision hanya sebesar 0,0015 atau sekitar 0,15%, yang berarti sebagian besar prediksi positif merupakan alarm palsu.

ROC-AUC sebesar 0,9054 menunjukkan kemampuan pemeringkatan kelas yang cukup baik, tetapi PR-AUC hanya 0,0020. Perbedaan ini menunjukkan bahwa performa model pada kelas positif tetap sangat terbatas ketika prevalensi hotspot sangat rendah.

#### 7.2.2 Model 2 (Advanced/ML)

**Metrik:**

```text
Model       : SVM RBF (tuned)
Threshold   : 0.72
Accuracy    : 0.9284
Precision   : 0.0014
Recall      : 0.7000
F1-Score    : 0.0029
PR-AUC      : 0.0020
ROC-AUC     : 0.9422
TN          : 63.273
FP          : 4.876
FN          : 3
TP          : 7
```

**Confusion Matrix / Visualization:**

```text
                  Prediksi
                Negatif  Positif
Aktual Negatif   63.273    4.876
Aktual Positif        3        7
```

SVM RBF berhasil mendeteksi 7 dari 10 hotspot, dengan 3 false negative. Jumlah false positive sebanyak 4.876, lebih rendah dibandingkan Decision Tree. Accuracy mencapai 0,9284 dan ROC-AUC sebesar 0,9422.

Meskipun ROC-AUC SVM merupakan yang tertinggi di antara ketiga model, PR-AUC hanya 0,0020 dan precision sebesar 0,0014. Hal tersebut menunjukkan bahwa kemampuan pemeringkatan kelas positif belum menghasilkan precision yang memadai pada distribusi test set yang sangat tidak seimbang.

**Feature Importance (jika applicable):**

SVM RBF tidak menyediakan feature importance bawaan karena menggunakan kernel nonlinier. Analisis kontribusi fitur dapat dilakukan menggunakan permutation importance atau SHAP. Pada tahap ini, nilai feature importance khusus untuk SVM belum dihitung sehingga tidak ada nilai yang dilaporkan.

#### 7.2.3 Model 3 (Deep Learning)

**Metrik:**

```text
Model       : MLP 5-Fold ensemble
Threshold   : 0.78
Accuracy    : 0.9538
Precision   : 0.0022
Recall      : 0.7000
F1-Score    : 0.0044
PR-AUC      : 0.0178
ROC-AUC     : 0.9663
TN          : 65.004
FP          : 3.145
FN          : 3
TP          : 7
```

**Confusion Matrix / Visualization:**

```text
                  Prediksi
                Negatif  Positif
Aktual Negatif   65.004    3.145
Aktual Positif        3        7
```

MLP 5-Fold ensemble menghasilkan accuracy tertinggi sebesar 0,9538 dan jumlah false positive terendah sebanyak 3.145. Model berhasil mendeteksi 7 dari 10 hotspot, dengan 3 false negative.

MLP juga memperoleh PR-AUC sebesar 0,0178 dan ROC-AUC sebesar 0,9663, tertinggi di antara ketiga model. Hasil ini menunjukkan bahwa MLP memiliki kualitas pemeringkatan probabilitas yang lebih baik dibandingkan Decision Tree dan SVM pada test set.

Namun, precision tetap sangat rendah, yaitu 0,0022. Artinya, hanya sebagian kecil prediksi positif yang benar-benar merupakan hotspot. Dengan demikian, MLP menunjukkan hasil terbaik berdasarkan beberapa metrik test set, tetapi belum dapat dianggap memiliki kemampuan deteksi hotspot yang andal karena jumlah sampel positif hanya 10.

**Training History:**

Pelatihan MLP dievaluasi menggunakan dua konfigurasi hyperparameter dengan arsitektur yang sama, yaitu 128-64-32, dropout 0,3/0,3/0,2, dan batch size 256.

| Parameter | Konfigurasi A | Konfigurasi B |
|---|---:|---:|
| Learning rate | 0,001 | 0,0003 |
| Batch size | 256 | 256 |
| Dropout | 0,3/0,3/0,2 | 0,3/0,3/0,2 |
| Epoch | 30 | 30 |
| Train loss akhir | 0,1121 | 0,1246 |
| Validation loss akhir | 0,1401 | 0,1713 |
| Validation loss minimum | 0,1400 | 0,1571 |

Konfigurasi A menghasilkan validation loss akhir 0,1401, lebih rendah dibandingkan konfigurasi B sebesar 0,1713. Validation loss minimum konfigurasi A juga lebih rendah, yaitu 0,1400.

Pada konfigurasi A, PR-AUC validation tercatat sebesar 0,0743 pada epoch pertama dan 0,0642 pada epoch ke-30. Pada konfigurasi B, PR-AUC validation sebesar 0,0814 pada epoch pertama dan 0,0716 pada epoch ke-30.

Hasil ini menunjukkan bahwa penurunan training loss tidak selalu diikuti peningkatan PR-AUC validation. Oleh karena itu, pemilihan model tidak cukup hanya berdasarkan training loss dan validation loss, tetapi juga perlu mempertimbangkan metrik deteksi kelas positif.

Visualisasi training history disimpan pada:

`reports/figures/fig_dl_training_history.png`

**Test Set Predictions:**

Contoh prediksi benar (True Negative):

| Index Test | Latitude | Longitude | Curah Hujan | Suhu Maksimum |
|---|---:|---:|---:|---:|
| 24202 | -2,5 | 97,0 | 0,2 | 30,36 |
| 24234 | 3,0 | 109,5 | 0,0 | 29,90 |

Contoh prediksi salah (False Positive):

| Index Test | Latitude | Longitude | Curah Hujan | Suhu Maksimum |
|---|---:|---:|---:|---:|
| 30578 | -1,0 | 109,5 | 0,0 | 33,659 |
| 32398 | -1,0 | 109,5 | 0,0 | 35,137 |
| 34033 | -2,5 | 103,0 | 0,0 | 35,091 |

Contoh prediksi benar merupakan sampel negatif yang diprediksi negatif. Sementara itu, contoh prediksi salah merupakan sampel negatif yang diprediksi positif. Pada test set terdapat 10 sampel positif, sehingga contoh True Positive dan False Negative juga tersedia. Contoh spesifiknya perlu diambil dari hasil prediksi test set agar indeks dan nilai fiturnya sesuai dengan data aktual.

### 7.3 Perbandingan Ketiga Model

**Tabel Perbandingan (hasil VALIDATION set, 32.487 baris, 54 positif):**

| Model | Accuracy | Precision | Recall | F1-Score | Training Time | Inference Time |
| --- | --- | --- | --- | --- | --- | --- |
| Baseline: Decision Tree tuned | 0.9465 | 0.0216 | 0.7037 | 0.0419 | 6,10 dtk (baseline 5-Fold CV); tuning 2,76 dtk | - |
| Advanced: SVM RBF tuned, th=0.72 | 0.9438 | 0.0185 | 0.6296 | 0.0359 | 161,99 dtk (5-Fold CV baseline) | - |
| Deep Learning: MLP 5-Fold ensemble, th=0.78 | 0.9645 | 0.0331 | 0.7222 | 0.0634 | 300,17 dtk (5-Fold, GPU T4) | - |

**Metrik berbasis skor (tidak bergantung threshold, validation set):**

| Model | PR-AUC | ROC-AUC |
| --- | --- | --- |
| Baseline DT tuned | 0.0418 | 0.8762 |
| SVM RBF tuned | 0.0172 | 0.9367 |
| MLP 5-Fold ensemble | 0.0791 | 0.9629 |

Catatan: Decision Tree baseline sebelum tuning menghasilkan Accuracy 0,9528, Precision 0,0232, Recall 0,6667, F1-Score 0,0448, PR-AUC 0,0416, dan ROC-AUC 0,8111. Tabel utama menggunakan konfigurasi tuned untuk membandingkan model final pada validation set.

**Perbandingan hasil TEST set:**

| Model | Accuracy | Precision | Recall | F1-Score | PR-AUC | ROC-AUC |
| --- | --- | --- | --- | --- | --- | --- |
| Decision Tree tuned | 0.9241 | 0.0015 | 0.8000 | 0.0031 | 0.0020 | 0.9054 |
| SVM RBF tuned, th=0.72 | 0.9284 | 0.0014 | 0.7000 | 0.0029 | 0.0020 | 0.9422 |
| MLP 5-Fold ensemble, th=0.78 | 0.9538 | 0.0022 | 0.7000 | 0.0044 | 0.0178 | 0.9663 |

**Visualisasi Perbandingan:**

Visualisasi perbandingan PR-AUC, Recall, F1-Score, dan ROC-AUC dapat dibuat berdasarkan hasil validation dan test set di atas. Pada validation set, MLP memperoleh PR-AUC, Recall, dan F1-Score tertinggi. Pada test set, MLP juga memperoleh PR-AUC, F1-Score, ROC-AUC, dan Accuracy tertinggi. Namun, Decision Tree memiliki Recall test tertinggi sebesar 0,8000.

Hasil tersebut menunjukkan bahwa peringkat model dapat berbeda bergantung pada metrik yang digunakan. Oleh karena itu, evaluasi tidak boleh hanya didasarkan pada accuracy.

### 7.4 Analisis Hasil

**Interpretasi** (berdasarkan validation dan test set):

1. **Model Terbaik:**

   Berdasarkan hasil validation set, MLP 5-Fold ensemble dengan threshold 0,78 memperoleh performa terbaik di antara tiga model final. MLP memperoleh PR-AUC 0,0791, ROC-AUC 0,9629, F1-Score 0,0634, Precision 0,0331, dan Recall 0,7222. Model berhasil mendeteksi 39 dari 54 hotspot pada validation set.

   Pada test set, MLP memperoleh Accuracy 0,9538, Precision 0,0022, Recall 0,7000, F1-Score 0,0044, PR-AUC 0,0178, dan ROC-AUC 0,9663. MLP berhasil mendeteksi 7 dari 10 hotspot.

   Berdasarkan PR-AUC, F1-Score, ROC-AUC, dan Accuracy, MLP menjadi model dengan hasil keseluruhan terbaik pada test set. Namun, Decision Tree memiliki Recall lebih tinggi, yaitu 0,8000. Oleh karena itu, pemilihan model terbaik bergantung pada prioritas antara kemampuan menangkap hotspot dan mengurangi alarm palsu.

2. **Perbandingan dengan Baseline:**

   Dibandingkan Decision Tree tuned, MLP meningkatkan PR-AUC test dari 0,0020 menjadi 0,0178, F1-Score dari 0,0031 menjadi 0,0044, dan ROC-AUC dari 0,9054 menjadi 0,9663. Accuracy meningkat dari 0,9241 menjadi 0,9538.

   Namun, Recall MLP sebesar 0,7000 lebih rendah dibandingkan Decision Tree sebesar 0,8000. Artinya, MLP menghasilkan pemeringkatan probabilitas yang lebih baik, tetapi Decision Tree mendeteksi lebih banyak hotspot pada test set yang hanya memiliki 10 sampel positif.

   SVM RBF memperoleh ROC-AUC 0,9422, tetapi PR-AUC hanya 0,0020. Hal ini menunjukkan bahwa kemampuan pemisahan berdasarkan ROC-AUC yang tinggi tidak selalu menghasilkan kualitas pemeringkatan kelas positif yang baik pada data sangat tidak seimbang.

3. **Trade-off:**

   Decision Tree memiliki waktu pelatihan paling singkat, yaitu 6,10 detik untuk 5-Fold CV baseline. SVM membutuhkan 161,99 detik untuk 5-Fold CV baseline, sedangkan MLP membutuhkan 300,17 detik untuk 5-Fold CV.

   MLP memberikan peningkatan kualitas pemeringkatan kelas positif berdasarkan PR-AUC dan ROC-AUC, tetapi membutuhkan komputasi lebih besar. Pada test set, MLP menghasilkan 3.145 false positive untuk 7 true positive. Decision Tree menghasilkan 5.173 false positive untuk 8 true positive, sedangkan SVM menghasilkan 4.876 false positive untuk 7 true positive.

   Dengan demikian, MLP memberikan kompromi terbaik berdasarkan PR-AUC, F1-Score, dan jumlah false positive, sedangkan Decision Tree memiliki recall tertinggi.

4. **Error Analysis:**

   Kesalahan prediksi pada test set didominasi false positive.

   - Decision Tree menghasilkan 5.173 FP dan 8 TP, atau sekitar 647 alarm palsu untuk setiap hotspot yang berhasil dideteksi.
   - SVM menghasilkan 4.876 FP dan 7 TP, atau sekitar 697 alarm palsu untuk setiap hotspot yang berhasil dideteksi.
   - MLP menghasilkan 3.145 FP dan 7 TP, atau sekitar 449 alarm palsu untuk setiap hotspot yang berhasil dideteksi.

   Untuk false negative, Decision Tree melewatkan 2 dari 10 hotspot, sedangkan SVM dan MLP masing-masing melewatkan 3 hotspot.

   Pada validation set, MLP menghasilkan 1.138 false positive dan 39 true positive. SVM menghasilkan 1.807 false positive dan 34 true positive, sedangkan Decision Tree tuned menghasilkan 1.721 false positive dan 38 true positive.

   Hasil tersebut menunjukkan bahwa MLP memiliki jumlah false positive lebih rendah pada validation dan test dibandingkan dua model lainnya. Namun, jumlah alarm palsu masih sangat besar dibandingkan jumlah hotspot yang berhasil dideteksi.

   Salah satu kemungkinan penyebab kesalahan adalah kondisi cuaca pada hari terjadinya hotspot yang memiliki kemiripan dengan kondisi hari tanpa hotspot. Model menggunakan 10 fitur dan belum tentu memiliki informasi historis serta konteks temporal yang cukup untuk membedakan kondisi tersebut.

5. **Overfitting/Underfitting & Generalization Gap:**

   Hasil CV pada training menunjukkan PR-AUC yang tinggi, yaitu sekitar 0,9786 pada Decision Tree, 0,9571 pada SVM tuned, dan 0,9897 pada MLP. Sementara itu, PR-AUC validation masing-masing model final hanya 0,0418, 0,0172, dan 0,0791.

   Perbedaan tersebut menunjukkan adanya kesenjangan performa antara data training yang telah diseimbangkan dan validation yang mempertahankan distribusi kelas asli. Pembagian fold yang tidak memperhitungkan urutan waktu atau lokasi juga berpotensi membuat hasil CV terlalu optimistis.

   Test set memiliki 10 sampel positif dari 68.159 sampel. Meskipun evaluasi test dapat menghitung metrik deteksi positif, jumlah sampel positif yang kecil menyebabkan estimasi Recall dan F1-Score belum stabil. Oleh karena itu, hasil test perlu ditafsirkan secara hati-hati dan belum cukup untuk menyimpulkan kemampuan generalisasi model pada seluruh wilayah dan periode penelitian.

   Pemeriksaan lanjutan terhadap pembagian fold, proses balancing, konsistensi preprocessing, dan kemungkinan data leakage tetap diperlukan.

6. **Kesesuaian Inductive Bias:**

   Model non-linear digunakan karena hubungan antara fitur cuaca dan hotspot tidak selalu dapat direpresentasikan melalui hubungan linear sederhana.

   Pada validation set, MLP memperoleh ROC-AUC 0,9629, lebih tinggi dibandingkan SVM 0,9367 dan Decision Tree 0,8111. Pada test set, MLP juga memperoleh ROC-AUC tertinggi sebesar 0,9663, diikuti SVM 0,9422 dan Decision Tree 0,9054.

   Hasil tersebut mendukung penggunaan pendekatan non-linear untuk mempelajari hubungan antara faktor cuaca dan kejadian hotspot. Namun, seluruh model masih menggunakan representasi 10 fitur tabular dan belum sepenuhnya menangkap hubungan spasial-temporal kejadian kebakaran.

   Dengan demikian, peningkatan performa tidak hanya bergantung pada pemilihan algoritma, tetapi juga pada kualitas fitur, representasi kondisi lingkungan, serta pembagian dataset yang sesuai dengan karakteristik spasial-temporal kebakaran hutan dan lahan.

### 7.5 Umpan Balik Lifecycle (Iterasi L → M → O)

| Temuan dari Evaluasi [P] | Tahap yang Diperbaiki | Tindakan | Dampak pada Metrik |
|---|---|---|---|
| Decision Tree baseline memiliki PR-AUC validation rendah (0,0416) | [O] optimasi | Tuning `max_depth=16` dan `min_samples_leaf=50` | PR-AUC validation meningkat menjadi 0,0418; Recall meningkat dari 0,6667 menjadi 0,7037 |
| SVM memiliki precision rendah dan menghasilkan banyak alarm palsu | [O] optimasi | Tuning C dan gamma, kemudian threshold OOF 0,72 | Precision validation 0,0185; F1 0,0359; Recall 0,6296 |
| MLP menghasilkan PR-AUC validation tertinggi di antara ketiga model | [O] optimasi | Menggunakan MLP 5-Fold ensemble dan threshold OOF 0,78 | PR-AUC validation 0,0791; F1 0,0634; Recall 0,7222 |
| MLP memiliki false positive yang masih tinggi | [O] optimasi | Menggunakan threshold hasil optimasi OOF dan mengevaluasi trade-off precision-recall | Pada test set terdapat 3.145 FP dan 7 TP |
| Skor CV (0,96–0,99) jauh di atas validation (0,01–0,08) | [L] data | CV berbasis waktu/lokasi dan penyeimbangan hanya dilakukan pada data training setiap fold | Belum dijalankan; perlu evaluasi ulang untuk mengukur generalisasi secara lebih realistis |
| Test set hanya memiliki 10 sampel positif | [L] data | Audit distribusi label, rentang waktu, dan proses pembagian train-validation-test | Evaluasi test dapat dilakukan, tetapi estimasi metrik kelas positif masih memiliki ketidakpastian tinggi |
| MLP konfigurasi A memiliki validation loss lebih rendah dibandingkan konfigurasi B | [O] optimasi | Membandingkan learning rate 0,001 dan 0,0003 dengan arsitektur dan batch size yang sama | Validation loss minimum A = 0,1400; B = 0,1571 |

---

## 8. CONCLUSION

### 8.1 Kesimpulan Utama

**Model Terbaik:**

MLP 5-Fold ensemble dengan threshold 0,78 merupakan model terbaik sementara berdasarkan hasil evaluasi validation set.

**Alasan:**

MLP memperoleh Accuracy 0,9645, Precision 0,0331, Recall 0,7222, F1-Score 0,0634, PR-AUC 0,0791, dan ROC-AUC 0,9629. Model ini berhasil mendeteksi 39 dari 54 hotspot pada validation set, lebih banyak dibandingkan Decision Tree tuned yang mendeteksi 38 hotspot dan SVM tuned yang mendeteksi 34 hotspot.

MLP juga menghasilkan jumlah false positive paling rendah pada validation set, yaitu 1.138, dibandingkan Decision Tree tuned sebanyak 1.721 dan SVM tuned sebanyak 1.807.

Hasil evaluasi test set menunjukkan bahwa MLP memperoleh Accuracy 0,9538, Precision 0,0022, Recall 0,7000, F1-Score 0,0044, PR-AUC 0,0178, dan ROC-AUC 0,9663. Model berhasil mendeteksi 7 dari 10 sampel positif. MLP juga menghasilkan jumlah false positive paling rendah, yaitu 3.145, dibandingkan Decision Tree sebanyak 5.173 dan SVM sebanyak 4.876.

Meskipun demikian, Decision Tree memiliki Recall test set lebih tinggi, yaitu 0,8000, karena berhasil mendeteksi 8 dari 10 sampel positif. Selain itu, Precision seluruh model pada test set masih sangat rendah. Oleh karena itu, MLP dapat ditetapkan sebagai model terbaik sementara berdasarkan keseimbangan metrik evaluasi, tetapi belum dapat dinyatakan sebagai model terbaik secara definitif karena jumlah sampel positif pada test set masih sangat terbatas.

**Pencapaian Goals:**

Tujuan membangun model klasifikasi risiko hotspot berbasis faktor cuaca telah diwujudkan secara teknis melalui tiga pendekatan, yaitu Decision Tree, SVM RBF, dan MLP.

Pada validation set, MLP berhasil mendeteksi 72,22% hotspot. Namun, Precision sebesar 3,31% menunjukkan bahwa sebagian besar prediksi positif masih merupakan alarm palsu.

Pada test set, MLP berhasil mendeteksi 70% sampel positif, tetapi Precision hanya mencapai 0,22%. Kondisi ini menunjukkan bahwa model masih menghasilkan banyak false positive dibandingkan prediksi positif yang benar.

Dengan demikian, tujuan pengembangan model prediksi telah tercapai pada tahap eksperimen. Namun, tujuan menghasilkan sistem peringatan dini yang andal masih memerlukan peningkatan kualitas fitur, penanganan ketidakseimbangan kelas, validasi spasial-temporal, dan evaluasi menggunakan data pengujian dengan jumlah sampel positif yang lebih representatif.

### 8.2 Key Insights

**Insight dari Data:**

- Dataset memiliki ketidakseimbangan kelas yang sangat tinggi. Validation set hanya memiliki 54 sampel positif dari 32.487 baris, sedangkan test set memiliki 10 sampel positif dari 68.159 baris. Oleh karena itu, Accuracy tidak dapat dijadikan satu-satunya indikator keberhasilan model.
- Jumlah sampel positif pada test set sangat terbatas, yaitu sekitar 0,0147% dari keseluruhan data pengujian. Kondisi ini menyebabkan hasil evaluasi, terutama Recall dan Precision, sangat dipengaruhi oleh perubahan prediksi pada sejumlah kecil sampel positif.
- Ketidakseimbangan distribusi kelas menunjukkan bahwa evaluasi perlu lebih menekankan metrik Precision, Recall, F1-Score, dan PR-AUC, serta pemeriksaan Confusion Matrix untuk memahami kemampuan model dalam mendeteksi kelas minoritas.

**Insight dari Modeling:**

- MLP 5-Fold ensemble memberikan hasil validation terbaik secara keseluruhan dengan PR-AUC 0,0791, ROC-AUC 0,9629, Recall 0,7222, dan F1-Score 0,0634.
- Pada test set, MLP memperoleh PR-AUC 0,0178 dan ROC-AUC 0,9663. Hasil ini merupakan yang tertinggi di antara ketiga model berdasarkan kedua metrik tersebut. Namun, Decision Tree memiliki Recall lebih tinggi, yaitu 0,8000, dibandingkan MLP dan SVM yang masing-masing memperoleh 0,7000.
- Nilai ROC-AUC yang relatif tinggi tidak selalu menunjukkan bahwa model mampu menghasilkan prediksi positif dengan presisi tinggi. Hal ini terlihat dari Precision MLP yang hanya mencapai 0,0022 pada test set, meskipun ROC-AUC mencapai 0,9663.
- Threshold berpengaruh terhadap trade-off antara Precision dan Recall. Pada MLP, penggunaan threshold 0,78 menghasilkan Recall validation sebesar 0,7222 dan F1-Score sebesar 0,0634. Optimasi threshold dapat memperbaiki karakteristik prediksi, tetapi tidak secara otomatis menghilangkan false positive.
- Penggunaan fitur historis hotspot dan fitur lingkungan tambahan berpotensi meningkatkan kemampuan model dalam mengenali pola kejadian hotspot. Namun, kontribusi setiap fitur perlu diuji melalui eksperimen ablation dan validasi yang konsisten agar peningkatan performa dapat dibuktikan.

### 8.3 Ringkasan per Tahap Lifecycle

| Tahap | Keputusan Kunci | Pelajaran |
|-------|-----------------|-----------|
| **L** – Learning Problem | Merumuskan masalah prediksi risiko hotspot sebagai klasifikasi biner berdasarkan faktor cuaca di Sumatra dan Kalimantan. | Ketidakseimbangan kelas dan karakteristik spasial-temporal harus diperhatikan sejak tahap persiapan data. |
| **M** – Model Design | Mengembangkan Decision Tree menggunakan RAPIDS cuML, SVM RBF menggunakan RAPIDS cuML, dan MLP menggunakan PyTorch dengan pendekatan 5-Fold ensemble. | Model nonlinier mampu menghasilkan nilai ROC-AUC yang tinggi, tetapi kemampuan mendeteksi kelas minoritas dengan Precision yang baik tetap menjadi tantangan. |
| **O** – Optimization | Melakukan tuning hyperparameter dan optimasi threshold berdasarkan prediksi OOF. | Threshold dapat memperbaiki keseimbangan Precision dan Recall, tetapi kualitas fitur, distribusi data, dan strategi validasi tetap menentukan performa model. |
| **P** – Predict & Evaluate | Mengevaluasi model menggunakan Accuracy, Precision, Recall, F1-Score, PR-AUC, ROC-AUC, dan Confusion Matrix. | Validation menunjukkan MLP sebagai model terbaik sementara secara keseluruhan. Test set menunjukkan MLP memiliki PR-AUC dan ROC-AUC tertinggi, tetapi Decision Tree memiliki Recall tertinggi. Jumlah sampel positif test set yang hanya 10 membuat kesimpulan generalisasi masih terbatas. |

### 8.4 Kontribusi Proyek

**Manfaat praktis:**

Proyek ini menghasilkan prototipe model prediksi risiko titik panas berdasarkan faktor cuaca yang dapat dimanfaatkan sebagai salah satu komponen pendukung sistem peringatan dini kebakaran hutan dan lahan di Sumatra dan Kalimantan.

Model dapat mempelajari pola hubungan antara curah hujan, suhu maksimum, kelembapan relatif, evapotranspirasi, kelembapan tanah, dan variabel cuaca lainnya untuk menghasilkan prediksi risiko hotspot.

Hasil prediksi berpotensi membantu proses identifikasi wilayah yang perlu mendapatkan perhatian lebih dalam kegiatan pemantauan dan mitigasi. Namun, hasil evaluasi menunjukkan bahwa model masih menghasilkan false positive dalam jumlah besar. Pada test set, MLP menghasilkan 3.145 false positive untuk 7 true positive. Oleh karena itu, model masih memerlukan peningkatan kualitas prediksi dan validasi menggunakan data yang memiliki distribusi kelas positif dan negatif lebih representatif sebelum digunakan sebagai dasar pengambilan keputusan operasional.

**Kontribusi terhadap SDGs:**

Proyek ini mendukung **SDG 15 (Life on Land)**, khususnya upaya perlindungan ekosistem daratan, pengelolaan hutan berkelanjutan, serta pencegahan degradasi lingkungan akibat kebakaran hutan dan lahan.

Kontribusi proyek diwujudkan melalui pengembangan pendekatan berbasis machine learning untuk membantu memperkirakan risiko hotspot menggunakan data cuaca. Informasi tersebut berpotensi mendukung pemantauan wilayah rawan kebakaran dan membantu pihak terkait menentukan prioritas pengawasan.

Namun, kontribusi ini masih berada pada tahap pengembangan prototipe. Belum terdapat pengukuran dampak langsung terhadap penurunan luas kebakaran, jumlah kejadian kebakaran, atau kerusakan ekosistem. Selain itu, hasil evaluasi test set masih memiliki keterbatasan karena hanya terdapat 10 sampel positif dari 68.159 data pengujian. Dengan demikian, diperlukan evaluasi lanjutan menggunakan data yang lebih representatif sebelum model diterapkan dalam kegiatan operasional.

**Pembelajaran yang didapat:**

Melalui proyek ini, diperoleh pemahaman mengenai keseluruhan proses pengembangan machine learning, mulai dari pengolahan dataset, rekayasa fitur, penanganan ketidakseimbangan kelas, desain model, hyperparameter tuning, optimasi threshold, hingga evaluasi.

Penggunaan RAPIDS cuML dan PyTorch memberikan pengalaman dalam memanfaatkan GPU untuk mempercepat proses pelatihan dan eksperimen model pada dataset berukuran besar.

Selain itu, proyek ini menunjukkan bahwa nilai Accuracy dan ROC-AUC yang tinggi tidak selalu menjamin model memiliki kemampuan deteksi kelas minoritas yang baik. Evaluasi perlu mempertimbangkan Precision, Recall, F1-Score, PR-AUC, dan Confusion Matrix, terutama ketika dataset memiliki ketidakseimbangan kelas yang ekstrem. Hasil validasi dan pengujian juga perlu dianalisis secara hati-hati agar kesimpulan mengenai kemampuan generalisasi model tidak berlebihan.

---

## 9. FUTURE WORK (Opsional)

Saran pengembangan untuk proyek selanjutnya:
** Centang Sesuai dengan saran anda **

**Data:**
- [ ] Mengumpulkan lebih banyak data
- [ ] Menambah variasi data
- [ ] Feature engineering lebih lanjut

**Model:**
- [ ] Mencoba arsitektur DL yang lebih kompleks
- [ ] Hyperparameter tuning lebih ekstensif
- [ ] Ensemble methods (combining models)
- [ ] Transfer learning dengan model yang lebih besar

**Deployment:**
- [ ] Membuat API (Flask/FastAPI)
- [ ] Membuat web application (Streamlit/Gradio)
- [ ] Containerization dengan Docker
- [ ] Deploy ke cloud (Heroku, GCP, AWS)

**Optimization:**
- [ ] Model compression (pruning, quantization)
- [ ] Improving inference speed
- [ ] Reducing model size

---

## 10. REPRODUCIBILITY (WAJIB)

### 10.1 GitHub Repository

**Link Repository:** [URL GitHub Anda]

**Repository harus berisi:**
- ✅ Notebook Jupyter/Colab dengan hasil running
- ✅ Script Python (jika ada)
- ✅ requirements.txt atau environment.yml
- ✅ README.md yang informatif
- ✅ Folder structure yang terorganisir
- ✅ .gitignore (jangan upload dataset besar)

**Saran struktur folder (mengikuti lifecycle):**
```
Prediksi-Kobong/
├── data/                                   # [L] Dataset mentah, hasil olahan, & artefak preprocessing
│   ├── processed/
│   │   ├── dataset_gabungan.csv            # Dataset terintegrasi (cuaca + label hotspot)
│   │   ├── feature_columns.pkl             # Daftar 10 fitur model
│   │   ├── imputer_medians.pkl             # Median training set untuk imputasi inference
│   │   ├── scaler.pkl                      # StandardScaler hasil fit pada training set
│   │   ├── X_train_ready.csv               # Fitur training set (hasil standardisasi + SMOTE)
│   │   ├── X_val_ready.csv                 # Fitur validation set (hasil standardisasi)
│   │   ├── X_test_ready.csv                # Fitur testing set (hasil standardisasi)
│   │   ├── y_train_ready.csv               # Target training set (seimbang 50:50)
│   │   ├── y_val_ready.csv                 # Target validation set
│   │   └── y_test_ready.csv                # Target testing set
│   └── raw/
│       ├── data_cuaca_gabungan.csv         # Data meteorologi harian Open-Meteo
│       └── viirs-jpss1_2018_2025_Indonesia.csv # Data satelit titik panas NASA FIRMS (VIIRS)
├── models/                                 # [M+O] Model terlatih & hasil hyperparameter tuning
│   ├── baseline_decision_tree.pkl          # Model baseline Decision Tree
│   ├── advanced_svm_rbf_5fold.pkl          # Model advanced SVM RBF (5-Fold CV)
│   ├── dl_mlp_5fold.pt                     # Model Deep Learning MLP (PyTorch, 5-Fold CV)
│   ├── tuned_decision_tree_rapids.pkl      # Model Decision Tree hasil tuning
│   └── tuned_svm_rbf_5fold_rapids.pkl      # Model SVM RBF hasil tuning (RAPIDS)
├── notebooks/                              # Script utama pipeline eksperimen per tahap lifecycle
│   ├── 01_learning_problem_eda.py          # [L] Perumusan masalah & Exploratory Data Analysis
│   ├── 02_data_preparation.py              # [L] Cleaning, stratified split, scaling & SMOTE
│   ├── 03_model_design_baseline_ml.py      # [M] Perancangan & pelatihan Baseline ML
│   ├── 03_model_design_advanced_ml.py      # [M] Perancangan & pelatihan Advanced ML (SVM)
│   ├── 04_deep_learning_design.py          # [M+O] Perancangan & pelatihan Deep Learning (MLP)
│   ├── 04_tuning_baseline_ml.py            # [M+O] Hyperparameter tuning Baseline ML
│   └── 04_tuning_advanced_ml.py            # [M+O] Hyperparameter tuning Advanced ML
├── reports/                                # [L/M/P] Laporan metrik, riwayat training, & visualisasi
│   ├── dl_history/
│   │   ├── dl_experiment_summary.csv       # Ringkasan eksperimen arsitektur Deep Learning
│   │   └── dl_history.csv                  # Log loss & metrik per epoch pelatihan MLP
│   ├── figures/
│   │   ├── eda_1_distribusi_kelas.png      # Visualisasi ketimpangan kelas hotspot
│   │   ├── eda_2_boxplot_suhu.png          # Distribusi suhu maksimum vs kelas target
│   │   ├── eda_3_heatmap_korelasi.png      # Matriks korelasi antar variabel cuaca
│   │   ├── fig_dl_training_history.png     # Kurva training & validation loss/metrik MLP
│   │   ├── fig01_hotspot_bulanan.png       # Tren bulanan kejadian hotspot
│   │   ├── fig02_peta_hotspot_titik.png    # Peta sebaran spasial titik koordinat grid
│   │   ├── fig03_heatmap_bulan_lokasi.png  # Heatmap kerawanan hotspot per bulan & lokasi
│   │   ├── fig04_boxplot_fitur_vs_target.png # Perbandingan distribusi seluruh fitur vs target
│   │   ├── fig05_korelasi_spearman.png     # Korelasi Spearman fitur terhadap target
│   │   ├── fig06_kelas_per_tahun_lokasi.png# Distribusi kelas per tahun dan lokasi
│   │   ├── fig07_distribusi_kelas_split.png# Proporsi kelas pada Train, Val, dan Test
│   │   └── fig08_dl_sanity_check.png       # Sanity check kurva belajar Deep Learning
│   └── test_eval/
│       ├── contoh_prediksi_mlp.csv         # Sampel hasil prediksi probabilitas model MLP
│       ├── test_metrics.csv                # Tabel perbandingan metrik evaluasi pada Test set
│       └── test_metrics.json               # Hasil evaluasi & inference time dalam format JSON
├── src/                                    # Modul utilitas, akuisisi data, & evaluasi akhir
│   ├── ambil_cuaca.py                      # Script pengambilan data cuaca dari API Open-Meteo
│   ├── cek_data.py                         # Validasi & penggabungan data cuaca dengan FIRMS
│   ├── colab_rapids_runner.ipynb           # Notebook eksekusi akselerasi GPU (RAPIDS cuML)
│   ├── dl_training_history.py              # Utilitas pencatatan & plotting riwayat training DL
│   ├── evaluasi_test_set.py                # [P] Evaluasi komparatif seluruh model pada Test set
│   └── spatial_utils.py                    # Utilitas pemetaan spasial & konversi koordinat
├── .gitignore                              # Daftar file/folder yang diabaikan Git
├── app.py                                  # [P] Aplikasi dashboard interaktif Streamlit
├── requirements.txt                        # Daftar dependensi library Python
└── README.md                               # Dokumentasi lengkap proyek
```

### 10.2 Environment & Dependencies

**Python Version:** `3.14` (Lokal Windows) & `3.10+` (Google Colab / RAPIDS GPU Runtime)

**Main Libraries & Versions:**
```
# Core Data Science & Data Preparation
numpy>=1.24.3
pandas>=2.0.3

# Data Visualization
matplotlib>=3.7.2
seaborn>=0.12.2

# Machine Learning & Data Balancing
scikit-learn>=1.3.0
imbalanced-learn>=0.11.0

# Deep Learning Framework (PyTorch untuk model MLP)
torch>=2.0.0

# GPU Acceleration (Opsional - Google Colab untuk Tuning SVM & Decision Tree)
# cuml (RAPIDS AI)

# API Requests & Caching (Script download cuaca Open-Meteo)
openmeteo-requests
requests-cache
retry-requests

# Dashboard Visualisasi & Deployment
streamlit>=1.32.0
```

### 10.3 Reproducibility Checklist
- [x] Random seed ditetapkan (misal 42) di semua library
- [x] Notebook dapat dijalankan ulang dari awal sampai akhir
- [x] Test set tidak dipakai saat training/tuning
- [x] Versi library tercatat

---

## 11. Timeline Pengerjaan (6 Minggu)

Pengerjaan proyek **Prediksi-Kobong** dilaksanakan selama 6 minggu mengikuti alur *machine learning lifecycle* (**L → M → O → P**) yang mencakup perumusan masalah hingga evaluasi komparatif dan deployment dashboard interaktif.

| Minggu | Fokus Lifecycle | Aktivitas Utama Proyek Prediksi-Kobong | Deliverable / Artefak Tersimpan |
|--------|-----------------|----------------------------------------|---------------------------------|
| **1** | **L** – Learning Problem | Perumusan masalah deteksi dini kebakaran hutan/lahan (*hotspot*) selaras dengan **SDG 13 (Climate Action)** & **SDG 15 (Life on Land)**; pengumpulan data cuaca harian Open-Meteo (`src/ambil_cuaca.py`) dan data titik panas satelit NASA FIRMS VIIRS (`viirs-jpss1_2018_2025_Indonesia.csv`). | Proposal proyek, skrip akuisisi data (`src/ambil_cuaca.py`, `src/cek_data.py`), & dataset mentah di `data/raw/`. **Checkpoint 1** |
| **2** | **L** – Data Preparation | Exploratory Data Analysis (EDA) ketimpangan kelas (`0.24%` hotspot) dan korelasi fitur meteorologi; *data cleaning*, filter rentang tanggal valid (`2019-01-01` s.d. `2024-11-05`), *stratified split* (70:15:15), standardisasi fitur (`StandardScaler`), serta penyeimbangan kelas training menggunakan **SMOTE**. | `notebooks/01_learning_problem_eda.py`, `notebooks/02_data_preparation.py`, grafik EDA (`reports/figures/`), & dataset siap latih (`data/processed/*_ready.csv`). |
| **3** | **M** – Model Design | Perancangan dan pelatihan **Model 1 (Baseline ML: Decision Tree)** dan **Model 2 (Advanced ML: SVM RBF dengan 5-Fold Cross Validation)**; analisis *hypothesis space*, *inductive bias*, serta evaluasi awal pada validation set. | `notebooks/03_model_design_baseline_ml.py`, `notebooks/03_model_design_advanced_ml.py`, serta model `baseline_decision_tree.pkl` & `advanced_svm_rbf_5fold.pkl`. **Checkpoint 2** |
| **4** | **M → O** – Tuning & DL Design | *Hyperparameter tuning* Decision Tree dan SVM RBF menggunakan akselerasi GPU RAPIDS cuML (`src/colab_rapids_runner.ipynb`); perancangan arsitektur **Model 3 (Deep Learning: Multi-Layer Perceptron / MLP PyTorch)** dengan 5-Fold CV dan *sanity check* pelatihan awal. | `notebooks/04_tuning_baseline_ml.py`, `notebooks/04_tuning_advanced_ml.py`, `notebooks/04_deep_learning_design.py`, `tuned_*_rapids.pkl`, & `fig08_dl_sanity_check.png`. |
| **5** | **O** – Optimization | Optimasi Model 3 (MLP PyTorch): eksperimen *learning rate*, *batch size*, regularisasi (*Dropout* & *Weight Decay*), dan kalibrasi *decision threshold*; pencatatan kurva konvergensi *training vs validation loss/metric*. | `dl_mlp_5fold.pt`, log eksperimen (`reports/dl_history/dl_experiment_summary.csv`, `dl_history.csv`), & kurva belajar (`fig_dl_training_history.png`). **Checkpoint 3** |
| **6** | **P** – Predict & Evaluate | Evaluasi akhir satu kali pada *unseen test set* (`29.157` baris), pengukuran *inference time*, perbandingan performa ketiga model (Decision Tree, SVM RBF, MLP), analisis kesalahan (*false positive/negative*), serta finalisasi dashboard Streamlit dan dokumentasi repositori. | `src/evaluasi_test_set.py`, laporan metrik (`reports/test_eval/test_metrics.csv` & `.json`), aplikasi `app.py`, & finalisasi `README.md`. |


**Catatan Evaluasi Alokasi Waktu:**
- Alokasi dua minggu pada tahap **Optimization (Minggu 4–5)** dimanfaatkan untuk mengatasi tantangan utama pada data *extreme imbalanced* (`0,24%` kelas positif), mulai dari akselerasi *hyperparameter tuning* SVM RBF & Decision Tree menggunakan GPU (RAPIDS cuML) hingga eksperimen stabilitas pelatihan dan kalibrasi *threshold* pada arsitektur Deep Learning (MLP PyTorch).
- Evaluasi berkala pada setiap titik **Checkpoint (Minggu 1, 3, dan 5)** memastikan validitas integrasi data cuaca dengan label satelit VIIRS serta mencegah terjadinya *data leakage* sebelum pengujian akhir pada *test set*.

---

## 12. RUBRIK PENILAIAN (USULAN)

| Komponen | Tahap | Bobot |
|----------|-------|-------|
| Orisinalitas ide mahasiswa & keterkaitan dengan SDGs (Bab 2.2) | L | 10% |
| Problem formulation (target, objective, data), latar belakang & referensi | L | 10% |
| Data understanding & data preparation (tanpa data leakage) | L | 10% |
| Model design: baseline & advanced + justifikasi hypothesis space/inductive bias | M | 15% |
| Model deep learning: arsitektur, training ≥10 epoch, plot loss/metric | M + O | 15% |
| Optimization: tuning hyperparameter, regularisasi, perbandingan eksperimen | O | 10% |
| Evaluasi: metrik relevan, perbandingan 3 model, error analysis, iterasi lifecycle | P | 20% |
| Reproducibility: GitHub, README, requirements, struktur folder | – | 5% |
| Video pembahasan & kualitas penulisan laporan | – | 5% |
| **Total** | | **100%** |

> Bobot dapat disesuaikan dengan kebijakan mata kuliah.

---

## LAMPIRAN A. SDGs SEBAGAI SUMBER IDE

Referensi resmi: [Transforming our world: the 2030 Agenda for Sustainable Development](https://sdgs.un.org/2030agenda)

**Aturan ide:**
- Ide **harus berasal dari mahasiswa**, bukan dari daftar contoh di bawah. Contoh hanya inspirasi.
- Pilih **satu** SDG utama dan sebutkan target (nomor target) yang relevan.
- Masalah harus nyata, spesifik, dan dapat dirumuskan sebagai tugas ML (klasifikasi, regresi, forecasting, dll.).
- Dataset harus tersedia (publik atau dikumpulkan sendiri secara etis) dan cukup untuk melatih tiga model, termasuk deep learning.
- Disarankan setiap mahasiswa/kelompok memiliki ide yang berbeda; dosen memeriksa di Checkpoint 1.

| SDG | Nama (Indonesia) | Contoh arah ide ML (inspirasi) |
|-----|------------------|--------------------------------|
| 1 | Tanpa Kemiskinan | Prediksi tingkat kemiskinan wilayah dari data sosial-ekonomi (tabular) |
| 2 | Tanpa Kelaparan | Klasifikasi penyakit daun tanaman (image); prediksi hasil panen (tabular) |
| 3 | Kehidupan Sehat dan Sejahtera | Deteksi penyakit dari data klinis atau citra medis; prediksi risiko diabetes |
| 4 | Pendidikan Berkualitas | Prediksi risiko putus studi/performa siswa; analisis ulasan pembelajaran (teks) |
| 5 | Kesetaraan Gender | Deteksi ujaran kebencian atau bias gender pada teks |
| 6 | Air Bersih dan Sanitasi Layak | Prediksi kelayakan/kualitas air minum (tabular) |
| 7 | Energi Bersih dan Terjangkau | Forecasting konsumsi atau produksi energi (time series) |
| 8 | Pekerjaan Layak dan Pertumbuhan Ekonomi | Klasifikasi lowongan kerja atau prediksi pengangguran |
| 9 | Industri, Inovasi, dan Infrastruktur | Deteksi kerusakan jalan (image); predictive maintenance |
| 10 | Berkurangnya Kesenjangan | Pengenalan bahasa isyarat (image); analisis akses layanan publik |
| 11 | Kota dan Permukiman yang Berkelanjutan | Prediksi kualitas udara kota; prediksi kepadatan lalu lintas |
| 12 | Konsumsi dan Produksi yang Bertanggung Jawab | Klasifikasi jenis sampah (image); prediksi limbah makanan |
| 13 | Penanganan Perubahan Iklim | Prediksi curah hujan/suhu; deteksi titik api atau kebakaran hutan |
| 14 | Ekosistem Lautan | Klasifikasi spesies ikan; deteksi sampah laut atau kesehatan terumbu karang |
| 15 | Ekosistem Daratan | Klasifikasi spesies flora/fauna; deteksi deforestasi dari citra |
| 16 | Perdamaian, Keadilan, dan Kelembagaan yang Tangguh | Deteksi hoaks/berita palsu (teks); deteksi fraud |
| 17 | Kemitraan untuk Mencapai Tujuan | Sistem rekomendasi kolaborasi/mitra; analisis data terbuka pemerintah |

---

## Lampiran: Ringkasan Perumusan Ide Proyek (Checkpoint 1)

| Komponen | Keterangan Proyek |
|----------|-------------------|
| **Nama / NIM** | • Adam Noverian (`244311033`)<br>• Fachrozzi Rizky Wibowo (`244311041`) |
| **Judul Proyek** | Prediksi Risiko Titik Api Harian untuk Peringatan Dini Karhutla di Sumatra dan Kalimantan |
| **SDG & Target yang Dipilih** | • **SDG Utama:** SDG 13 (*Climate Action*) — Target 13.1 (Memperkuat ketahanan dan kapasitas adaptasi terhadap bahaya terkait iklim dan bencana alam).<br>• **SDG Pendukung:** SDG 15 (*Life on Land*) — Target 15.1 & 15.2 (Konservasi dan pengelolaan berkelanjutan ekosistem daratan serta pencegahan degradasi hutan). |
| **Masalah Nyata yang Diangkat** | Kebakaran hutan dan lahan (karhutla) di wilayah rawan **Sumatra dan Kalimantan** menimbulkan kerusakan ekosistem, kerugian ekonomi, serta kabut asap. Pemantauan satelit titik panas bersifat reaktif setelah kebakaran terjadi, sehingga dibutuhkan sistem prediksi dini harian berbasis parameter cuaca untuk mendeteksi potensi kemunculan titik api lebih awal. |
| **Tugas ML (Target & Jenis Tugas)** | **Klasifikasi Biner (*Binary Classification*)** pada data tabular spatio-temporal harian (`194.376` observasi grid koordinat di Sumatra & Kalimantan, periode `2019-01-01` s.d. `2024-11-05`) untuk memprediksi target `is_hotspot` (`0` = tidak ada titik api, `1` = terdeteksi titik api). |
| **Objective & Metrik Utama** | Memaksimalkan deteksi kemunculan titik api harian pada kondisi kelas yang sangat tidak seimbang (*extreme class imbalance*, rasio positif `0,24%`) guna menekan *false negative*. Metrik utama: **PR-AUC (Average Precision)**, **Recall**, **F1-Score**, dan **ROC-AUC**, disertai evaluasi *inference time*. |
| **Dataset (Sumber, Ukuran, Jenis Data)** | Data tabular multi-sumber (`dataset_gabungan.csv`, `194.376` baris valid × `10` fitur):<br>1. **Meteorologi Harian:** Open-Meteo Historical Weather API (`data_cuaca_gabungan.csv` — curah hujan, suhu maksimum, evapotranspirasi $ET_0$, kelembapan relatif minimum, kecepatan angin maksimum, *vapour pressure deficit*, dan kelembapan tanah kedalaman 0–7 cm serta 7–28 cm).<br>2. **Titik Panas Satelit:** NASA FIRMS VIIRS JPSS-1 Indonesia (`viirs-jpss1_2018_2025_Indonesia.csv`). |
| **Rencana Tiga Model** | 1. **Baseline ML:** Decision Tree Classifier (`baseline_decision_tree.pkl`)<br>2. **Advanced ML:** Support Vector Machine dengan kernel RBF & 5-Fold CV (`advanced_svm_rbf_5fold.pkl`, dioptimasi dengan RAPIDS cuML)<br>3. **Deep Learning:** Multi-Layer Perceptron / MLP PyTorch dengan 5-Fold CV (`dl_mlp_5fold.pt`) |
| **Risiko & Pertimbangan Etika** | • **Bias Ketimpangan Kelas:** Dominasi kelas negatif (`99,76%`) berpotensi membuat model bias; ditangani menggunakan **SMOTE** pada *training set* serta kalibrasi *decision threshold*.<br>• **Keterbatasan Spasial & Temporal:** Data satelit memiliki resolusi grid tertentu dan potensi gangguan tutupan awan.<br>• **Privasi:** Menggunakan data observasi lingkungan terbuka tanpa informasi pribadi individu. |
| **Referensi Awal** | 1. Gigović, L., Pourghasemi, H. R., Drobnjak, S., & Bai, S. (2019). *Testing a New Ensemble Model Based on SVM and Random Forest in Forest Fire Susceptibility Assessment and Its Mapping in Serbia's Tara National Park*. Forests, 10(5), 408.<br>2. Schroeder, W., Oliva, P., Giglio, L., & Csiszar, I. A. (2014). *The New VIIRS 375 m active fire detection data product: Algorithm description and initial assessment*. Remote Sensing of Environment, 143, 85–96. |


**Kriteria persetujuan dosen:**
- [x] Ide berasal dari mahasiswa dan tidak duplikat
- [x] Selaras jelas dengan satu SDG dan targetnya
- [x] Dapat dirumuskan sebagai masalah ML dengan target yang jelas
- [x] Dataset tersedia, legal/etis digunakan, dan cukup besar
- [x] Layak untuk tiga model termasuk deep learning dalam 6 minggu
