# Dataset Aktivitas Antituberkulosis — ChEMBL CHEMBL360

**Berkas:** `Dataset_AntiTB_CHEMBL360.xlsx`
**Jumlah senyawa:** 22.039 struktur unik
**Tanggal pembuatan:** 6 September 2026
**Rilis basis data:** ChEMBL_37 (rilis 1 Mei 2026)

---

## 1. Ringkasan

Dataset ini memuat **aktivitas antituberkulosis tingkat sel utuh (*whole-cell*)** dari
22.039 senyawa terhadap *Mycobacterium tuberculosis*, disiapkan untuk pemodelan
klasifikasi (aktif / tidak aktif) maupun regresi (pMIC).

| Item | Nilai |
|---|---|
| Sumber | ChEMBL, target `CHEMBL360` |
| Organisme | *Mycobacterium tuberculosis* (target tipe ORGANISM / *whole-cell*) |
| Tipe aktivitas | MIC dan MIC90 |
| Endpoint | Konsentrasi hambat minimum, dinormalisasi ke nM |
| Ambang label aktif | MIC ≤ 10 µM (10.000 nM) |
| Aktif (Label = 1) | 9.933 senyawa (45,07%) |
| Tidak aktif (Label = 0) | 12.106 senyawa (54,93%) |
| Rentang pMIC | 2,17 – 9,00 |
| MIC median | 13 µM |

---

## 2. Latar belakang: mengapa dataset ini

Penelitian awalnya menargetkan **ClpP1P2** (protease kaseinolitik *M. tuberculosis*,
ChEMBL `CHEMBL4662931`) menggunakan data `Percent Effect`. Penelusuran ChEMBL
menunjukkan data target tersebut tidak memadai untuk pemodelan klasifikasi:

- Seluruh 68.617 record `Percent Effect` berasal dari **satu assay tunggal**
  (`CHEMBL4649972`, kolaborasi GHDDI, 2021) berupa *primary screen* dosis tunggal,
  dengan praktis satu pengukuran per senyawa (tanpa replikat).
- Sebaran nilainya didominasi derau: median −3,1%, kuartil −9,4% s/d +2,9%,
  persentil ke-99 berada di +20,8%. Ambang "aktif ≥ 20%" karenanya jatuh **di dalam
  pita derau assay** (ambang hit berbasis median + 3σ robust ≈ +25%).
- ChEMBL juga memuat **713 nilai IC50** untuk target yang sama sebagai tahap
  konfirmasi dosis-respons. Dari jumlah itu, **680 bertanda `> 100.000 nM`**
  (gagal konfirmasi) dan hanya **33 record (15 molekul unik)** memiliki IC50 terukur.
- Silang-rujuk terhadap label ambang 20%: dari 813 senyawa berlabel aktif, 85 diuji
  konfirmasi, **7 terkonfirmasi** dan **78 gagal** — presisi label hanya **8,2%**.
  Senyawa yang benar-benar terkonfirmasi memiliki *percent effect* median 70,3%
  (minimum 32,7%).
- Target kerabat `ClpC1` (`CHEMBL4630874`) hanya memuat 37 record aktivitas.

Karena jumlah positif sejati untuk ClpP1P2 hanya 15 senyawa, pendekatan
*target-based* diganti dengan pendekatan **fenotipik (*whole-cell*)** yang datanya
jauh lebih besar dan berlabel kuantitatif.

---

## 3. Alur prapemrosesan

Diunduh melalui ChEMBL REST API (`https://www.ebi.ac.uk/chembl/api/data/activity`),
dipaginasi 1.000 record per permintaan.

| # | Tahap | Sisa record | Terbuang |
|---|---|---|---|
| 0 | Unduh MIC + MIC90 untuk `CHEMBL360` | 55.282 | — |
| 1 | Buang record ber-`data_validity_comment` | 55.195 | 87 |
| 2 | Pertahankan hanya `standard_relation = '='` | 41.948 | 13.247 |
| 3 | Buang nilai kosong/non-positif & tanpa SMILES | 41.888 | 60 |
| 4 | Standardisasi struktur RDKit | 41.888 | 0 |
| 5 | Normalisasi satuan ke nM | 41.885 | 3 |
| 6 | Dedup per struktur kanonik (agregasi median) | **22.039 struktur** | — |

### 3.1 Penyaringan kualitas (tahap 1–3)

- **`data_validity_comment`** — kurator ChEMBL menandai record yang mencurigakan
  (satuan tidak lazim, nilai di luar rentang wajar). Record bertanda dibuang.
- **`standard_relation = '='`** — hanya nilai terukur pasti yang dipakai. Record
  bersensor (`>`, `<`, `>=`, `<=`) dibuang karena nilainya tidak diketahui secara
  tepat; ini membuang 13.247 record, mayoritas berupa "MIC > konsentrasi uji
  tertinggi" yang tidak dapat dipetakan ke nilai numerik tunggal.

### 3.2 Standardisasi struktur (tahap 4)

Setiap SMILES diproses dengan RDKit `MolStandardize` secara berurutan:

1. **`FragmentParent`** — membuang counter-ion garam (mis. hidroklorida, natrium),
   menyisakan fragmen induk yang bertanggung jawab atas aktivitas.
2. **`Uncharger`** — menetralkan muatan formal.
3. **`MolToSmiles`** — menghasilkan SMILES kanonik.

Tanpa langkah ini, satu senyawa yang sama dapat terhitung sebagai beberapa entri
berbeda (bentuk bebas vs bentuk garam), yang berisiko menyebabkan **kebocoran data**
bila struktur kembar terpisah antara data latih dan data uji.

Bobot molekul (`Descriptors.MolWt`) dihitung dari struktur terstandardisasi dan
disimpan sebagai kolom `Bobot_Molekul`; nilai ini diperlukan pada tahap 5.

### 3.3 Normalisasi satuan (tahap 5)

Data MIC di ChEMBL terbagi dua satuan: 22.449 record dalam **nM** dan 23.473 record
dalam **µg/mL**. Record µg/mL dikonversi memakai bobot molekul:

```
MIC (nM) = MIC (µg/mL) ÷ BobotMolekul (g/mol) × 10⁶
```

Tanpa konversi ini, sekitar separuh dataset akan terbuang. Nilai di luar rentang
wajar (≤ 0 atau ≥ 10⁹ nM) dibuang (3 record).

### 3.4 Deduplikasi dan agregasi replikat (tahap 6)

Pengelompokan dilakukan berdasarkan **SMILES kanonik**, bukan ChEMBL ID, sehingga
senyawa identik yang terdaftar dengan ID berbeda tetap tergabung.

Nilai MIC antar-pengukuran diringkas memakai **median**, bukan nilai minimum atau
maksimum. Median dipilih karena bersifat kokoh terhadap pencilan dan tidak
menimbulkan bias sistematis; pemilihan nilai ekstrem (mis. MIC terendah) akan
menggeser label secara sistematis ke arah "aktif" — bias yang membesar seiring
banyaknya pengukuran, sehingga senyawa yang sering diteliti akan lebih mungkin
dicap aktif tanpa alasan kimiawi.

Sebanyak **6.684 struktur** memiliki lebih dari satu pengukuran (maksimum 1.434
pengukuran dari 711 dokumen berbeda). Rentang antar-pengukuran dicatat pada kolom
`Sebaran_log10`.

### 3.5 Pelabelan

```
pMIC  = 9 − log₁₀(MIC dalam nM)          # setara −log₁₀(MIC dalam M)
Label = 1 jika MIC ≤ 10.000 nM (10 µM), selain itu 0
```

Ambang 10 µM lazim digunakan pada penapisan antituberkulosis. Alternatif ambang
dapat dihitung ulang langsung dari kolom `MIC_uM`:

| Ambang | Aktif | Proporsi |
|---|---|---|
| MIC ≤ 1 µM | 3.189 | 14,5% |
| **MIC ≤ 10 µM (dipakai)** | **9.933** | **45,1%** |
| MIC ≤ 25 µM | 13.826 | 62,7% |

---

## 4. Kamus kolom

Sheet **`Dataset`**:

| Kolom | Tipe | Keterangan |
|---|---|---|
| `No` | integer | Nomor urut (diurutkan menaik berdasarkan MIC) |
| `ChEMBL_ID` | teks | Identitas senyawa di ChEMBL (perwakilan bila ada beberapa ID untuk satu struktur) |
| `SMILES` | teks | Struktur kanonik hasil standardisasi RDKit |
| `MIC_nM` | float | MIC agregat (median) dalam nanomolar |
| `MIC_uM` | float | MIC agregat dalam mikromolar |
| `pMIC` | float | −log₁₀(MIC dalam mol/L); nilai lebih besar = lebih poten |
| `Label` | 0/1 | 1 = aktif (MIC ≤ 10 µM), 0 = tidak aktif |
| `Keterangan` | teks | Bentuk teks dari `Label` |
| `Jumlah_Pengukuran` | integer | Banyaknya record yang diagregasi untuk struktur tersebut |
| `Sebaran_log10` | float | log₁₀(MIC maksimum ÷ MIC minimum); 0 = konsisten, >1 = selisih >10× antar-sumber |
| `Bobot_Molekul` | float | Bobot molekul (g/mol) dari struktur terstandardisasi |

Sheet **`Info`** memuat ringkasan metadata yang sama dalam bentuk tabel.

---

## 5. Keterbatasan

1. **Bias publikasi.** Proporsi kelas yang hampir seimbang (45% aktif) bukan
   prevalensi alami, melainkan akibat kecenderungan publikasi melaporkan senyawa
   aktif. Model yang dilatih di sini tidak boleh diklaim mewakili laju hit pada
   penapisan pustaka acak.

2. **Heterogenitas assay.** Nilai MIC berasal dari ratusan publikasi dengan protokol,
   galur, media, dan waktu inkubasi yang berbeda. Sebanyak 1.286 struktur memiliki
   `Sebaran_log10 > 1` (perbedaan lebih dari 10× antar-laboratorium). Analisis
   sensitivitas dapat dilakukan dengan menyaring subset berlabel konsisten.

3. **Record bersensor dibuang.** 13.247 record bertanda `>` atau `<` tidak dipakai.
   Sebagian besar merupakan senyawa tidak aktif ("MIC > batas uji"), sehingga
   pembuangannya sedikit mengurangi keterwakilan kelas negatif ekstrem.

4. **Tanpa kanonikalisasi tautomer.** Standardisasi mencakup pembuangan garam dan
   penetralan muatan, tetapi tidak mengkanonikalisasi tautomer (proses ini mahal
   secara komputasi untuk puluhan ribu molekul). Sebagian kecil pasangan tautomer
   berpotensi masih terhitung sebagai struktur berbeda.

5. **Split belum dilakukan.** Berkas ini adalah dataset penuh. Pembagian data latih
   dan uji harus dilakukan oleh pengguna, secara *stratified* berdasarkan `Label`.
   Untuk data kimia, *scaffold split* (Bemis–Murcko) disarankan sebagai analisis
   tambahan karena *random split* cenderung memberi estimasi optimistis.

---

## 6. Reproduksibilitas

| Komponen | Versi |
|---|---|
| ChEMBL | ChEMBL_37 (rilis 1 Mei 2026) |
| Python | 3.13.9 |
| RDKit | 2026.03.5 |
| pandas | 2.3.3 |
| NumPy | 2.3.5 |

Skrip pembangkit: `build_chembl360.py` (unduh + prapemrosesan) dan
`ekspor_excel.py` (ekspor Excel). Berkas antara `chembl360_mic_raw.json` menyimpan
respons API mentah sebelum penyaringan, sehingga seluruh tahap dapat ditelusuri ulang
tanpa mengunduh kembali.

---

## 7. Sitasi

Data bersumber dari ChEMBL dan wajib disitasi:

> Zdrazil B, Felix E, Hunter F, et al. The ChEMBL Database in 2023: a drug discovery
> platform spanning multiple bioactivity data types and time periods.
> *Nucleic Acids Research*. 2024;52(D1):D1180–D1192.

Cantumkan pula nomor rilis basis data (ChEMBL_37) dan tanggal pengunduhan
(6 September 2026) pada bab metodologi, karena isi ChEMBL berubah antar-rilis.
