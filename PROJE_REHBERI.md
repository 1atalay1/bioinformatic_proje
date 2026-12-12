# Proje Rehberi: Tek Hücre Temel Modellerinden Gen Düzenleyici Ağların Tersine Mühendisliği

**Reverse Engineering Gene Regulatory Networks from Single-Cell Foundation Models: Do scGPT and Geneformer Learn Gene Regulation?**

Bu belge projeyi sıfırdan başlayıp uzman seviyesine kadar anlatır. Ekipteki herkes (Osman, Emir, Bilge) projenin tamamını
anlayabilsin ve kendi kısmını sunabilsin diye yazıldı. Bölüm 9'da kişi başına sorumlu olunan dosyalar ve satır aralıkları var.

İngilizce teknik özet için `README.txt`, sayıların tamamı için `results_official/analysis/REPORT_official.txt` (gerçek veri)
ve `results/RESULTS.txt` (simülasyon) dosyalarına bakın.

---

## İçindekiler

0. [Tek paragrafta proje](#0-tek-paragrafta-proje)
1. [Seviye 1 – Temel kavramlar (sıfırdan)](#1-seviye-1--temel-kavramlar-sıfırdan)
2. [Seviye 2 – Araştırma sorusu ve deney tasarımı](#2-seviye-2--araştırma-sorusu-ve-deney-tasarımı)
3. [Veri setleri](#3-veri-setleri)
4. [Kullanılan araçlar ve modeller](#4-kullanılan-araçlar-ve-modeller)
5. [Seviye 3 – Veri işleme hattı adım adım](#5-seviye-3--veri-işleme-hattı-adım-adım)
6. [Sonuçlar](#6-sonuçlar)
7. [Seviye 4 – Uzman notları](#7-seviye-4--uzman-notları)
8. [Sınırlamalar ve gelecek çalışmalar](#8-sınırlamalar-ve-gelecek-çalışmalar)
9. [Ekip görev dağılımı: dosyalar ve satırlar](#9-ekip-görev-dağılımı-dosyalar-ve-satırlar)
10. [Klasör yapısı](#10-klasör-yapısı)
11. [Nasıl çalıştırılır](#11-nasıl-çalıştırılır)
12. [Sunum önerisi ve olası jüri soruları](#12-sunum-önerisi-ve-olası-jüri-soruları)
13. [Kaynaklar](#13-kaynaklar)

---

## 0. Tek paragrafta proje

Hücrelerde bazı genler (transkripsiyon faktörleri, TF) başka genlerin ne kadar çalışacağını kontrol eder. Bu kontrol
ilişkilerinin haritasına **gen düzenleyici ağ (GRN)** denir. scGPT ve Geneformer, milyonlarca tek hücrenin gen ifadesiyle
önceden eğitilmiş büyük yapay zekâ modelleridir (**temel model**, *foundation model*). Bu modellerin eğitim sırasında gen
düzenlemesini "kendiliğinden öğrendiği" iddia edilir. Biz bu iddiayı test ettik. İki yoldan modellerin içine baktık:
**dikkat (attention) ağırlıkları** ve **in-silico perturbasyon** (bilgisayarda bir TF'yi kapatıp etkisini ölçmek). Böylece
modellerden bir GRN çıkardık. Bu ağları 7 gerçek tek hücre veri setinde (BEELINE) bilinen referans ağlarla
karşılaştırdık. Aynı veride klasik yöntemleri (Pearson, Spearman, karşılıklı bilgi, GENIE3, GRNBoost2) de çalıştırdık.
En önemli kontrol, aynı modelin **eğitilmemiş (rastgele ağırlıklı) kopyasıdır**: gerçek model onu geçemiyorsa hiçbir şey
öğrenmemiştir. Sonuç kısaca şöyle:

- **scGPT öğrenmiş.** Attention çıktısı eğitilmemiş kopyasını açıkça geçiyor ve GENIE3'ten biraz daha iyi sıralama yapıyor.
- **Geneformer'da öğrenme kanıtı yok.**
- Sinyal en güçlü olarak STRING ağında, en zayıf olarak hücre tipine özgü ChIP-seq ağında görülüyor.

Ayrıca kontrollü bir **simülasyon** kısmı ve bir **hibrit GNN** (model gömüleri ile klasik yöntemleri birleştiren grafik
sinir ağı) var. GNN, scGPT gömüleriyle eğitimde hiç görmediği genler arasındaki kenarları eğitilmemiş gömülerden daha
iyi tahmin ediyor (7 veri setinin 7'sinde), ama basit attention okumasını anlamlı olarak geçmiyor.

---

## 1. Seviye 1 – Temel kavramlar (sıfırdan)

### 1.1 Gen, ifade, transkripsiyon faktörü
- **Gen**, DNA'daki bir talimattır. Gen "çalıştığında" (ifade edildiğinde) önce RNA, sonra protein üretilir.
- **Gen ifadesi**, bir genin bir hücrede ne kadar RNA ürettiğidir. RNA dizileme (RNA-seq) bunu sayar.
- **Transkripsiyon faktörü (TF)**, başka genlerin DNA'sına bağlanıp onları açan (aktive eden) veya kapatan (baskılayan)
  proteindir. Örnekler: NANOG ve POU5F1 kök hücrede, HNF4A ve FOXA1/2 karaciğerde.
- **Hedef gen**, bir TF'nin kontrol ettiği gendir.

### 1.2 Gen düzenleyici ağ (GRN)
- Düğümler genlerdir. **Yönlü kenar** "TF → hedef" demektir, yani TF hedefi düzenler.
- Kenarın **işareti** olabilir: + aktivasyon, − baskılama.
- GRN doğrudan gözlenemez. Deneylerle (ChIP-seq, gen susturma) kısmen ölçülür ya da ifade verisinden **tahmin edilir**
  (GRN çıkarımı).

### 1.3 Tek hücre RNA dizileme (scRNA-seq)
- Klasik RNA-seq binlerce hücrenin ortalamasını ölçer. scRNA-seq ise **her hücreyi ayrı** ölçer.
- Çıktısı bir **ifade matrisidir**: satırlar genler, sütunlar hücreler (BEELINE dosyalarında `ExpressionData.csv`).
- **Dropout**: düşük ifade edilen bir gen teknik nedenle 0 okunabilir. Bu yüzden veri gürültülü ve seyrektir.
- **Normalizasyon**: hücreler arasında dizileme derinliği farklıdır. Değerler ölçeklenir ve log alınır, log(x+1).

### 1.4 GRN çıkarımı neden zor?
- **Korelasyon nedensellik değildir.** İki gen birlikte artıyorsa ikisini de üçüncü bir TF düzenliyor olabilir.
- Yön belirsizdir: A–B ilişkisi A→B mi, B→A mı?
- Gerçek referans ağlar eksiktir ve gürültülüdür. Örneğin ChIP-seq, TF'nin DNA'ya bağlandığını gösterir; bağlanmak her
  zaman düzenlemek demek değildir.

### 1.5 Transformer, token, attention, ön eğitim
- **Transformer**, dil modellerinin (ör. GPT) temelindeki sinir ağı mimarisidir. Girdiyi **token** dizisi olarak alır.
  Tek hücre modellerinde **her gen bir token'dır**.
- **Attention (dikkat)**: her token diğer token'lara bir ağırlık verir, yani "kime ne kadar bakıyorum". Bir katmanda
  birden çok **head (kafa)** vardır, model birden çok **katmandan** oluşur.
  - Query (soran) ve key (sorulan) kavramları önemlidir. Biz **hedef genin query'sinin TF'nin key'ine** verdiği dikkati
    kullandık. Mantığı şu: "hedef gen kendisini açıklayan genlere bakar".
- **Ön eğitim (pretraining)**: model, etiket olmadan büyük veriyle eğitilir. Genelde bir kısım girdi gizlenir ve model
  onu tahmin etmeye çalışır (maskelenmiş tahmin).
  - scGPT gizlenen genlerin **ifade değerini** tahmin eder.
  - Geneformer gizlenen **genin kimliğini** tahmin eder (BERT gibi).
- **Gömü (embedding)**: modelin her gen için öğrendiği sayı vektörüdür. Benzer işlevli genlerin vektörleri birbirine
  yakın olmalıdır.

### 1.6 Temel model (foundation model)
Çok büyük veriyle bir kez eğitilir, sonra birçok göreve uyarlanır.
- **scGPT** (Cui ve ark., 2024): yaklaşık 33 milyon insan hücresi, 12 katman, 512 boyut. Gen kimliği ile ifade değerini
  (51 kutuya bölünmüş, *binned*) birlikte alır.
- **Geneformer** (Theodoris ve ark., 2023): yaklaşık 30 milyon insan hücresi. Biz V1-10M sürümünü kullandık: 6 katman,
  256 boyut, en fazla 2048 token. Hücreyi genlerin **sıralamasıyla** temsil eder (*rank-value encoding*): en yüksek
  ifade edilen gen başta gelir, değerin kendisi kullanılmaz.

### 1.7 In-silico perturbasyon
Laboratuvarda bir TF susturulur ve hangi genlerin değiştiğine bakılır. Biz bunu modelin içinde yaptık:
- **scGPT**: TF'nin değeri 0'a çekilir. Gizlenmiş hedef genlerin tahmini değeri ne kadar değişiyor? Büyük değişim,
  TF→gen kenarı için kanıttır.
- **Geneformer**: TF'nin token'ı hücreden **silinir**. Diğer genlerin gömüsü ne kadar kayıyor (1 − kosinüs benzerliği)?

### 1.8 Grafik sinir ağı (GNN)
Düğümler ve kenarlardan oluşan bir grafik üzerinde çalışan sinir ağıdır. Her düğüm komşularından bilgi toplar
(GCN katmanı). Biz bunu **bağlantı tahmini** (*link prediction*) için kullandık: TF→gen çifti gerçek bir kenar mı?

### 1.9 Değerlendirme metrikleri
Her yöntem, olası tüm TF→gen çiftlerine bir **skor** verir. Skorlar sıralanır ve referans ağla karşılaştırılır.

| Metrik | Anlamı | Şans düzeyi |
|---|---|---|
| **AUROC** | Rastgele seçilmiş bir gerçek kenarın, rastgele seçilmiş bir sahte çiftten daha yüksek skor alma olasılığı | 0,5 |
| **AUPR** | Precision–recall eğrisinin altındaki alan; seyrek ağlarda daha bilgilendiricidir | ağ yoğunluğu |
| **AUPR oranı** | AUPR / yoğunluk. "Şanstan kaç kat iyi" | 1 |
| **EPR** (early precision ratio) | En üstteki k tahminin (k = gerçek kenar sayısı) isabet oranı / yoğunluk. "Listenin tepesi ne kadar iyi" | 1 |
| **TF içi AUROC** (*within-TF*) | Her TF için kendi hedeflerini ayırma AUROC'u, sonra ortalama. TF düzeyindeki yanlılığı siler | 0,5 |

Küçük örnek: 100 çiftin 10'u gerçek olsun (yoğunluk 0,1). Bir yöntemin ilk 10 tahmininin 3'ü gerçekse precision 0,3 ve
EPR = 0,3 / 0,1 = 3 olur, yani şanstan 3 kat iyi.

### 1.10 İstatistik
- **Bootstrap güven aralığı (GA)**: veriler yeniden örneklenip ortalama tekrar hesaplanır, %95 aralık bulunur.
  Gerçek veride bir veri setinin koşuları (ağları) aynı hücreleri ve aynı model skorlarını paylaşır, yani **bağımsız
  değildir**. Bu yüzden GA, veri setlerini bütün olarak yeniden örnekler (küme bootstrap'ı) ve testler 7 veri seti
  üzerinden yapılır (her veri setinin koşularının ortalaması).
- **Wilcoxon işaretli sıra testi**: iki yöntemi **aynı koşular üzerinde eşleştirerek** karşılaştırır (parametrik değil).
- **Holm düzeltmesi**: çok sayıda test yapıldığında yanlış pozitif riskini kontrol eder.
- **Friedman testi**: birden çok yöntemin sıralamaları arasında fark var mı?
- **7 veri setiyle en küçük p**: iki yönlü Wilcoxon testinde 7 veri setinin 7'sinde kazanmak p = 0,016 verir. Bu,
  ulaşılabilecek en güçlü sonuçtur; daha küçük p yazan bir sonuç koşuları bağımsız sayıyordur.
- **Nemenyi kritik farkı (CD)**: ortalama sıraları CD'den daha yakın olan yöntemler anlamlı olarak farklı değildir.

---

## 2. Seviye 2 – Araştırma sorusu ve deney tasarımı

**Soru:** scGPT ve Geneformer gen düzenlemesini öğreniyor mu? Öğreniyorlarsa bu bilgi attention veya perturbasyon yoluyla
okunabiliyor mu, ve klasik yöntemlerden iyi mi?

### 2.1 Projenin iki kısmı

| | **Kısım A – Gerçek modeller, gerçek veri** | **Kısım B – Mini modeller, simüle veri** |
|---|---|---|
| Modeller | Yayımlanmış scGPT whole-human ve Geneformer V1-10M ağırlıkları | Aynı mimari ve eğitim amacıyla bizim eğittiğimiz küçük modeller ("scGPT-mini", "Geneformer-mini": 64 boyut, 2 katman) |
| Veri | 7 gerçek BEELINE scRNA-seq veri seti | BEELINE sentetik/küratörlü Boolean ağları (BoolODE benzeri simülasyon) + SERGIO |
| Referans | ChIP-seq, STRING, lofgof (eksik ve gürültülü) | Tam ve kesin bilinen gerçek ağ |
| Cevapladığı soru | "Yayımlanmış model düzenleme bilgisi içeriyor mu?" | "Bu eğitim amacı ve okuma yöntemleri, hangi koşullarda düzenlemeyi geri kazandırır?" |
| Çıktı klasörü | `results_official/` | `results/` |
| Hesaplama | Colab GPU (T4 / G4) | CPU, `python run_all.py` |

### 2.2 Yöntem grupları
1. **Attention**: hedef query → TF key dikkati. Hücreler, kafalar ve katmanlar üzerinden ortalanır. Bu seçim veriye
   bakılmadan **önceden sabitlendi** (`q2k_mean`); diğer varyantlar yalnızca ablasyon olarak raporlanır.
2. **Perturbasyon**: scGPT'de değer → 0; Geneformer'da token silme + konum düzeltmeli null.
3. **Klasik**: Pearson, Spearman, karşılıklı bilgi (MI), GENIE3 (rastgele orman), GRNBoost2 (gradient boosting).
4. **Hibrit GNN**: model gömüleri + klasik skorlar (denetimli).

### 2.3 Kontroller (tasarımın kalbi)
- **Eğitilmemiş kopya** (*random-init / untrained copy*): aynı mimari, rastgele ağırlıklar. Gerçek model bunu geçmiyorsa
  sonuç mimariden veya okuma yönteminden geliyordur, öğrenmeden gelmiyordur.
- **Null tahminciler**: yalnızca TF'nin ortalama ifadesi (`tf_expression`) ya da hedefin ortalama ifadesi
  (`target_expression`). Çift bilgisi içermezler. Bunlar yüksek skor alıyorsa veri setinde bir yanlılık (confound) vardır.
- **Rastgele taban çizgisi**: veri seti başına 50 rastgele skor matrisinin ortalaması.
- **Ortak gen paneli**: tüm yöntemler aynı genler ve aynı çiftler üzerinde puanlanır. Böylece karşılaştırma adil olur.

---

## 3. Veri setleri

### 3.1 Kısım A – BEELINE gerçek scRNA-seq verileri (Pratapa ve ark., 2020; Zenodo)

| Veri seti | Hücre tipi | Tür | Hücre | Anlamlı TF | Gen (TF+500) | Ortak panel | Değerlendirilen TF (ChIP / NonSpec / STRING) |
|---|---|---|---|---|---|---|---|
| hESC | İnsan embriyonik kök hücre | insan | 758 | 410 | 910 | 846 | 34 / 276 / 339 |
| hHep | İnsan olgun hepatosit | insan | 425 | 448 | 948 | 918 | 30 / 312 / 398 |
| mDC | Fare dendritik hücre | fare | 383 | 321 | 821 | 723 | 20 / 240 / 256 |
| mESC | Fare embriyonik kök hücre | fare | 421 | 620 | 1120 | 936 | 88 / 511 / 488 (lofgof 32) |
| mHSC-E | Fare hematopoietik kök hücre, eritroid | fare | 1071 | 204 | 704 | 667 | 29 / 143 / 153 |
| mHSC-GM | Fare HSC, granülosit-monosit | fare | 889 | 132 | 632 | 593 | 22 / 82 / 91 |
| mHSC-L | Fare HSC, lenfoid | fare | 847 | 60 | 560 | 503 | 16 / 35 / 39 |

**Referans ağlar** (BEELINE-Networks):
- **Cell-type ChIP-seq**: o hücre tipinde ölçülmüş TF bağlanma verisi. Yoğundur: değerlendirilen çiftlerin hESC'de
  %16'sı, mDC'de %8,5'i, hHep'te %38'i, mESC'de %35'i, mHSC'de %52–58'i gerçek kenar.
- **Non-specific ChIP-seq**: hücre tipinden bağımsız, veritabanlarından toplanmış TF–hedef ilişkileri (yoğunluk ~%2).
- **STRING**: protein–protein fonksiyonel ilişki ağı (yoğunluk ~%2).
- **lofgof**: yalnızca mESC'de; TF susturma/aşırı ifade (loss/gain of function) deneyleri.

Toplam **22 koşu** var: 7 veri seti × 3 ağ, artı mESC-lofgof.

**Gen seçimi** BEELINE'ın kendi kuralıyla yapıldı (`generateExpInputs.py`): Bonferroni düzeltmeli p < 0,01 ile anlamlı
değişken TF'ler ve en değişken 500 gen. **Değerlendirme evreni** de BEELINE'daki gibidir: yalnızca referans ağda en az bir
kenarı olan TF'ler aday düzenleyici sayılır ve kendine kenar (self-loop) yoktur.

**Fare verisi:** iki model de insan verisiyle eğitildi. Fare gen sembolleri MGI 1:1 ortolog tablosuyla insan sembollerine
çevrildi (`HOM_MouseHumanSequence.rpt`).

### 3.2 Kısım B – Simüle veri (`data/benchmark/`)
- **6 sentetik ağ** (LI doğrusal, LL uzun doğrusal, CY döngü, BF bifurkasyon, BFC bifurkasyon-yakınsama, TF üç-uçlu)
  ve **4 küratörlü Boolean model** (GSD gonad, HSC hematopoez, mCAD korteks, VSC omurilik). Bunlar BoolODE protokolünün
  yeniden yazımıyla simüle edildi: Boolean kural → Hill fonksiyonlu ODE/SDE → her yörüngeden bir zaman noktası = bir hücre.
- **SERGIO DS1** (100 gen) ve isteğe bağlı **DS2** (400 gen). Teknik gürültü eklendi: kütüphane boyutu, aykırı değer,
  dropout, UMI örnekleme.
- Ana kıyaslama: 10 ağ × 3 replika × 1000 hücre + SERGIO DS1 × 3 = **33 veri seti**. Ayrıca hücre sayısı ve dropout
  taramaları yapıldı.

---

## 4. Kullanılan araçlar ve modeller

| Araç | Ne için |
|---|---|
| Python 3.10+, NumPy, pandas, SciPy | Veri işleme, istatistik |
| PyTorch | scGPT mimarisi, perturbasyon, GNN |
| HuggingFace `transformers` | Geneformer (BertForMaskedLM) |
| scikit-learn | GENIE3 (RandomForest), GRNBoost2 (GradientBoosting), MI |
| matplotlib | Şekiller |
| pytest | 40 birim/entegrasyon testi |
| Google Colab (GPU: T4, G4) | Gerçek modellerin çalıştırılması (`notebooks/colab_real_models.ipynb`) |
| Google Drive | Colab oturumları arasında ara sonuçların saklanması (önbellek) |
| scGPT whole-human ağırlıkları | Google Drive (scGPT yazarları) |
| Geneformer V1-10M + 30M sözlükleri | HuggingFace `ctheodoris/Geneformer` |
| BEELINE verisi ve ağları | Zenodo (md5 kontrollü indirme) |
| MGI ortolog tablosu | informatics.jax.org |

Not: GENIE3 ve GRNBoost2'nin orijinal `arboreto` paketi güncel dask/pandas ile çalışmadığı için scikit-learn üzerinde
yeniden yazıldı. GRNBoost2'de OOB tabanlı erken durdurma da var.

---

## 5. Seviye 3 – Veri işleme hattı adım adım

### 5.1 Kısım A (gerçek veri), bir veri seti için
`scripts/run_official_fm.py` sırasıyla şunları yapar:

1. **İndirme** (`scripts/download_real_data.py`): BEELINE verisi, modeller, sözlükler ve ortolog tablosu `external/`
   klasörüne iner.
2. **Yükleme ve gen seçimi** (`grnfm/data/datasets.py::load_beeline_real`):
   - `ExpressionData.csv` dosyası log(TPM/FPKM+1) değerleri içerir; log tabanı otomatik tespit edilir.
   - BEELINE gen seçimi ve değerlendirme evreni uygulanır.
   - Gen adı büyük/küçük harf uyuşmazlığı varsa otomatik düzeltilir. mESC'de ifade verisi "0610009B22Rik", TF listesi
     "AATF" biçiminde yazıyordu.
3. **Ortak gen paneli** (`grnfm/models/official.py::common_panel`): yalnızca **iki modelin de tanıdığı** genler kalır.
   Klasik yöntemler de aynı panelde çalışır.
4. **Ağların birleşimi** (`_union_dataset`): bir veri setinin tüm ağları aynı hücre ve genleri paylaşır. Bu yüzden
   modeller **bir kez** çalıştırılır, sonuç her ağ için ayrı puanlanır.
5. **scGPT okumaları** (`run_official_scgpt`):
   - Girdi: `<cls>` + panel genlerinin token'ları; değerler hücre başına 51 kutuya bölünür (`bin_values`).
   - Attention: 500 hücre, tüm değerler görünür, hedef→TF dikkati, katman ve kafa ortalaması.
   - Perturbasyon: 200 hücre × 8 rastgele maske (%40 gizli). TF değeri 0'a çekilir ve gizli genlerin tahmini ne kadar
     değişiyor diye bakılır.
   - Gen gömüleri: son katmanın hücreler üzerinden ortalaması. Bunlar hibrit GNN'nin girdisidir.
6. **Geneformer okumaları** (`run_official_geneformer`):
   - Her hücre **tüm transkriptomu** üzerinden sıralanır (rank-value, en fazla 2048 token). Okuma panel genleri üzerinden
     yapılır.
   - Attention gen kimliğine göre toplanır (konuma göre değil).
   - Silme perturbasyonu sondan bir önceki katmanda yapılır, **konum eşleşmeli null** ile: TF'nin yanındaki genin silinmesi
     de ölçülür ve fark alınır.
   - İki fare geni aynı insan Ensembl kimliğine düşerse panel geni önceliklidir.
7. **Eğitilmemiş kontroller** (`--random-init-control`): 5. ve 6. adımlar rastgele ağırlıklı kopyalarla tekrarlanır.
8. **Klasik yöntemler ve null tahminciler** (`grnfm/baselines/classical.py`): aynı panelde çalışır.
9. **Değerlendirme** (`grnfm/evaluation/metrics.py::edge_metrics`): her ağ için AUROC, AUPR, AUPR oranı, EPR, TF içi
   AUROC ve rastgele taban hesaplanır.
10. **Çıktılar**:
    - `results_official/<koşu>_metrics.csv` ve `_runinfo.json`;
    - büyük skor matrisleri, gömüler ve panel: `scores/`, `datasets/`, `cache/` (Drive'da kalır, git'e girmez).
11. **Analiz** (`scripts/analyze_official.py`):
    - `REPORT_official.txt`: tablolar, Wilcoxon, Friedman/Nemenyi, ağ ve tür kırılımı, ilk-20 isabet, bilinen TF'ler;
    - `figures/real_*.png` ve `interactive_network_real.html`.
12. **Hibrit GNN** (`scripts/run_official_gnn.py`, isteğe bağlı, GPU):
    - Her ağ tipinde bir veri seti dışarıda bırakılır. Model diğerleriyle eğitilir (biri erken durdurma için) ve dışarıda
      bırakılan veri seti puanlanır.
    - Bölme gen-ayrıktır: puanlanan genlerin etiketi eğitimde hiç görülmez (6.3).

Sağlamlık: her pahalı adım bitince önbelleğe yazılır (`StageCache`, parmak izi kontrollü). Colab bağlantısı koparsa koşu
kaldığı yerden devam eder.

### 5.2 Kısım B (simülasyon)
`python run_all.py` şu aşamaları çalıştırır:

| Aşama | Ne yapar |
|---|---|
| `data` | Simülasyon ve SERGIO gürültüsü |
| `pretrain` | Mini modeller, "replika dışarıda bırak" ön eğitimi |
| `main` | Tüm yöntemler × 33 veri seti; rejimler: random / scratch / pretrained / pretrained+ft |
| `controls` | Veri eşleşmeli klasik kontroller |
| `randinit` | 5 farklı rastgele başlangıç |
| `sweep` | Hücre sayısı ve dropout taramaları |
| `hybrid` | Aile dışarıda bırakmalı GNN |
| `rescore` | Kayıtlı skorlardan metrikleri yeniden hesaplar |
| `analysis` | `results/RESULTS.txt`, şekiller, interaktif ağ |

---

## 6. Sonuçlar

### 6.1 Kısım A – Gerçek modeller, gerçek veri (22 koşu, ortalama [%95 GA])

GA'lar veri setlerini bütün olarak yeniden örnekler; testler 7 veri seti üzerindendir (1.10).

| Yöntem | AUROC | AUPR oranı | EPR | TF içi AUROC |
|---|---|---|---|---|
| **scGPT attention (gerçek ağırlık)** | **0,599** [0,567–0,636] | 1,97 | 2,62 | **0,605** |
| GENIE3 | 0,577 [0,546–0,611] | **2,04** | **2,83** | 0,561 |
| scGPT perturbasyon (gerçek) | 0,565 | 1,45 | 1,93 | 0,542 |
| Karşılıklı bilgi / Pearson / Spearman | 0,558 / 0,556 / 0,556 | ~2,0 | ~2,7 | ~0,53 |
| Yalnız TF ifadesi (null) | 0,558 | 1,22 | 1,04 | 0,500 |
| Geneformer attention (gerçek) | 0,542 | 1,14 | 0,94 | 0,522 |
| GRNBoost2 | 0,536 | 1,54 | 2,47 | 0,521 |
| Geneformer perturbasyon (gerçek) | 0,511 | 1,06 | 1,25 | 0,502 |
| scGPT attention (eğitilmemiş kopya) | 0,495 | 1,00 | 0,85 | 0,501 |
| Geneformer attention (eğitilmemiş kopya) | 0,523 | 1,11 | 1,21 | 0,510 |
| Rastgele | 0,500 | 1,00 | 1,00 | 0,500 |

**Sıralama testi:** 7 veri seti üzerinden Friedman p = 6,6×10⁻⁷ (10 yöntem), Nemenyi CD = 5,12. Ortalama sıralar:

| Yöntem | Ortalama sıra |
|---|---|
| scGPT attention | **1,00** (her veri setinde birinci) |
| GENIE3 | 2,43 |
| scGPT perturbasyon | 4,29 |
| MI | 5,29 |
| Spearman | 5,43 |
| Pearson | 5,57 |
| Geneformer attention | 5,71 |
| GRNBoost2 | 7,14 |
| Geneformer perturbasyon | 8,57 |
| Rastgele | 9,57 |

7 veri setiyle Nemenyi çok tutucudur; en iyi yöntemler aşağıdaki eşleştirilmiş testlerle karşılaştırılır. (Eski
sürümdeki 22 koşu üzerinden Friedman p = 1,5×10⁻⁸ koşuları bağımsız saydığı için iyimserdi.)

**İlk 20 tahminin isabeti:** scGPT attention 0,41, GENIE3 0,38.

**Eşleştirilmiş testler (iki yönlü Wilcoxon, 7 veri seti; AUROC):**

| Karşılaştırma | Fark | Veri seti galibiyeti | p | Koşu galibiyeti | Yorum |
|---|---|---|---|---|---|
| scGPT attention – eğitilmemiş kopyası | +0,104 | 7/7 | 0,016 | 19/22 | **Ön eğitimde öğrenilmiş** |
| scGPT attention – GENIE3 | +0,022 | 7/7 | 0,016 | 15/22 | Biraz daha iyi |
| scGPT attention – GENIE3 (TF içi AUROC) | +0,044 | 7/7 | 0,016 | 19/22 | Bir TF'nin gerçek hedeflerini ayırmada daha iyi |
| scGPT attention – GENIE3 (EPR) | 2,62 / 2,83 | 4/7 | 0,94 | 10/22 | Listenin tepesinde fark yok |
| scGPT perturbasyon – eğitilmemiş kopyası | +0,058 | 7/7 | 0,016 | 19/22 | Öğrenilmiş |
| scGPT perturbasyon – GENIE3 | −0,012 | 1/7 | 0,031 | 6/22 | GENIE3 biraz daha iyi |
| Geneformer attention – eğitilmemiş kopyası | +0,019 | 5/7 | 0,30 | 9/22 | **Öğrenme kanıtı yok** |
| Geneformer perturbasyon – eğitilmemiş kopyası | +0,021 | 5/7 | 0,11 | 11/22 | Yok (EPR'de de yok: 5/7, p = 0,078) |

Not: eski sürüm aynı testleri 22 koşu üzerinden yapıyordu (ör. "p < 0,001", Geneformer perturbasyonu için "EPR'de
küçük sinyal, p = 0,008"). Koşular bağımsız olmadığı için bu p değerleri iyimserdi. Ana sonuçlar veri seti düzeyinde
de aynı; yalnızca Geneformer EPR iddiası düştü.

**Referans ağa göre (ortalama AUROC):**

| Ağ | scGPT attention | GENIE3 | Not |
|---|---|---|---|
| Cell-type ChIP-seq | 0,542 | 0,515 | Herkes şansa yakın |
| Non-specific ChIP-seq | 0,567 | 0,568 | Eşit |
| **STRING** | **0,696** | 0,656 | scGPT attention 7 veri setinin **7'sinde** GENIE3'ü geçiyor (p = 0,016) |
| lofgof (mESC) | 0,548 | 0,519 | En iyi: scGPT perturbasyon 0,601 |

**Türe göre:** fare koşuları her yöntemde insan koşularından yüksek (scGPT attention: fare 0,618, insan 0,549).

**Bilinen TF'ler** (ChIP-seq, ilk 10 tahmindeki gerçek hedef sayısı):
- HNF4A (hHep): scGPT attention 8/10, GENIE3 5/10.
- FOXA1 (hHep): Geneformer perturbasyon 10/10.
- NANOG (hESC): Geneformer perturbasyon 8/10.

**Kısa yorum**
1. Yayımlanmış scGPT, TF→hedef ilişkileri hakkında eğitilmemiş kopyasında olmayan bir bilgi taşıyor. Attention çıktısı
   GENIE3 kadar iyi veya biraz daha iyi; özellikle bir TF'nin hedeflerini sıralamada daha iyi.
2. Sinyal en çok STRING ile örtüşüyor. Model hücre tipine özgü bağlanmadan çok **birlikte işlev / birlikte ifade**
   bilgisini öğrenmiş görünüyor.
3. Geneformer V1-10M'de hiçbir okuma eğitilmemiş kopyasını AUROC'ta geçmiyor.
4. mHSC ChIP-seq'te "yalnız TF ifadesi" null tahmincisi 0,742'ye kadar çıkıyor (mHSC-GM): çok ifade edilen TF'lerin
   referansta çok hedefi var. Bu yüzden TF içi AUROC da raporlanıyor.

### 6.2 Kısım B – Mini modeller, simüle veri (33 veri seti, ortalama AUROC)

| Yöntem | AUROC | AUPR oranı |
|---|---|---|
| scGPT-mini perturbasyon (ön eğitimli) | 0,728 | 2,43 |
| GENIE3 | 0,702 | 2,37 |
| scGPT-mini attention | 0,684 | 2,27 |
| Spearman | 0,662 | 1,99 |
| MI | 0,653 | 2,11 |
| Pearson | 0,642 | 2,20 |
| GRNBoost2 | 0,613 | 1,92 |
| Geneformer-mini attention / perturbasyon | 0,535 / 0,524 | 1,27 / 1,25 |
| Rastgele | 0,502 | 1,21 |

- **Eğitilmemiş kontrol:** scGPT okumaları 0,50–0,52. Eğitilmemiş Geneformer silme okuması şansın **altında** (0,44),
  çünkü silme konum kaymasına yol açıyor. Gerçek veride konum eşleşmeli null bu yüzden eklendi.
- **Ön eğitim** perturbasyonu iyileştiriyor (+0,029; 33 veri seti üzerinden p = 0,005, 11 ağ üzerinden p = 0,04),
  attention'ı anlamlı iyileştirmiyor. Bir ağın 3 tekrarı bağımsız değildir; ağ düzeyindeki p daha dürüsttür.
- **Veri eşleşmeli kontrol:** "ön eğitimli" avantajının çoğu veri miktarından geliyor.
- **Hibrit GNN:**
  - yalnız klasik öncüller 0,688;
  - hibrit 0,660;
  - rastgele gömülü hibrit 0,643.
  
  Mini model gömüleri aktarılabilir bilgi katmıyor.

### 6.3 Hibrit GNN – gerçek veri (21 koşu; lofgof'ta yok)
Sonuçlar `results_official/hybrid/` klasöründe ve `REPORT_official.txt` dosyasının 7. bölümünde.

**Protokol** (`scripts/run_official_gnn.py`, varsayılan `--gene-folds 3`):
1. Her ağ tipinde bir veri seti dışarıda bırakılır. Model 5 veri setiyle eğitilir, 6. veri seti erken durdurma için
   kullanılır, 7. veri seti puanlanır.
2. Ayrıca bölme **gen-ayrıktır**. Her gen, insan sembolüne göre 3 kattan birine atanır. Fare genleri MGI ortologlarıyla
   insan sembolüne çevrilir; böylece bir gen her veri setinde ve her iki türde aynı kattadır.
3. k. kat için model yalnızca düzenleyicisi **ve** hedefi k. katın **dışında** olan çiftlerle eğitilir; erken durdurma da
   bu çiftlerle yapılır.
4. Dışarıda bırakılan veri setinde, düzenleyicisi ve hedefi k. katta olan çiftler puanlanır. Böylece puanlanan hiçbir
   genin etiketi eğitimde görülmez.
5. Puanlanan çiftler tüm çiftlerin yaklaşık 1/3'üdür. GENIE3, scGPT attention, Pearson ve TF-ifadesi null'ı **aynı
   çiftler** üzerinde puanlanır; raporda "[GNN test pairs]" olarak geçer. Karşılaştırma bu yüzden birebir adildir.
6. Dışarıda bırakılan veri setinin referans kenarlarının ortalama **%41'i** başka bir veri setinde de referans kenarıdır
   (`shared_pos_frac`, %3–%83). İlk koşunun ezberleyebildiği etiketler bunlardı.

**Sonuçlar** (21 koşu ortalaması; GA veri setlerini yeniden örnekler):

| Yöntem | AUROC [%95 GA] | TF içi AUROC | EPR |
|---|---|---|---|
| Hibrit (gömüler + grafik + klasik skorlar) | 0,611 [0,581–0,641] | 0,629 | 3,83 |
| Yalnız gömüler (`fm_only`) | 0,615 | 0,626 | 3,66 |
| Gömüler + öncül grafik | **0,619** | **0,631** | 3,82 |
| Hibrit, **eğitilmemiş** modellerin gömüleriyle | 0,553 | 0,547 | 1,98 |
| Yalnız klasik skorlar (`prior_only`) | 0,555 | 0,550 | 2,23 |
| *scGPT attention (aynı çiftler)* | *0,595* | *0,613* | *2,62* |
| *GENIE3 (aynı çiftler)* | *0,575* | *0,562* | *2,84* |
| *Yalnız TF ifadesi, null (aynı çiftler)* | *0,556* | *0,500* | *1,07* |

**Eşleştirilmiş testler (7 veri seti, AUROC):**

| Karşılaştırma | Fark | Veri seti galibiyeti | p | Yorum |
|---|---|---|---|---|
| Hibrit – eğitilmemiş gömülü hibrit | +0,057 | 7/7 | 0,016 | **Gerçek gömüler bilgi taşıyor** (TF içi +0,082, 7/7, p = 0,016) |
| Hibrit – GENIE3 (aynı çiftler) | +0,035 | 6/7 | 0,031 | Daha iyi (EPR 3,83 / 2,84, 7/7, p = 0,016) |
| Hibrit – scGPT attention (aynı çiftler) | +0,015 | 5/7 | 0,30 | **Anlamlı fark yok** (EPR 6/7, p = 0,078) |
| Hibrit – yalnız gömüler | −0,004 | 3/7 | 0,81 | Klasik skorlar bir şey katmıyor |

**Ağa göre (AUROC, aynı çiftler):**

| Ağ | Hibrit | Eğitilmemiş gömülü hibrit | scGPT attention | GENIE3 |
|---|---|---|---|---|
| Hücre tipi ChIP-seq | 0,508 | 0,504 | 0,543 | 0,515 |
| Non-specific ChIP-seq | 0,605 | 0,564 | 0,558 | 0,567 |
| **STRING** | **0,719** | 0,592 | 0,684 | 0,644 |

STRING'de hibrit GENIE3'ü 7/7 veri setinde geçiyor (p = 0,016), scGPT attention'ı 6/7'de (p = 0,16). Hücre tipi
ChIP-seq'te hiçbir yöntem TF-ifadesi null'ını (0,554) geçmiyor.

**Yorum**
1. **Düzeltme işe yaradı.** Eğitilmemiş gömülü hibrit ilk koşudaki 0,711'den 0,553'e düştü; bu, yalnız klasik skorların
   seviyesi. Yani GNN artık gen kimliğini ezberleyemiyor.
2. **Yayımlanmış gömüler, eğitimde hiç etiketi görülmemiş genlere aktarılabilen bilgi taşıyor:** eğitilmemiş gömülere göre
   +0,06 AUROC, 7 veri setinin 7'sinde. Simülasyondaki mini modellerde bu yoktu (6.2).
3. Bu bilgi de attention'daki gibi çoğunlukla **STRING türü** (birlikte işlev) bilgisi. Hücre tipine özgü bağlanmada kazanç
   yok.
4. **Dikkat:** hedef içi AUROC'ta (bir hedefin düzenleyicilerini sıralamak) kazanç daha küçük ve anlamlı değil (+0,022, 5/7,
   p = 0,16). Kazancın bir kısmı çifte özgü değil, gen düzeyinde ("hangi genlerin çok ortağı var") olabilir.
5. Denetimli GNN, aynı çiftlerde GENIE3'ten iyi ve listesinin tepesi daha isabetli. Ama etiket gerektirmeyen basit scGPT
   attention okumasını **anlamlı olarak geçemiyor**.

**İlk koşu (geçersiz, kayıt için):** gen ayrımı yoktu. Hibrit 0,734, eğitilmemiş gömülü hibrit 0,711, yalnız klasik 0,563
aldı. Non-specific ChIP-seq ve STRING her tür için tek bir ağdır; mHSC-E, mHSC-GM ve mHSC-L aynı ChIP-seq ağını kullanır
(`grnfm/data/datasets.py` 170–172). Bu yüzden gene özgü herhangi bir düğüm özelliği, eğitilmemiş modelin gömüsü bile,
GNN'nin "hangi gen referansta merkez (hub)" bilgisini ezberlemesine yetti. Yalnızca tek veri setinde geçen dört hücre
tipi ChIP-seq ağında (hESC, hHep, mDC, mESC) kazanç yoktu.

**Testle kanıt** (`tests/test_official_adapters.py::test_gene_disjoint_gnn_does_not_memorise_shared_labels`): veri
setleri tek bir ağı paylaşıyor ve gömüler yalnızca gen kimliğini taşıyor (hiç bilgi yok).
- Gen ayrımı olmadan GNN ezberleyerek AUROC 0,92 alıyor (eğitilmemiş gömülerle 0,79).
- Gen-ayrık protokolde şansa düşüyor (~0,45–0,50).

---

## 7. Seviye 4 – Uzman notları

1. **Attention yönü.** Skor S[TF, hedef] = A[query = hedef, key = TF]. Ters yön (`k2q`) ve simetrik toplam (`sym`) yalnızca
   ablasyondur. Katman ve kafa ortalaması önceden sabitlendi. "En iyi tek kafa" (oracle) yalnızca üst sınır olarak
   kullanıldı, çünkü veriye bakarak seçilen kafa iyimser bir sonuç verir.
2. **scGPT perturbasyonu neden gizli genlerde okunuyor?** scGPT yalnızca maskelenmiş genlerin değerini tahmin eder. Görünen
   genlerin çıktısı girdiyi kopyalar. Bu yüzden etki, değeri gizlenmiş hedeflerde ölçülür (8 maske × %40).
3. **Geneformer silme artefaktı.** BERT mutlak konum gömüsü kullanır. Bir token silinince altındaki tüm genler bir konum
   kayar; bu da düzenlemeyle ilgisiz bir sinyal üretir (eğitilmemiş modelde AUROC 0,44). Konum eşleşmeli null bu kaymayı
   iptal eder (`grnfm/grn/perturbation.py` 1–24, testi `test_position_matched_null_cancels_a_purely_positional_model`).
4. **Rank-value encoding** mutlak ifade düzeyini atar. Panel genlerinin bir kısmı bazı hücrelerde ilk 2048'e girmez; bu
   hücrelerde o gen için sinyal yoktur. Geneformer'ın zayıflığının olası nedenleri:
   - (a) bu seyreklik;
   - (b) attention'ın konuma baskın olması;
   - (c) V1-10M'in küçük bir model olması.

   Hepsi hipotezdir, ayrı ayrı test edilmedi.
5. **ChIP-seq yoğunluğu.** mHSC'de çiftlerin yarısından fazlası "gerçek" olduğunda AUROC doğal olarak 0,5'e yaklaşır.
   ChIP-seq bağlanma gösterir, düzenleme değil.
6. **Düğüm düzeyi yanlılık.** Çok hedefli TF'ler çok ifade ediliyorsa, çift bilgisi olmayan bir tahminci bile yüksek AUROC
   alır. TF içi AUROC bu etkiyi siler. scGPT attention'ın avantajı TF içi AUROC'ta büyüyor; bu, sonucun bu yanlılıktan
   gelmediğini gösterir.
7. **Ortak panel ve adalet.** Bir model bazı genleri tanımıyorsa ve her yöntem kendi panelinde puanlanırsa sonuçlar
   karşılaştırılamaz. Bu yüzden `--no-common-panel` önerilmez.
8. **Koşu sırasında düzeltilen hatalar** (sonuçları etkileyen, belgelenmiş):
   - mESC'de 0 TF yüklendi (büyük/küçük harf uyuşmazlığı). `_case_map` ve `OrthologMap` eklendi.
   - Geneformer'da iki fare geni aynı Ensembl kimliğine düştü. Panel geni önceliği eklendi.
   - mDC'de ortolog eşleme büyük harfli adlarda çalışmıyordu. Panel 702 → 723 gene çıktı ve mDC yeniden koşuldu.
9. **Önbellek parmak izi.** Önbellek anahtarına gen listesi, TF'ler, ayarlar ve sürüm girer. `batch_size` sonucu
   değiştirmediği için anahtara girmez (testli). `pert_batch_size` scGPT maskelerini değiştirdiği için 64'te sabit tutulur.
10. **Hız.** Kod fp32 çalışır (TF32/autocast yok). G4 yaklaşık 10 kat T4 hızındadır. Hibrit GNN CPU'da yaklaşık 14 saat,
    GPU'da dakikalar sürer.
11. **Denetimli modelde etiket sızıntısı.** "Veri setini dışarıda bırakmak", hücreleri ayırır ama **etiketleri ayırmaz**.
    Referans ağ veri setleri arasında paylaşılıyorsa, model yeni hücrelerden bir şey çıkarmadan gen kimliğini ezberleyerek
    yüksek skor alabilir. Bunun belirtisi, eğitilmemiş (bilgisiz) gömülerin de neredeyse aynı skoru almasıdır (6.3).
    Gerçek bir genelleme testi için bölme etiket düzeyinde yapılmalıdır. GNN artık gen-ayrık bölmeyle değerlendiriliyor
    (6.3): eğitilmemiş gömülü hibrit 0,711'den 0,553'e düştü, yani ezber ortadan kalktı.
12. **Sahte tekrar (pseudo-replication).** 22 koşu yalnızca 7 veri setinden gelir: bir veri setinin 3 ağı aynı hücreleri
    ve aynı model skorlarını kullanır. Koşuları bağımsız sayan bir test örneklem büyüklüğünü şişirir ve p değerlerini
    küçültür. Bu yüzden testler veri setleri üzerinden yapılır ve GA'lar veri setlerini bütün olarak yeniden örnekler
    (`grnfm/analysis/stats.py::cluster_bootstrap_ci`, `scripts/analyze_official.py::by_data_set`). Koşu düzeyindeki
    testler raporda yalnızca karşılaştırma için durur. Simülasyonda da bir ağın 3 tekrarı bağımsız değildir; ana
    sonuçlar 11 ağ üzerinden de geçerli.

---

## 8. Sınırlamalar ve gelecek çalışmalar

**Sınırlamalar**
- Referans ağlar eksik ve türleri farklı. ChIP-seq bağlanmayı ölçer.
- Yalnızca iki modelin ortak tanıdığı 503–936 gen değerlendirildi.
- Fare verisi insan modellerine ortologlarla verildi.
- Model başına tek checkpoint kullanıldı ve ince ayar yapılmadı. Perturbasyon 200 hücreyle yapıldı.
- Simülasyon kısmında modeller küçük ve ağlar 5–19 genlik. Sonuçlar gerçek modellere genellenemez.
- Gerçek veride yalnızca 7 bağımsız veri seti var: en güçlü eşleştirilmiş sonuç 7/7 (p = 0,016); küçük farklar
  ayırt edilemez.

**Gelecek çalışmalar**
- GNN'yi ağ-ayrık bölmeyle de denemek: eğitimde başka tür ağ, testte başka tür ağ.
- GNN kazancının çifte özgü mü, gen düzeyinde mi olduğunu ayırmak (ör. hedef derecesine dayalı bir null ile).
- TF + 1000 gen ayarı (`N_TOP = 1000`).
- Katman bazında attention analizi.
- Hücre tipine ince ayar (fine-tuning).
- Geneformer V2 (4096 token) ve daha büyük scGPT checkpoint'leri.
- Perturb-seq gibi nedensel referanslarla doğrulama.

---

## 9. Ekip görev dağılımı: dosyalar ve satırlar

Satır numaraları bu commit'teki dosyalara göredir. "Ne yapmalı" sütunu, o kişinin o satırları **okuyup anlaması, sunumda
anlatabilmesi ve gerekirse geliştirmesi** gereken şeyi söyler. Her kişi kendi testlerini çalıştırabilmelidir
(`python -m pytest -q tests/<dosya>`).

### 9.1 Osman – Veri, klasik yöntemler, değerlendirme (AUROC, AUPR, early precision)

| Dosya | Satırlar | İçerik | Ne yapmalı |
|---|---|---|---|
| `grnfm/data/datasets.py` | 26–117 | `GRNDataset`: ifade matrisi, TF listesi, referans ağ | Veri yapısını anlatabilmeli |
| | 65–73 | `truth_matrix`: referans ağın TF × gen 0/1 matrisi | Etiketlerin nereden geldiğini göstermeli |
| | 75–89 | `candidate_mask`: hangi çiftler değerlendiriliyor (self-loop yok, BEELINE evreni) | "Değerlendirme evreni" sorusunun cevabı burada |
| | 121–163 | `save_dataset`, `load_dataset`, `load_beeline_dir` | BEELINE dosya biçimi (ExpressionData.csv, refNetwork.csv) |
| | 175–206 | `_find_file`, `detect_expression_scale` (log tabanı tespiti) | Girdi ölçeğinin otomatik bulunmasını açıklamalı |
| | 209–226 | `_case_map`: gen adlarında büyük/küçük harf düzeltmesi (mESC hatası) | Hatanın hikâyesini anlatabilmeli |
| | 229–345 | `load_beeline_real`: Bonferroni p < 0,01 TF + 500 değişken gen, ağ dosyası, değerlendirme evreni | **En önemli veri fonksiyonu**; Bölüm 3.1'i sunar |
| | 349–416 | `build_boolode`, `add_technical_noise`, `build_sergio` | Simülasyon kısmının veri üretimi |
| `grnfm/data/boolode_sim.py` | 82–135, 152–226 | Boolean model, Hill regülasyonu, SDE simülasyonu, hücre örnekleme, dropout | Kısım B verisinin nasıl üretildiği |
| `grnfm/data/preprocess.py` | 12–41 | `normalize_expression`, `to_linear` (log geri dönüşümü) | Normalizasyon adımı |
| `grnfm/data/orthologs.py` | 19–52 | `OrthologMap`, `load_ortholog_map` (fare → insan) | Fare verisinin modellere nasıl verildiği |
| `grnfm/baselines/classical.py` | 21–51 | Pearson, Spearman, karşılıklı bilgi (Miller-Madow) | Korelasyon yöntemleri |
| | 60–76 | GENIE3 (hedef başına rastgele orman, TF önemi) | En güçlü klasik yöntem, iyi anlaşılmalı |
| | 79–108 | GRNBoost2 (gradient boosting + OOB erken durdurma) | |
| | 120–142 | `run_baselines`, `trivial_predictors` (null tahminciler) | Confound kontrolü |
| `grnfm/evaluation/metrics.py` | 22–49 | `edge_metrics`: AUROC, AUPR, AUPR oranı, EPR, precision@k | **Metriklerin tanımı**; Bölüm 1.9'u sunar |
| | 52–61 | `_within_auroc` (TF içi AUROC) | Neden gerekli olduğunu anlatmalı |
| | 74–96 | `rank_normalise`, `top_edges`, `random_baseline_metrics` | |
| `scripts/download_real_data.py` | 39–144 | Zenodo/HuggingFace/Drive indirmeleri, md5 kontrolü, güvenli zip açma | Verinin kaynağı |
| `scripts/run_official_fm.py` | 183–207 | Gerçek veri setlerinin yüklenmesi (`load_beeline_real` çağrısı) | |
| | 276–324 | Ağ başına değerlendirme: klasik yöntemler (295), null'lar (302), metrikler (312–320) | Sonuç tablosunun nasıl oluştuğu |
| `grnfm/pipeline.py` | 48–89 | `stage_data` (simüle veri setleri) | |
| | 232–280 | `eval_dataset` (klasik yöntemler 249) | |
| | 384–422, 470–508 | Veri eşleşmeli klasik kontroller, `stage_rescore` | |
| Testler | tümü | `tests/test_real_data.py`, `test_baselines.py`, `test_data_and_metrics.py` | Çalıştırıp sonuçları göstermeli |

**Osman'ın yapılacakları**
- Veri setleri tablosunu (3.1) ve metrikleri (1.9) sunmak.
- Klasik yöntemlerin sonuçlarını yorumlamak: GENIE3'ün EPR'de en iyi olması, ChIP-seq yoğunluğunun etkisi.

### 9.2 Emir – scGPT/Geneformer kurulumu ve girdi biçimleri, attention GRN'leri, in-silico perturbasyon

| Dosya | Satırlar | İçerik | Ne yapmalı |
|---|---|---|---|
| `grnfm/models/scgpt_model.py` | 33–56 | `GeneEncoder`, `ContinuousValueEncoder` (gen token'ı + ifade değeri) | scGPT girdi biçimini anlatmalı |
| | 59–118 | `SelfAttention`, `EncoderLayer` (post-norm transformer) | Attention'ın nerede hesaplandığını göstermeli |
| | 137–170 | `ScGPT` modeli | |
| | 179–214 | `load_official_scgpt`: resmî checkpoint'in yüklenmesi, anahtar kontrolü | "0 eksik parametre" kontrolü (log'larda) |
| `grnfm/models/geneformer_model.py` | 33–52 | `load_official_geneformer`, `random_init_like` (eğitilmemiş kopya) | Kontrolün nasıl üretildiği |
| | 55–155 | `GeneformerTokenizer`: sözlükler, Ensembl eşleme (86–97), tüm transkriptom üzerinden rank-value + panel konumları (104–155) | **Geneformer girdi biçimi**; Ensembl çakışma düzeltmesi |
| | 158–164 | `pad_sequences` | |
| `grnfm/data/preprocess.py` | 45–68 | `bin_values` (scGPT'nin 51 kutusu) | |
| | 72–101 | `gene_medians`, `rank_value_encode` (Geneformer) | |
| `grnfm/models/official.py` | 39–72 | `_lookup`, `_linear_expression`, `scgpt_known`, `geneformer_known` | Hangi genin hangi modelde tanındığı |
| | 75–90 | `common_panel` (ortak gen paneli) | Adil karşılaştırmanın temeli |
| | 104–134 | `run_official_scgpt`: attention + perturbasyon + gömü | **Ana scGPT akışı** |
| | 137–170 | `run_official_geneformer` | **Ana Geneformer akışı** |
| `grnfm/grn/attention.py` | 1–24 | Yöntem açıklaması, `PRIMARY_ATTENTION = "q2k_mean"` | Okuma yönünün neden seçildiği |
| | 28–121 | `extract_scgpt_attention`, `extract_geneformer_attention` | |
| | 124–148 | `attention_scores` (q2k/k2q/sym × mean/last/first/max), `oracle_head_score` | Ablasyonlar |
| `grnfm/grn/perturbation.py` | 1–24 | Perturbasyon ve konum eşleşmeli null açıklaması | Uzman notu 3'ü sunar |
| | 43–88 | `scgpt_perturbation` (değer → 0, gizli genlerde etki) | |
| | 91–174 | `_delete_and_shift`, `geneformer_perturbation` (token silme, kosinüs kayması) | |
| `grnfm/grn/embeddings.py` | 13–52 | scGPT ve Geneformer gen gömüleri (GNN'ye girdi) | Bilge ile arayüz |
| `grnfm/grn/device.py` | 12–34 | CPU/CUDA cihaz ve veri tipi seçimi | |
| `grnfm/models/pretrain.py` | 26–83, 186–243, 276–308 | Sözlük, kodlama, mini model ön eğitimi (maskelenmiş değer / maskelenmiş gen) | Kısım B modelleri |
| `scripts/run_official_fm.py` | 53–64 | Geneformer sözlük dosyaları | |
| | 70–133 | `_union_dataset`, `StageCache` (önbellek, kaldığı yerden devam) | |
| | 136–182 | Komut satırı ayarları (hücre sayıları, katman, null, batch) | |
| | 209–275 | Ortak panel + model okumaları (gerçek ve eğitilmemiş) | |
| `grnfm/pipeline.py` | 102–180, 184–229, 426–466 | Mini model kurulumu/ön eğitimi, FM skorları, rastgele kontroller | |
| `notebooks/colab_real_models.ipynb` | bölüm 1–6 | Colab kurulumu, indirme, veri seti başına koşu | Colab'da çalıştırmayı gösterebilmeli |
| Testler | | `tests/test_models.py`, `tests/test_official_adapters.py` (28–215, 381–433) | |

**Emir'in yapılacakları**
- İki modelin girdi biçimini karşılaştırmalı anlatmak: değer kutuları ve sıralama.
- Attention ve perturbasyon okumalarını, eğitilmemiş kopya kontrolünü sunmak.
- Geneformer'ın neden başarısız olduğuna dair hipotezleri (uzman notu 4) savunmak.

### 9.3 Bilge – Hibrit GNN, istatistiksel karşılaştırma, interaktif görselleştirme ve biyolojik yorum

| Dosya | Satırlar | İçerik | Ne yapmalı |
|---|---|---|---|
| `grnfm/hybrid/gnn.py` | 36–53 | `build_prior_graph`: klasik skorların ortak sıralamasından kNN grafiği | GNN'nin grafiği nereden aldığı |
| | 56–96 | `LinkGNN`: 2 GCN katmanı + kenar MLP'si + sıfırla başlatılan düğüm yolu | **Model mimarisi** |
| | 99–122 | `VARIANTS` (prior_only, fm_only, gnn_graph_only, hybrid), `make_graph`, kayıp | Ablasyonlar |
| | 125–183 | `graph_to` (GPU), `select_pairs` (130–137: gen katlarına göre çift seçimi), `train_link_model` (erken durdurma), `predict_matrix`, `leave_family_out` | |
| `scripts/run_official_gnn.py` | 1–48 | Açıklama: neden gen-ayrık protokol (etiket sızıntısı) | Sunumda anlatmalı |
| | 57–106 | Sabitler, `load_run`, `gene_keys` ve `gene_folds` (insan sembolüne göre gen katları), `positive_pairs` (paylaşılan etiket oranı), `build_graph` | Gerçek veride GNN girdileri |
| | 108–197 | Veri seti dışarıda bırakma × gen katları, 5 varyant, aynı çiftlerde referans yöntemler (`@gnn_pairs`), metrik yazımı | **Gen-ayrık sonuçları yorumlamak (6.3)** |
| `grnfm/pipeline.py` | 308–370 | Simüle veride GNN (`_build_graph`, `_hybrid_task`, `stage_hybrid`) | |
| `grnfm/analysis/stats.py` | 21–51 | `score_matrix`, `average_ranks`, `friedman`, `nemenyi_cd` | Bölüm 1.10'u sunar |
| | 54–102 | `pairwise_wilcoxon` (Holm), `vs_random` | |
| | 105–147 | `bootstrap_ci`, `cluster_bootstrap_ci` (113–124: veri setlerini bütün olarak yeniden örnekler), `summary_table`, `best_of_group` | Uzman notu 12 |
| `grnfm/analysis/interpret.py` | 25–137 | Hata taksonomisi (gerçek / ters / dolaylı...), motif geri çağırma, hub uyumu, karşılıklı baskılama | Biyolojik yorum (simülasyon) |
| `grnfm/analysis/interactive.py` | 16–101 | İnteraktif ağ gezgininin HTML/JS'si | Canlı demo |
| | 104–134 | `build_explorer` | |
| `grnfm/analysis/figures.py` | 46–239 | Özet çubuklar, ısı haritası, CD diyagramı (100–143), taramalar, taksonomi | Şekilleri açıklamalı |
| `grnfm/analysis/naming.py` | 5–65 | Yöntem adları ve renk grupları | |
| `app/demo_app.py` | 86–228 | Demo uygulamasının üç sayfası: sonuçlar (86–122), ağlar (126–164), canlı koşu (167–228) | **Canlı demo** |
| `app/live_run.py` | 64–116 | Canlı koşunun beş adımı (`run_live`) | Demo sırasında çalıştırmak |
| `grnfm/analysis/report.py` | 28–305 | `RESULTS.txt` bölümleri (41, 91, 123, 189, 215, 233, 293) | Kısım B raporu |
| `scripts/analyze_official.py` | 39–47 | Okumalar, kontroller, null'lar, GNN yöntemleri, bilinen TF'ler | |
| | 50–182 | `_data_set`, `by_data_set` (veri seti ortalaması), metrik yükleme, `paired` (veri seti ve koşu düzeyinde test), `vs_random_by_data_set`, şekil, top-edges, bilinen TF satırları | |
| | 184–390 | Rapor: bölüm 1 (209), 2 (220), 3 (249), 4 (257), şekiller (274), gezgin/TF'ler (293), hibrit GNN (342–380) | **Kısım A raporunun tamamı** |
| Testler | | `tests/test_hybrid_stats_viz.py`, `tests/test_official_adapters.py` (218–380) | |

**Bilge'nin yapılacakları**
- Gerçek veride hibrit GNN'yi sunmak (6.3):
  - ilk koşunun 0,73'ünün neden etiket sızıntısından geldiğini (uzman notu 11);
  - gen-ayrık protokolün bunu nasıl önlediğini ve bunu gösteren testi;
  - yeni sonuçları: hibrit eğitilmemiş gömülü varyantı (7/7) ve aynı çiftlerdeki GENIE3'ü (6/7) geçiyor, scGPT
    attention'ı anlamlı olarak geçmiyor; kazanç STRING'de, hedef içi AUROC'ta anlamlı değil.
- Friedman/Nemenyi ve Wilcoxon sonuçlarını sunmak.
- `streamlit run app/demo_app.py` ile canlı demoyu anlatmak (üç sayfa).
- Bilinen TF'leri (HNF4A, FOXA1, NANOG) ve STRING bulgusunu biyolojik olarak yorumlamak.

### 9.4 Ortak dosyalar
- `run_all.py` (17–72): simülasyon hattının aşamaları.
- `configs/default.yaml` (hibrit ayarları 50–56) ve `configs/quick.yaml`.
- `README.txt` ve bu rehber.

---

## 10. Klasör yapısı

```
proje/
├── README.txt                    İngilizce teknik özet ve sonuçlar
├── PROJE_REHBERI.md              Bu rehber
├── requirements.txt              Python bağımlılıkları
├── run_all.py                    Simülasyon hattı (Kısım B), tek komut
├── configs/                      default.yaml (tam), quick.yaml (hızlı deneme)
├── grnfm/                        Kaynak kod (data, baselines, models, grn, hybrid, evaluation, analysis, pipeline.py)
├── scripts/                      Gerçek veri: indirme, model koşusu, GNN, analiz
├── notebooks/colab_real_models.ipynb   Colab'da gerçek modeller
├── app/                          Demo web uygulaması (demo_app.py) ve canlı koşu (live_run.py)
├── deliverables/                Dönem raporu (CENG461_Report.pdf / .docx) ve slaytlar (CENG461_Slides.pdf)
├── tests/                        40 test
├── data/benchmark/               Simüle veri setleri (BEELINE biçimi)
├── results/                      Kısım B sonuçları (RESULTS.txt, figures/, interactive_network.html)
└── results_official/             Kısım A sonuçları (metrikler, logs/, analysis/REPORT_official.txt, figures/)
```

Git'e girmeyenler (`.gitignore`):
- `external/`: indirilen veri ve modeller.
- `results_official/scores/`, `datasets/`, `cache/`: büyük dosyalar, Drive'da durur.

---

## 11. Nasıl çalıştırılır

### 11.1 Yerel (Windows/Linux, CPU)
```powershell
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
python -m pytest -q tests
python run_all.py --quick
python run_all.py --stage analysis
```
- Testler yaklaşık 9 dakika sürer ve 40 test çalışır.
- `--quick` birkaç dakikalık bir deneme koşusudur.
- `--stage analysis` kayıtlı sonuçlardan raporu yeniden üretir.

**Demo web uygulaması (derste canlı demo):**
```powershell
streamlit run app/demo_app.py
```
- Tarayıcıda `http://localhost:8501` açılır. GPU ve internet gerekmez; kayıtlı sonuçları okur.
- Üç sayfa: (1) gerçek veride sonuçlar, (2) tahmin edilen ağlar, (3) canlı koşu.
- **Canlı koşu**: seçilen simüle veri setinde (varsayılan HSC_r0_c1000) scGPT-mini'yi sıfırdan eğitir; attention ve
  knock-out skorlarını eğitilmemiş kopya, Pearson, Spearman ve GENIE3 ile aynı çiftlerde karşılaştırır.
  Dizüstü CPU'da yaklaşık 1,5 dakika sürer. Eğitim adımını 1000'in altına indirmeyin: 300 adımda model henüz öğrenmemiştir.
- Komut satırından aynı koşu: `python app/live_run.py HSC_r0_c1000 1000`.
- Sunumda ne gösterileceği ve beklenen değerler: ekip görev raporundaki "Canlı demo rehberi".

### 11.2 Gerçek modeller (Colab GPU)
1. `notebooks/colab_real_models.ipynb` dosyasını Colab'a yükleyin. GPU çalışma zamanı seçin; G4 yaklaşık 10 kat T4 hızında.
2. Sol taraftaki anahtar simgesinden `GH_TOKEN` adlı gizli anahtarı ekleyin. Token'ı hücreye veya sohbete asla
   yapıştırmayın.
3. İlk kez çalıştırıyorsanız bölümleri sırayla çalıştırın: 1 (kod, `main` dalı), 2 (Drive), 3 (indirme), 4 ve 4b
   (kontroller), 5 (ayarlar), 6.1–6.7 (veri setleri), 7 (özet), 8 (analiz), 9 (zip indirme).
4. Biten veri setleri `--skip-existing` ve önbellek sayesinde tekrar hesaplanmaz.

### 11.3 Gerçek veride hibrit GNN (gen-ayrık protokol; sonuçlar 6.3'te)
Colab'da GPU çalışma zamanında şu bölümleri çalıştırın:
1. Bölüm **1** (kod) ve bölüm **2** (Drive).
2. Bölüm **7b** (GNN; G4'te yaklaşık 20 dakika, eski sonuçların yerine yazar).
3. Bölüm **8** (analiz) ve bölüm **9** (zip indirme).

İnen zip'teki `hybrid/` ve `analysis/` klasörleri `results_official/` içine konur.

---

## 12. Sunum önerisi ve olası jüri soruları

**Slayt akışı (12 slayt, `deliverables/CENG461_Slides.pdf`; her slaytın konuşmacı notunda sunan kişi yazar)**

| Slayt | Konu | Sunan |
|---|---|---|
| 1 | Başlık: scGPT ve Geneformer gen düzenlemesini öğreniyor mu? | Osman |
| 2 | GRN nedir, neden zor; klasik yöntemler | Osman |
| 3 | Yöntem: iki okuma (attention, perturbasyon) ve üç kontrol | Emir |
| 4 | Veri: 7 BEELINE veri seti, 4 referans ağ, 22 koşu | Osman |
| 5 | Ana sonuç: scGPT attention 7 veri setinin hepsinde birinci | Osman |
| 6 | Yayımlanmış ağırlık – eğitilmemiş kopya: scGPT öğrenmiş, Geneformer değil | Emir |
| 7 | Referans ağa göre: sinyal STRING'de; HNF4A biyoloji kontrolü | Bilge |
| 8 | Hibrit GNN: etiket sızıntısı ve gen-ayrık düzeltme | Bilge |
| 9 | Simülasyon (Kısım B): knock-out okuması kazanıyor | Emir |
| 10 | Canlı demo: üç sayfalık web uygulaması (Osman bilgisayarı kullanır) | Bilge |
| 11 | Sonuçlar ve gelecek çalışmalar | Osman |
| 12 | Kim ne yaptı; sorular | Hepsi |

**Olası sorular ve kısa cevaplar**

- **"0,60 AUROC düşük değil mi?"**
  Gerçek veride BEELINE çalışmasındaki yöntemlerin çoğu da şansa yakın (yaklaşık 0,5–0,6) skor alır. Önemli olan, eğitilmemiş kopyaya ve GENIE3'e göre
  eşleştirilmiş farktır: ikisini de 7 veri setinin 7'sinde geçiyor (p = 0,016, 7 veri setiyle mümkün olan en küçük p).
- **"Attention gerçekten düzenleme mi, yoksa birlikte ifade mi?"**
  STRING'de güçlü, ChIP-seq'te zayıf olması birlikte işlev / birlikte ifade bilgisine işaret ediyor. Nedensellik
  iddia etmiyoruz.
- **"Neden ortalama katman/kafa?"**
  Seçim önceden sabitlendi. Veriye bakıp en iyi kafayı seçmek iyimser bir yanlılık üretir.
- **"Geneformer neden kötü?"**
  Uzman notu 4'teki üç hipotez. Ayrıca eğitilmemiş kopyası da benzer skor alıyor, yani mevcut sinyal mimariden geliyor.
- **"Fare verisini insan modeline vermek doğru mu?"**
  1:1 ortologlar kullanıldı. Fare koşuları daha düşük değil, daha yüksek çıktı.
- **"GNN ilk koşuda 0,73 almıştı, neden şimdi 0,61?"**
  İlk koşuda etiket sızıntısı vardı: aynı referans ağ birden çok veri setinde geçiyordu ve GNN gen kimliğini ezberledi
  (eğitilmemiş gömülerle bile 0,71). Gen-ayrık protokolde puanlanan genlerin etiketi eğitimde hiç görülmüyor; 0,61
  dürüst sayıdır ve eğitilmemiş gömüleri yine 7/7 geçiyor (6.3, uzman notu 11).
- **"Sonuçlar tekrar üretilebilir mi?"**
  Evet:
  - tohumlar sabit;
  - Colab defteri, önbellek ve testler mevcut;
  - `analyze_official.py` metrik dosyalarından raporu yeniden üretir.

---

## 13. Kaynaklar

- Pratapa A. ve ark. *Benchmarking algorithms for gene regulatory network inference from single-cell transcriptomic data*. Nature Methods 17:147 (2020). (BEELINE, BoolODE)
- Cui H. ve ark. *scGPT: toward building a foundation model for single-cell multi-omics using generative AI*. Nature Methods (2024).
- Theodoris C. V. ve ark. *Transfer learning enables predictions in network biology*. Nature 618:616 (2023). (Geneformer)
- Huynh-Thu V. A. ve ark. *Inferring regulatory networks from expression data using tree-based methods*. PLoS ONE (2010). (GENIE3)
- Moerman T. ve ark. *GRNBoost2 and Arboreto*. Bioinformatics (2019).
- Dibaeinia P., Sinha S. *SERGIO: a single-cell expression simulator guided by gene regulatory networks*. Cell Systems 11:252 (2020).
- Demšar J. *Statistical comparisons of classifiers over multiple data sets*. JMLR 7 (2006). (Friedman, Nemenyi, CD diyagramı)
