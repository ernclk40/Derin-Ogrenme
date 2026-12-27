# Diyabet Tahmini için Derin Öğrenme (DNN) — Hiperparametre ve Mimari Karşılaştırma Analizi

Bu proje, **100.000** kayıt içeren diyabet veri seti (`diyabet_verileri.csv`) üzerinde kurulan bir Yapay Sinir Ağı (DNN) modelinde yapılan **5 farklı yapısal değişikliğin** model performansına etkisini **Confusion Matrix, Precision, Recall, Specificity, F1-Score ve ROC-AUC** metrikleri üzerinden karşılaştırmalı olarak incelemektedir.

> **Veri Seti Özeti:** 100.000 satır, 9 sütun, 0 eksik değer. Hedef değişken dengesiz dağılıma sahiptir: **%91,5 Diyabet Yok (0)** — **%8,5 Diyabet Var (1)**. Bu sınıf dengesizliği nedeniyle yalnızca *Accuracy* yerine *Recall, Specificity, F1* ve *AUC* metrikleri esas alınmıştır.

---

## 📊 Deneylerin Karşılaştırma Tablosu

Tüm deneylerde `SEED = 42`, `epochs = 10`, `batch_size = 64` ve `Adam` optimizasyon algoritması sabit tutularak her deneyde yalnızca ilgili parametre değiştirilmiştir.

| Deney | Değişiklik | Accuracy | Precision | Recall | Specificity | F1-Score | ROC-AUC | TN | FP | FN | TP |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **0_Baseline** | Temel Model (`drop_first=True`, `StandardScaler`, `sigmoid`, `BCE`) | **0.9715** | 0.9879 | 0.6729 | 0.9992 | **0.8006** | **0.9772** | 18.286 | 14 | 556 | 1.144 |
| **1_DropFirst_False** | One-Hot Encoding'de `drop_first=False` | 0.9711 | 0.9878 | 0.6688 | 0.9992 | 0.7976 | 0.9770 | 18.286 | 14 | 563 | 1.137 |
| **2_5Fold_CV** | %80/%20 yerine 5-Fold Stratified CV *(CM: 5 kat toplamı)* | 0.9707 | 0.9908 | 0.6621 | 0.9994 | 0.7937 | 0.9762 | 91.447 | 53 | 2.872 | 5.628 |
| **3_No_Scaler** | `StandardScaler` kaldırıldı (Ölçekleme yok) | 0.9364 | **1.0000** | 0.2512 | **1.0000** | 0.4015 | 0.9645 | 18.300 | 0 | 1.273 | 427 |
| **4a_Softmax_1Neuron** | Tek çıkış nöronunda `softmax` (Hatalı mimari) | 0.0850 | 0.0850 | **1.0000** | 0.0000 | 0.1567 | 0.5000 | 0 | 18.300 | 0 | 1.700 |
| **4b_Softmax_2Neurons** | 2 çıkış nöronu + `softmax` + `sparse_categorical_crossentropy` | 0.9712 | 0.9763 | 0.6776 | 0.9985 | 0.8000 | 0.9771 | 18.272 | 28 | 548 | 1.152 |
| **5_Loss_MSE** | `binary_crossentropy` yerine `MSE` kayıp fonksiyonu | 0.9712 | 0.9913 | 0.6676 | 0.9995 | 0.7979 | 0.9750 | 18.290 | 10 | 565 | 1.135 |

---

## 📈 Görsel Karşılaştırmalar

### Metrik Karşılaştırması
![Deneylere Göre Metrik Karşılaştırması](diyabet_model_karsilastirmasi.png)

### Karmaşıklık Matrisleri (Confusion Matrices)
![Deneylere Göre Karmaşıklık Matrisleri](diyabet_hata_matrisleri.png)

---

## 🔍 Deney Sonuçlarının Teknik Analizi

### 0. Baseline (Referans Model)
* **Sonuç:** `F1 = 0.8006`, `AUC = 0.9772`, `Specificity = 0.9992`, `Recall = 0.6729`.
* **Yorum:** Model sağlıklı bireyleri %99,92 doğrulukla ayırabilmektedir (yalnızca 14 Yanlış Pozitif). Ancak veri setindeki sınıf dengesizliği (%8,5 pozitif sınıf) nedeniyle diyabet hastalarının %32,71'i (556 kişi) kaçırılmıştır. Tüm karşılaştırmalar bu referans noktasına göre yapılmıştır.

### 1. `drop_first=True` vs `drop_first=False`
* **Sonuç:** `F1` skoru `0.8006`'dan `0.7976`'ya (`-0.0030`), `AUC` `0.9772`'den `0.9770`'a gerilemiştir.
* **Yorum:** `drop_first=False` yapıldığında kategorik sütunlardaki tüm kukla (dummy) değişkenler tutulduğu için giriş boyutu 13'ten 15'e çıkmış ve doğrusal bağımlılık (multicollinearity) oluşmuştur. Klasik regresyon modellerinin aksine, Dropout içeren derin sinir ağları bu fazlalığı büyük ölçüde tolere edebildiği için performans kaybı ihmal edilebilir düzeyde kalmıştır.

### 2. `train_test_split` vs 5-Fold Cross Validation
* **Sonuç:** 5 katın ortalaması `F1 = 0.7937`, `AUC = 0.9762` (Kat bazında F1 değerleri `0.7877` – `0.7977` aralığında).
* **Yorum:** Tüm katmanlarda sonuçların birbirine çok yakın olması, modelin tek bir şanslı bölünmeye bağlı olmadığını ve genelleme kabiliyetinin (generalization) yüksek olduğunu kanıtlar. 5-Fold CV, tüm 100.000 örneği test ettiği için tek seferlik %80/%20 bölünmeye göre çok daha güvenilir bir performans ölçütüdür.

### 3. `StandardScaler` vs Ölçekleme Olmadan (No Scaler)
* **Sonuç:** `F1` skoru **`0.8006`'dan `0.4015`'e** (`-0.3991`), `Recall` ise **`0.6729`'dan `0.2512`'ye** (`-0.4217`) sert biçimde düşmüştür.
* **Yorum:** Bu deney, derin öğrenmede öznitelik ölçeklemenin hayati önemini açıkça göstermektedir. `blood_glucose_level` (80–300) ve `age` gibi büyük ölçekli değişkenler, `hypertension` (0–1) gibi küçük ölçekli değişkenleri gradyan güncellemelerinde bastırmıştır. Model aşırı temkinli davranarak hiçbir sağlıklı kişiye hasta dememiş (`FP = 0`, `Precision = 1.0000`, `Specificity = 1.0000`), ancak **diyabet hastalarının %74,88'ini (1.273 kişi) gözden kaçırmıştır.** *Accuracy*'nin %93,64 gibi yüksek görünmesi, dengesiz veri setlerinde doğruluk metriğinin ne kadar yanıltıcı olabileceğinin net bir örneğidir.

### 4. Çıkış Katmanı: `sigmoid` vs `softmax`
* **4a — Tek Nöronlu Softmax (`Dense(1, activation='softmax')`):**
  * **Sonuç:** `AUC = 0.5000`, `Specificity = 0.0000`, `Recall = 1.0000`, `Accuracy = 0.0850`.
  * **Yorum:** Softmax fonksiyonu $\text{softmax}(z_i) = \frac{e^{z_i}}{\sum_j e^{z_j}}$ şeklinde tanımlanır. Tek çıkış nöronu olduğunda pay ve payda eşit olacağından çıktı **her zaman `1.0`** olur. Model istisnasız tüm 20.000 test örneğine "Diyabet Var" tahmini yapmış (`TN = 0`, `FP = 18.300`) ve öğrenme tamamen çökmüştür.
* **4b — İki Nöronlu Softmax (`Dense(2, activation='softmax')` + `sparse_categorical_crossentropy`):**
  * **Sonuç:** `F1 = 0.8000`, `AUC = 0.9771`, `Recall = 0.6776`.
  * **Yorum:** İkili sınıflandırmada Softmax doğru şekilde 2 çıkış nöronuyla kullanıldığında, matematiksel olarak Sigmoid + Binary Crossentropy ile eşdeğer hale gelir ve Baseline ile neredeyse aynı (hatta `Recall` tarafında `0.6776` ile en yüksek geçerli) performansı vermiştir.

### 5. Kayıp Fonksiyonu: `binary_crossentropy` vs `MSE`
* **Sonuç:** `F1 = 0.7979` (`-0.0027`), `AUC = 0.9750` (`-0.0022`), `Precision = 0.9913`, `Specificity = 0.9995`.
* **Yorum:** Regresyon için tasarlanan MSE (Ortalama Kare Hatası), `sigmoid` çıkışıyla birlikte kullanıldığında yüksek hatalı tahminlerde gradyanların küçülmesine (vanishing gradient etkisi) yol açabilir. Adam optimizasyon algoritması sayesinde model yine de yakınsayabilmiş; ancak olasılık ayrıştırma kalitesini ölçen `AUC` değeri ve `Recall` skoru Binary Crossentropy'nin gerisinde kalmıştır.

---

## Genel Değerlendirme

1. **En Kritik Etken:** **Öznitelik ölçekleme (`StandardScaler`)** ve **çıkış katmanı mimarisi** (`sigmoid` veya 2 nöronlu `softmax`), modelin başarısını doğrudan belirleyen en kritik iki faktördür.
2. **En Güvenilir Değerlendirme:** **5-Fold Stratified Cross Validation**, veri setinin tamamını test ettiği için en sağlıklı ölçümü sunar.
3. **Tıbbi Açıdan Değerlendirme:** Diyabet teşhisinde hasta bir bireyi kaçırmak (`FN`), sağlıklı bir bireye ek test istemekten (`FP`) çok daha risklidir. Bu nedenle en yüksek geçerli **Recall (`0.6776`)** ve yüksek **F1 (`0.8000`)** dengesi sunan **Baseline** ve **2 Nöronlu Softmax** modelleri bu görev için en uygun yaklaşımlardır.

---

## 🛠️ Kurulum ve Çalıştırma

### Proje Yapısı
```text
├── diyabet_verileri.csv               # Veri seti
├── diyabet_model_deneyleri.py         # Tüm deneyleri çalıştıran ana kod
├── diyabet_metrikleri.csv             # Deney metrik tablosu (CSV)
├── diyabet_metrikleri.json            # Deney metrik tablosu (JSON)
├── diyabet_model_karsilastirmasi.png  # Metrik karşılaştırma grafiği
├── diyabet_hata_matrisleri.png        # 7 deneyin karmaşıklık matrisleri
└── README.md                         # Proje raporu ve analizler