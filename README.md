# Derin öğrenme

| Çalışma | İçerik | Sonuç veya çıktı |
|---|---|---|
| [Perceptron](Perceptron) | AND kapısı | 18. epoch sonunda dört doğru tahmin |
| [Regresyon](Regresyon) | Sinüs fonksiyonunun sinir ağıyla modellenmesi | [Rapor](Regresyon/odev_raporu.docx) |
| [Meta parametreler](Meta-Parametre) | Altı parametre grubunda hata analizi | [Regresyon raporundan altı grafik](Meta-Parametre/grafikler) |
| [Diyabet](Diyabet) | Beş ağ yapılandırması | %20 dropout ile test AUC 0,973 ve F1 0,791 |
| [IMDb](IMDb) | TF-IDF ve LSTM ile duygu analizi | [TF-IDF raporu](IMDb/IMDb_Dokuman.docx) ve iki LSTM defteri |
| [Karaciğer](Karaciger) | Lojistik regresyon, rastgele orman, SVM ve sinir ağı | Lojistik regresyon ile test AUC 0,808 |
| [Jetson TX2](Jetson-TX2) | 16 birimli LSTM ve dropout | Cihazda çalıştırılacak deney ve analiz defterleri |

Diyabet ve karaciğer sonuçları bu depodaki kodla CPU üzerinde üretildi. İlgili klasörlerde veri kaynağı, test sonuçları ve grafikler yer alıyor. IMDb ve Jetson klasörlerinde önce ilk defteri, sonra aynı dizindeki v2 defterini çalıştırın. v2 modeli yeniden eğitmeden yanlış tahminleri inceler.

[Mevcut IMDb çalışması](IMDb/imdb.py) TF-IDF ve lojistik regresyon kullanıyor. Yeni metin deneyleri tekrar eden yorumları ayıklıyor. Modelleri doğrudan karşılaştırmak için aynı yorumları aynı eğitim ve test gruplarında kullanmak gerekir.

## Masaüstünde başlatma

Python 3.11 veya 3.12 ile depo kökünde bir sanal ortamı etkinleştirip aşağıdaki komutları çalıştırın.

```sh
python -m pip install -r requirements.txt
python -m jupyter lab
```

Regresyon defteri için önce `Regresyon` klasöründe `python experiment.py` çalıştırın. Defter bu klasördeki `results/summary.csv` dosyasını okur. Diğer defterler birbirinden bağımsızdır.

## Veri dosyaları

Kullanım izniniz olan CSV dosyalarını yerel `veri/` klasörüne yerleştirin.

| Dosya | Beklenen içerik |
|---|---|
| diabetes_prediction_dataset.csv | Başlıklı Diabetes Prediction Dataset. Hedef diabetes (0 veya 1). Kimlik ve satır numaralarını çıkarın. |
| indian_liver_patient.csv | Başlıksız veya son sütun başlığı Dataset olan ILPD. Sırayla yaş, cinsiyet, toplam ve direkt bilirubin, alkalen fosfataz, SGPT, SGOT, toplam protein, albümin, A/G oranı ve sınıf. 1 pozitif, 2 negatif. |
| imdb.csv | review ve sentiment sütunları. Etiketler positive ve negative. |

## Komut satırından eğitim

```sh
python Diyabet/egit.py
python Karaciger/egit.py
python deneyler.py imdb veri/imdb.csv
```

Jetson TX2 üzerinde kartın JetPack sürümüne uygun TensorFlow kurulu bir ortam kullanın. Masaüstü paket listesini karta doğrudan uygulamayın. Önce GPU görünürlüğünü denetleyin.

```sh
python -c "import tensorflow as tf; print(tf.config.list_physical_devices('GPU'))"
python deneyler.py jetson veri/imdb.csv --batch 8 --epoch 10
```

Jetson seçeneği yalnızca model boyutunu ayarlar. GPU listesi boşsa çalışmayı GPU ölçümü olarak kaydetmeyin. Bellek yetersizse iki modeli de aynı küçük parti boyutuyla yeniden çalıştırın.

## Sonuçları yorumlama

Ortak [deney kodu](deneyler.py) verinin %20’sini test için ayırır. Kalan kısmın %20’si doğrulama içindir. Sınıf oranları korunur. Ölçekleyici, eksik değer dönüşümleri ve kelime sözlüğü yalnızca eğitim verisiyle öğrenilir.

Her çalıştırma `sonuclar/<konu>/` altında ortam bilgilerini, sinir ağlarının epoch geçmişlerini ve `ozet.csv` tablosunu yeniler. Tekrarlar arasında dosyaları saklamak için önce klasörü yedekleyin. Modeller doğrulama AUC değerine göre sıralanır. Diğer sınıflandırma ölçümleri test kümesinden gelir. Karar eşiği 0,5’tir. Süreye model kurulumu ve eğitim dahildir. Tek bölme ile elde edilen farklar başka örneklemlerde değişebilir. Sağlık veri setleri yalnızca eğitim amaçlıdır.
