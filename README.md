# Derin öğrenme deneyleri

[AND kapısı](Ödev%201.py) ile başlayan çalışmalar, regresyon ve ikili sınıflandırma deneyleriyle devam ediyor. Defterlerdeki grafikler yerel eğitimden sonra oluşur. Depoda veri seti, ölçülmüş cihaz sonucu veya hazır skor bulunmuyor.

| Defter | Deney | İncelenecek ölçüm |
|---|---|---|
| [01 · Regresyon](01_regresyon.ipynb) | [Mevcut deneyin](Ödev-DeepLearning/experiment.py) parametre grupları | Grup içi RMSE aralığı |
| [02 · Diyabet](02_diyabet.ipynb) | 16, 64, 64→16 nöron ve son ağda iki dropout oranı | Duyarlılık ve yanlış pozitif sayısı |
| [03 · Karaciğer](03_karaciger.ipynb) | Lojistik regresyon ve 32→8 nöronlu ağ | ROC-AUC ve özgüllük |
| [04 · IMDb](04_imdb.ipynb) | 32 birimli LSTM, %0 ve %35 dropout | Eğitim ve doğrulama kaybı |
| [05 · Jetson TX2](05_jetson.ipynb) | 16 birimli LSTM, küçük mini partiler | Eğitim süresi ve doğrulama kaybı |

[Mevcut IMDb çalışması](IMDB/imdb.py) TF-IDF ve lojistik regresyon kullanıyor. Yeni metin deneyleri tekrar eden yorumları ayıklıyor. Modelleri doğrudan karşılaştırmak için aynı yorumları aynı eğitim ve test gruplarında kullanmak gerekir.

## Masaüstünde başlatma

Python 3.11 veya 3.12 ile depo kökünde bir sanal ortamı etkinleştirip aşağıdaki komutları çalıştırın.

```sh
python -m pip install -r requirements.txt
python -m jupyter lab
```

Regresyon defteri için önce `Ödev-DeepLearning` klasöründe `python experiment.py` çalıştırın. Defter bu klasördeki `results/summary.csv` dosyasını okur. Diğer defterler birbirinden bağımsızdır.

## Veri dosyaları

Kullanım izniniz olan CSV dosyalarını yerel `veri/` klasörüne yerleştirin.

| Dosya | Beklenen içerik |
|---|---|
| diabetes_prediction_dataset.csv | Başlıklı Diabetes Prediction Dataset. Hedef diabetes (0 veya 1). Kimlik ve satır numaralarını çıkarın. |
| indian_liver_patient.csv | Başlıksız ILPD. Sırayla yaş, cinsiyet, toplam ve direkt bilirubin, alkalen fosfataz, SGPT, SGOT, toplam protein, albümin, A/G oranı ve sınıf. 1 pozitif, 2 negatif. |
| imdb.csv | review ve sentiment sütunları. Etiketler positive ve negative. |

## Komut satırından eğitim

```sh
python deneyler.py diyabet veri/diabetes_prediction_dataset.csv
python deneyler.py karaciger veri/indian_liver_patient.csv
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
