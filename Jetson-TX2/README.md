# Jetson TX2 üzerinde IMDb

1. [Kurulum adımlarını](../README.md) izleyin ve GPU erişimini kontrol edin.
2. Depo kökünde `python Jetson-TX2/egit.py` çalıştırın. İlk defter de aynı deneyi yürütür.
3. [İkinci defterde](IMDB_gelistirilmis_v2.ipynb) hata türlerini ve doğrulama kaybını karşılaştırın.

İki ağ aynı 8.000 kelimelik sözlüğü, 160 sözcüklük girdileri ve 16 LSTM birimini kullanır. İkinci ağda sınıflandırma öncesi dropout oranı %35’tir. Mini parti boyutu 8’dir.

Bu dizinde fiziksel kart ölçümü bulunmuyor. Tekrarlanabilir bir ölçüm için JetPack sürümünü, güç modunu, GPU kullanımını ve eğitim sürelerini kaydedin.
