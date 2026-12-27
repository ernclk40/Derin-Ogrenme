# Diyabet deneyi

%20 dropout uygulanan ağ doğrulama AUC ölçümünde ilk sıraya çıktı. Testte 1.696 pozitif kaydın 1.128’ini buldu. %40 dropout ile yanlış pozitif sayısı 29’dan 25’e indi, kaçırılan pozitif sayısı 568 olarak kaldı.

![Test ölçümleri ve doğrulama eğrileri](karsilastirma.png)

| Model | Doğrulama AUC | Test AUC | F1 | Duyarlılık | Özgüllük | Yanlış pozitif | Yanlış negatif |
|---|---:|---:|---:|---:|---:|---:|---:|
| drop20 | 0.974 | 0.973 | 0.791 | 0.665 | 0.998 | 29 | 568 |
| drop40 | 0.973 | 0.971 | 0.792 | 0.665 | 0.999 | 25 | 568 |
| derin | 0.971 | 0.969 | 0.776 | 0.654 | 0.997 | 55 | 586 |
| genis | 0.963 | 0.962 | 0.758 | 0.646 | 0.994 | 97 | 601 |
| dar | 0.959 | 0.960 | 0.739 | 0.640 | 0.991 | 157 | 611 |

## Yeniden çalıştırma

[Veri dosyasını](https://github.com/muhammedhasancolak-stack/Deep-Learning/blob/891bcebf3bca55ddcfa7c91df2036dcc45b9629f/Diyabet/diabetes_prediction_dataset.csv) depo kökündeki `veri/` klasörüne koyup `python Diyabet/egit.py` komutunu kökten çalıştırın. Bu tablodaki ölçümler [ortak kodla](../deneyler.py) CPU üzerinde üretildi.

Tekrarlanan satırlar çıkarıldı. Eğitim, doğrulama ve test gruplarında sırasıyla 61532, 15384 ve 19230 kayıt var. Rastgelelik tohumu 42, karar eşiği 0,5. Ağlar en fazla 10 epoch ve 256 örneklik mini partilerle eğitildi. Sonuçlar tek bölmeye ait.

[CSV](sonuclar.csv) · [JSON](sonuclar.json)
