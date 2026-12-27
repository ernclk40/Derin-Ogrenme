# Karaciger deneyi

Lojistik regresyon doğrulama AUC ölçümünde ilk sıraya çıktı. Testte 81 pozitif kaydın 76’sını, 33 negatif kaydın 7’sini doğru sınıflandırdı. SVM tüm örnekleri pozitif olarak işaretledi. Bu yüzden 0,83 F1 değerinin yanında özgüllüğün sıfır olduğunu da dikkate almak gerekiyor.

![Test ölçümleri ve doğrulama eğrileri](karsilastirma.png)

| Model | Doğrulama AUC | Test AUC | F1 | Duyarlılık | Özgüllük | Yanlış pozitif | Yanlış negatif |
|---|---:|---:|---:|---:|---:|---:|---:|
| lojistik | 0.736 | 0.808 | 0.831 | 0.938 | 0.212 | 26 | 5 |
| orman | 0.696 | 0.741 | 0.837 | 0.951 | 0.212 | 26 | 4 |
| svm | 0.631 | 0.684 | 0.831 | 1.000 | 0.000 | 33 | 0 |
| dnn | 0.622 | 0.706 | 0.825 | 0.988 | 0.000 | 33 | 1 |

## Yeniden çalıştırma

[Veri dosyasını](https://github.com/muhammedhasancolak-stack/Deep-Learning/blob/891bcebf3bca55ddcfa7c91df2036dcc45b9629f/Karaciger/indian_liver_patient.csv) depo kökündeki `veri/` klasörüne koyup `python Karaciger/egit.py` komutunu kökten çalıştırın. Bu tablodaki ölçümler [ortak kodla](../deneyler.py) CPU üzerinde üretildi.

Tekrarlanan satırlar çıkarıldı. Eğitim, doğrulama ve test gruplarında sırasıyla 364, 92 ve 114 kayıt var. Rastgelelik tohumu 42, karar eşiği 0,5. Ağlar en fazla 10 epoch ve 32 örneklik mini partilerle eğitildi. Sonuçlar tek bölmeye ait.

[CSV](sonuclar.csv) · [JSON](sonuclar.json)
