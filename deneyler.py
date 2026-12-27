"""İkili sınıflandırma deneyleri. Komutlar için README.md dosyasına bakın."""
import argparse
import json
import platform
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix, roc_auc_score, f1_score, precision_score, recall_score
from sklearn.model_selection import train_test_split

SEED = 42


def bol(x, y):
    a, test, b, yt = train_test_split(x, y, test_size=.2, stratify=y, random_state=SEED)
    train, val, ytrain, yval = train_test_split(a, b, test_size=.2, stratify=b, random_state=SEED)
    return (train, val, test), (ytrain, yval, yt)


def tablo(dosya, konu):
    from sklearn.compose import ColumnTransformer
    from sklearn.impute import SimpleImputer
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import OneHotEncoder, StandardScaler

    if konu == "karaciger":
        df = pd.read_csv(dosya, header=None)
        if str(df.iloc[0, -1]).strip().lower() == "dataset":
            df = pd.read_csv(dosya, skiprows=1, header=None)
        if df.shape[1] != 11:
            raise ValueError("ILPD için 11 sütun bekleniyor.")
        df.columns = ["yas", "cinsiyet", "tb", "db", "alkphos", "sgpt", "sgot",
                      "protein", "albumin", "oran", "sinif"]
        hedef = "sinif"
        kod = {1: 1, 2: 0}
    else:
        df = pd.read_csv(dosya)
        hedef = "diabetes"
        kod = {0: 0, 1: 1}
    df = df.drop_duplicates().dropna(subset=[hedef])
    y = df.pop(hedef).map(kod)
    if y.isna().any() or y.nunique() != 2:
        raise ValueError("Hedef sütununu ve sınıf kodlarını kontrol edin.")
    (a, b, c), ys = bol(df, y)
    sayi = a.select_dtypes(include="number").columns
    hazirla = ColumnTransformer([
        ("sayi", make_pipeline(SimpleImputer(strategy="median"), StandardScaler()), sayi),
        ("metin", make_pipeline(SimpleImputer(strategy="most_frequent"),
                                OneHotEncoder(handle_unknown="ignore")), a.columns.difference(sayi))
    ], sparse_threshold=0)
    return (hazirla.fit_transform(a), hazirla.transform(b), hazirla.transform(c)), ys


def metin(dosya, k):
    from tensorflow.keras.preprocessing.text import Tokenizer
    from tensorflow.keras.preprocessing.sequence import pad_sequences
    df = pd.read_csv(dosya, usecols=["review", "sentiment"]).dropna()
    df.review = df.review.str.replace("<br />", " ", regex=False).str.strip()
    df = df.drop_duplicates("review")
    y = df.sentiment.str.strip().str.lower().map({"positive": 1, "negative": 0})
    if y.isna().any():
        raise ValueError("IMDb etiketleri positive veya negative olmalı.")
    xs, ys = bol(df.review, y)
    sozluk = Tokenizer(num_words=k, oov_token="<unk>")
    sozluk.fit_on_texts(xs[0])
    return tuple(pad_sequences(sozluk.texts_to_sequences(x), maxlen=160,
                               padding="post", truncating="post") for x in xs), ys


def puan(y, p):
    tahmin = p >= .5
    tn, fp, fn, tp = confusion_matrix(y, tahmin, labels=[0, 1]).ravel()
    return dict(auc=roc_auc_score(y, p), f1=f1_score(y, tahmin, zero_division=0),
                precision=precision_score(y, tahmin, zero_division=0),
                recall=recall_score(y, tahmin), specificity=tn / (tn + fp),
                TN=tn, FP=fp, FN=fn, TP=tp)


def deney(konu, dosya, epoch=10, batch=32, cikti="sonuclar"):
    import random
    import tensorflow as tf
    from tensorflow.keras import layers as L
    from sklearn.linear_model import LogisticRegression
    klasor = Path(cikti) / konu
    klasor.mkdir(parents=True, exist_ok=True)
    metinsel = konu in ("imdb", "jetson")
    k = 8000
    (a, b, c), (y, v, t) = metin(dosya, k) if metinsel else tablo(dosya, konu)
    plan = {
        "diyabet": [("dar", [16], 0), ("genis", [64], 0), ("derin", [64, 16], 0),
                    ("drop20", [64, 16], .2), ("drop40", [64, 16], .4)],
        "karaciger": [("lojistik", [], 0), ("orman", [], 0), ("svm", [], 0), ("dnn", [32, 8], .2)],
        "imdb": [("lstm", [32], 0), ("lstm_dropout", [32], .35)],
        "jetson": [("lstm", [16], 0), ("lstm_dropout", [16], .35)]
    }[konu]
    bilgi = dict(platform=platform.platform(), tensorflow=tf.__version__, seed=SEED,
                 gpu=[d.name for d in tf.config.list_physical_devices("GPU")],
                 epoch=epoch, batch=batch, ornekler=[len(y), len(v), len(t)])
    (klasor / "ortam.json").write_text(json.dumps(bilgi, indent=2), encoding="utf8")
    satirlar = []
    for ad, boyut, oran in plan:
        tf.keras.backend.clear_session()
        random.seed(SEED)
        np.random.seed(SEED)
        tf.random.set_seed(SEED)
        basla = time.perf_counter()
        if not boyut:
            from sklearn.ensemble import RandomForestClassifier
            from sklearn.svm import SVC
            model = {"lojistik": LogisticRegression(max_iter=1000),
                     "orman": RandomForestClassifier(n_estimators=200, random_state=SEED),
                     "svm": SVC(probability=True, random_state=SEED)}[ad].fit(a, y)
            olasilik = lambda x: model.predict_proba(x)[:, 1]
        else:
            model = tf.keras.Sequential()
            if metinsel:
                model.add(L.Embedding(k, 32, mask_zero=True))
                model.add(L.LSTM(boyut[0]))
                model.add(L.Dropout(oran))
            else:
                for n in boyut:
                    model.add(L.Dense(n, activation="relu"))
                    model.add(L.Dropout(oran))
            model.add(L.Dense(1, activation="sigmoid"))
            model.compile(optimizer="adam", loss="binary_crossentropy", metrics=["accuracy"])
            gecmis = model.fit(a, np.asarray(y), validation_data=(b, np.asarray(v)),
                               epochs=epoch, batch_size=batch, verbose=2,
                               callbacks=[tf.keras.callbacks.EarlyStopping(
                                   patience=2, restore_best_weights=True)])
            pd.DataFrame(gecmis.history).to_csv(klasor / (ad + ".csv"), index=False)
            olasilik = lambda x: model.predict(x, batch_size=batch, verbose=0).ravel()
        sure = time.perf_counter() - basla
        satirlar.append(dict(model=ad, saniye=sure, val_auc=roc_auc_score(v, olasilik(b)),
                             **puan(t, olasilik(c))))
    sonuc = pd.DataFrame(satirlar).sort_values("val_auc", ascending=False)
    sonuc.to_csv(klasor / "ozet.csv", index=False)
    return sonuc


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("konu", choices=["diyabet", "karaciger", "imdb", "jetson"])
    p.add_argument("dosya")
    p.add_argument("--epoch", type=int, default=10)
    p.add_argument("--batch", type=int, default=32)
    print(deney(**vars(p.parse_args())).to_string(index=False))
