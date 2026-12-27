import os
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split, StratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    confusion_matrix,
    ConfusionMatrixDisplay,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    accuracy_score
)

import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers

# Rastgeleliği sabitleme (Adil karşılaştırma için)
SEED = 42
np.random.seed(SEED)
tf.random.set_seed(SEED)

# =========================================================
# 1. Veri Setini Bul ve Yükle
# =========================================================
csv_candidates = [
    'diyabet_verileri.csv',
    'diabetes_prediction_dataset (1).csv'
]
csv_path = next((p for p in csv_candidates if os.path.exists(p)), None)
if csv_path is None:
    raise FileNotFoundError("CSV dosyası bulunamadı! Kod ile CSV aynı klasörde olmalı.")

print(f"Veri seti yükleniyor: {csv_path}")
df = pd.read_csv(csv_path)


# =========================================================
# 2. Yardımcı Fonksiyonlar (Model ve Metrik Hesaplama)
# =========================================================
def build_model(input_size, activation='sigmoid', loss='binary_crossentropy', output_neurons=1):
    tf.keras.backend.clear_session()
    tf.random.set_seed(SEED)
    model = keras.Sequential([
        layers.Input(shape=(input_size,)),
        layers.Dense(128, activation='relu'),
        layers.Dropout(0.2),
        layers.Dense(64, activation='relu'),
        layers.Dropout(0.2),
        layers.Dense(32, activation='relu'),
        layers.Dense(output_neurons, activation=activation)
    ])
    model.compile(optimizer='adam', loss=loss, metrics=['accuracy'])
    return model


def evaluate_metrics(y_true, y_pred_probs, threshold=0.5):
    y_pred = (y_pred_probs >= threshold).astype(int)
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    tn, fp, fn, tp = cm.ravel()

    specificity = tn / (tn + fp) if (tn + fp) > 0 else 0.0
    precision = precision_score(y_true, y_pred, zero_division=0)
    recall = recall_score(y_true, y_pred, zero_division=0)
    f1 = f1_score(y_true, y_pred, zero_division=0)
    auc = roc_auc_score(y_true, y_pred_probs)
    acc = accuracy_score(y_true, y_pred)

    return {
        'Accuracy': round(float(acc), 4),
        'Precision': round(float(precision), 4),
        'Recall': round(float(recall), 4),
        'Specificity': round(float(specificity), 4),
        'F1': round(float(f1), 4),
        'AUC': round(float(auc), 4),
        'TN': int(tn),
        'FP': int(fp),
        'FN': int(fn),
        'TP': int(tp)
    }, cm


def prepare_data(df_raw, drop_first=True, use_scaler=True):
    df_enc = pd.get_dummies(df_raw, columns=['gender', 'smoking_history'], drop_first=drop_first)
    X = df_enc.drop(columns=['diabetes']).values.astype(np.float32)
    y = df_enc['diabetes'].values.astype(np.float32)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=SEED, stratify=y
    )

    if use_scaler:
        scaler = StandardScaler()
        X_train = scaler.fit_transform(X_train)
        X_test = scaler.transform(X_test)

    return X_train, X_test, y_train, y_test


EPOCHS = 10
BATCH_SIZE = 64
results = {}
cms = {}


# =========================================================
# 3. Deneylerin Çalıştırılması
# =========================================================
def run_standard_experiment(name, drop_first=True, use_scaler=True,
                            activation='sigmoid', loss='binary_crossentropy',
                            output_neurons=1):
    print(f"\n>>> Çalıştırılıyor: {name} ...")
    X_train, X_test, y_train, y_test = prepare_data(df, drop_first=drop_first, use_scaler=use_scaler)
    model = build_model(
        input_size=X_train.shape[1],
        activation=activation,
        loss=loss,
        output_neurons=output_neurons
    )
    model.fit(
        X_train, y_train,
        epochs=EPOCHS,
        batch_size=BATCH_SIZE,
        validation_split=0.2,
        verbose=0
    )

    preds = model.predict(X_test, verbose=0)
    if output_neurons == 2:
        y_pred_probs = preds[:, 1]
    else:
        y_pred_probs = preds.flatten()

    metrics, cm = evaluate_metrics(y_test, y_pred_probs)
    results[name] = metrics
    cms[name] = cm
    print(f"    Tamamlandı -> F1: {metrics['F1']} | AUC: {metrics['AUC']} | Recall: {metrics['Recall']} | Specificity: {metrics['Specificity']}")


# 0. Baseline (Orijinal Kod)
run_standard_experiment("0_Baseline")

# 1. drop_first=False
run_standard_experiment("1_DropFirst_False", drop_first=False)

# 2. 5-Fold Cross Validation (StratifiedKFold)
print("\n>>> Çalıştırılıyor: 2_5Fold_CV (5 katman sırayla eğitiliyor) ...")
df_enc_cv = pd.get_dummies(df, columns=['gender', 'smoking_history'], drop_first=True)
X_all = df_enc_cv.drop(columns=['diabetes']).values.astype(np.float32)
y_all = df_enc_cv['diabetes'].values.astype(np.float32)

skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
fold_metrics = []
total_cm = np.zeros((2, 2), dtype=int)

for fold, (train_idx, test_idx) in enumerate(skf.split(X_all, y_all), 1):
    X_tr, X_te = X_all[train_idx], X_all[test_idx]
    y_tr, y_te = y_all[train_idx], y_all[test_idx]

    scaler = StandardScaler()
    X_tr = scaler.fit_transform(X_tr)
    X_te = scaler.transform(X_te)

    model = build_model(input_size=X_tr.shape[1])
    model.fit(X_tr, y_tr, epochs=EPOCHS, batch_size=BATCH_SIZE, validation_split=0.2, verbose=0)
    y_probs = model.predict(X_te, verbose=0).flatten()

    m, cm = evaluate_metrics(y_te, y_probs)
    fold_metrics.append(m)
    total_cm += cm
    print(f"    Fold {fold}/5 bitti -> F1: {m['F1']} | AUC: {m['AUC']}")

# 5 Fold ortalaması (CM değerleri 5 katın toplamı = 100.000 örnek)
results["2_5Fold_CV"] = {
    'Accuracy': round(float(np.mean([m['Accuracy'] for m in fold_metrics])), 4),
    'Precision': round(float(np.mean([m['Precision'] for m in fold_metrics])), 4),
    'Recall': round(float(np.mean([m['Recall'] for m in fold_metrics])), 4),
    'Specificity': round(float(np.mean([m['Specificity'] for m in fold_metrics])), 4),
    'F1': round(float(np.mean([m['F1'] for m in fold_metrics])), 4),
    'AUC': round(float(np.mean([m['AUC'] for m in fold_metrics])), 4),
    'TN': int(total_cm[0, 0]),
    'FP': int(total_cm[0, 1]),
    'FN': int(total_cm[1, 0]),
    'TP': int(total_cm[1, 1])
}
cms["2_5Fold_CV"] = total_cm

# 3. No Scaler
run_standard_experiment("3_No_Scaler", use_scaler=False)

# 4a. Softmax (1 Nöron - Sadece kelimeyi değiştirince ne olur?)
run_standard_experiment("4a_Softmax_1Neuron", activation='softmax', loss='binary_crossentropy', output_neurons=1)

# 4b. Softmax (2 Nöron - Matematiksel olarak doğru Softmax kullanımı)
run_standard_experiment("4b_Softmax_2Neurons", activation='softmax', loss='sparse_categorical_crossentropy', output_neurons=2)

# 5. Loss = MSE
run_standard_experiment("5_Loss_MSE", loss='mse')


# =========================================================
# 4. Sonuçları Kaydet ve Yazdır
# =========================================================
results_df = pd.DataFrame(results).T
results_df.index.name = "Deney"

print("\n" + "=" * 95)
print("TÜM DENEYLERİN KARŞILAŞTIRMA TABLOSU")
print("=" * 95)
print(results_df.to_string())
print("=" * 95)

results_df.to_csv("diyabet_metrikleri.csv")
with open("diyabet_metrikleri.json", "w", encoding="utf-8") as f:
    json.dump(results, f, indent=4, ensure_ascii=False)

# =========================================================
# 5. GitHub İçin Grafikleri Oluştur
# =========================================================
# Grafik 1: Metrik Karşılaştırması
metrics_to_plot = ['Precision', 'Recall', 'Specificity', 'F1', 'AUC']
ax = results_df[metrics_to_plot].plot(kind='bar', figsize=(14, 6), width=0.75)
plt.title("Diyabet Tahmini DNN - Deneylere Göre Metrik Karşılaştırması", fontsize=13, fontweight='bold')
plt.ylabel("Skor (0 - 1)")
plt.ylim(0, 1.08)
plt.xticks(rotation=20, ha='right')
plt.grid(axis='y', linestyle='--', alpha=0.5)
plt.legend(loc='lower right')
plt.tight_layout()
plt.savefig("diyabet_model_karsilastirmasi.png", dpi=150)
plt.close()

# Grafik 2: Tüm Deneylerin Confusion Matrix Görselleri
fig, axes = plt.subplots(2, 4, figsize=(18, 9))
axes = axes.flatten()
for idx, (exp_name, cm) in enumerate(cms.items()):
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=['Yok (0)', 'Var (1)'])
    disp.plot(ax=axes[idx], cmap='Blues', colorbar=False, values_format='d')
    axes[idx].set_title(exp_name, fontsize=11, fontweight='bold')
    axes[idx].grid(False)

# Boş kalan 8. alt grafiği gizle
axes[-1].axis('off')
plt.suptitle("Deneylere Göre Karmaşıklık Matrisleri (Confusion Matrices)", fontsize=14, fontweight='bold')
plt.tight_layout()
plt.savefig("diyabet_hata_matrisleri.png", dpi=150)
plt.close()

print("\nDosyalar başarıyla kaydedildi:")
print(" - diyabet_metrikleri.csv")
print(" - diyabet_metrikleri.json")
print(" - diyabet_model_karsilastirmasi.png")
print(" - diyabet_hata_matrisleri.png")