import argparse
import time
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import train_test_split


def load_dataset(csv_path: str) -> tuple[pd.Series, pd.Series]:
    df = pd.read_csv(csv_path)
    expected_cols = {"review", "sentiment"}
    if not expected_cols.issubset(df.columns):
        raise ValueError(f"Beklenen sütunlar bulunamadı: {expected_cols}. Mevcut: {list(df.columns)}")

    df = df.dropna(subset=["review", "sentiment"]).copy()
    reviews = df["review"].str.replace("<br />", " ", regex=False)
    labels = df["sentiment"].str.strip().str.lower().map({"negative": 0, "positive": 1})

    if labels.isna().any():
        raise ValueError("Sentiment sütununda 'positive' ve 'negative' dışında değer var.")

    return reviews, labels


def run_experiment(
    x_train: pd.Series,
    x_test: pd.Series,
    y_train: pd.Series,
    y_test: pd.Series,
    max_features: int,
    ngram_max: int,
    c_value: float,
) -> dict:
    start_time = time.perf_counter()

    vectorizer = TfidfVectorizer(
        max_features=max_features,
        ngram_range=(1, ngram_max),
        stop_words="english",
        lowercase=True,
    )
    x_train_vec = vectorizer.fit_transform(x_train)
    x_test_vec = vectorizer.transform(x_test)

    model = LogisticRegression(C=c_value, max_iter=1000)
    model.fit(x_train_vec, y_train)

    preds = model.predict(x_test_vec)
    elapsed = time.perf_counter() - start_time

    return {
        "C": c_value,
        "max_features": max_features,
        "ngram_range": f"(1, {ngram_max})",
        "accuracy": accuracy_score(y_test, preds),
        "precision": precision_score(y_test, preds),
        "recall": recall_score(y_test, preds),
        "f1": f1_score(y_test, preds),
        "time_sec": elapsed,
        "report": classification_report(y_test, preds, target_names=["negative", "positive"]),
    }


def detect_changed_params(base: dict, exp: dict) -> list[str]:
    changed = []
    for key in ["C", "max_features", "ngram_range"]:
        if base[key] != exp[key]:
            changed.append(f"{key}: {base[key]} -> {exp[key]}")
    return changed


def print_comparison(base: dict, modified: dict, changed_params: list[str]) -> None:
    print("\n" + "=" * 76)
    print("KARŞILAŞTIRMA | Değişen Parametreler:")
    for item in changed_params:
        print(f"  - {item}")
    print("=" * 76)
    print(f"{'Metrik':<16} | {'İlk Hal (Base)':<16} | {'Değişen Hal':<16} | {'Fark':<12}")
    print("-" * 76)

    for metric in ["accuracy", "precision", "recall", "f1"]:
        b_val = base[metric]
        m_val = modified[metric]
        diff = m_val - b_val
        sign = "+" if diff >= 0 else ""
        print(f"{metric:<16} | {b_val:<16.4f} | {m_val:<16.4f} | {sign}{diff:<11.4f}")

    t_diff = modified["time_sec"] - base["time_sec"]
    t_sign = "+" if t_diff >= 0 else ""
    print(f"{'süre (sn)':<16} | {base['time_sec']:<16.2f} | {modified['time_sec']:<16.2f} | {t_sign}{t_diff:<11.2f}")
    print("=" * 76)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="IMDb Yorum Duygu Analizi - En Az 2 Parametre Değişimli Karşılaştırma"
    )
    parser.add_argument("--csv", type=str, default="IMDB Dataset.csv", help="CSV dosya yolu")
    parser.add_argument("--test-size", type=float, default=0.2, help="Test oranı (varsayılan: 0.2)")
    parser.add_argument("--random-state", type=int, default=42, help="Rastgelelik tohumu")

    # İlk hal (Base) parametreleri
    parser.add_argument("--base-c", type=float, default=1.0, help="İlk hal C değeri (varsayılan: 1.0)")
    parser.add_argument("--base-ngram-max", type=int, default=1, help="İlk hal n-gram üst sınırı (varsayılan: 1)")
    parser.add_argument(
        "--base-max-features", type=int, default=20000, help="İlk hal TF-IDF max_features (varsayılan: 20000)"
    )

    # Değişen hal (Experiment) parametreleri (varsayılan olarak C ve ngram_max değişir)
    parser.add_argument("--exp-c", type=float, default=0.25, help="Değişen hal C değeri (varsayılan: 0.25)")
    parser.add_argument(
        "--exp-ngram-max", type=int, default=2, help="Değişen hal n-gram üst sınırı (varsayılan: 2)"
    )
    parser.add_argument(
        "--exp-max-features",
        type=int,
        default=None,
        help="Değişen hal TF-IDF max_features (verilmezse ilk hal ile aynı kalır)",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    exp_max_features = args.exp_max_features if args.exp_max_features is not None else args.base_max_features

    reviews, labels = load_dataset(args.csv)

    x_train, x_test, y_train, y_test = train_test_split(
        reviews,
        labels,
        test_size=args.test_size,
        random_state=args.random_state,
        stratify=labels,
    )

    base_res = run_experiment(
        x_train,
        x_test,
        y_train,
        y_test,
        max_features=args.base_max_features,
        ngram_max=args.base_ngram_max,
        c_value=args.base_c,
    )

    mod_res = run_experiment(
        x_train,
        x_test,
        y_train,
        y_test,
        max_features=exp_max_features,
        ngram_max=args.exp_ngram_max,
        c_value=args.exp_c,
    )

    changed_params = detect_changed_params(base_res, mod_res)
    if len(changed_params) < 2:
        raise ValueError(
            f"En az 2 parametrenin değişmesi gerekiyor, şu an değişen sayısı: {len(changed_params)}."
        )

    print("=== İLK HAL (BASE) SINIFLANDIRMA RAPORU ===")
    print(
        f"Parametreler: C={args.base_c}, ngram=(1,{args.base_ngram_max}), max_features={args.base_max_features}"
    )
    print(base_res["report"])

    print("=== DEĞİŞEN HAL SINIFLANDIRMA RAPORU ===")
    print(
        f"Parametreler: C={args.exp_c}, ngram=(1,{args.exp_ngram_max}), max_features={exp_max_features}"
    )
    print(mod_res["report"])

    print_comparison(base_res, mod_res, changed_params)


if __name__ == "__main__":
    main()