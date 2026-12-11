"""SMS Spam Tespiti

Bir mesajın spam (istenmeyen) mi yoksa normal (ham) mi olduğunu
TF-IDF + makine öğrenmesi modelleriyle tahmin eder.

Kullanım:
    python main.py                          # data/ içindeki gerçek veriyi bulur
    python main.py --veri data/spam.csv     # dosyayı kendin belirt
"""

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # Ekran olmadan grafik kaydedebilmek için
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import ConfusionMatrixDisplay, classification_report, f1_score
from sklearn.model_selection import cross_val_score, train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import make_pipeline
from sklearn.svm import LinearSVC

RANDOM_STATE = 42
DATA_KLASORU = Path("data")
CIKTI_KLASORU = Path("sonuclar")
ORNEK_DOSYA = DATA_KLASORU / "ornek_mesajlar.tsv"
# Gerçek veri seti için aranacak dosya adları (sırayla)
GERCEK_VERI_ADAYLARI = ["spam.csv", "SMSSpamCollection", "SMSSpamCollection.tsv"]


def veri_dosyasini_bul(yol=None):
    """Kullanılacak veri dosyasını döndürür; gerçek veri yoksa örneğe düşer."""
    if yol:
        return Path(yol)
    for ad in GERCEK_VERI_ADAYLARI:
        aday = DATA_KLASORU / ad
        if aday.exists():
            return aday
    print("UYARI: Gerçek veri seti bulunamadı, küçük ÖRNEK dosya kullanılıyor.")
    print("       Sonuçlar gerçekçi olmaz. README'deki adımlarla veriyi indir.\n")
    return ORNEK_DOSYA


def veriyi_yukle(dosya):
    """CSV (Kaggle: v1,v2) veya TSV (UCI: etiket<TAB>mesaj) dosyasını okur."""
    if dosya.suffix.lower() == ".csv":
        df = pd.read_csv(dosya, encoding="latin-1")
        df = df.iloc[:, :2]  # Kaggle dosyasındaki boş fazladan sütunları at
    else:
        df = pd.read_csv(
            dosya, sep="\t", header=None, quoting=3, encoding="utf-8",
            encoding_errors="replace",
        )
    df.columns = ["etiket", "mesaj"]
    df = df.dropna().drop_duplicates()
    df["spam_mi"] = (df["etiket"].str.lower() == "spam").astype(int)
    return df


def veriyi_incele(df):
    print("=== Veri Seti ===")
    print(f"Mesaj sayısı: {len(df)}")
    print(df["etiket"].value_counts().to_string())
    print(f"Ortalama mesaj uzunluğu: {df['mesaj'].str.len().mean():.0f} karakter\n")


def modelleri_kur():
    """Aynı TF-IDF özellikleriyle 3 farklı sınıflandırıcı."""
    def tfidf():
        return TfidfVectorizer(lowercase=True, stop_words="english", ngram_range=(1, 2))

    return {
        "Naive Bayes": make_pipeline(tfidf(), MultinomialNB()),
        "Lojistik Regresyon": make_pipeline(
            tfidf(), LogisticRegression(max_iter=1000, class_weight="balanced")
        ),
        "Lineer SVM": make_pipeline(tfidf(), LinearSVC(class_weight="balanced")),
    }


def modelleri_karsilastir(modeller, X_train, y_train):
    """Spam sınıfı az olduğu için doğruluk yerine F1 skoruyla karşılaştırır."""
    print("=== Çapraz Doğrulama (5 kat, F1) ===")
    sonuc = {}
    for ad, model in modeller.items():
        skor = cross_val_score(model, X_train, y_train, cv=5, scoring="f1")
        sonuc[ad] = skor.mean()
        print(f"{ad:20s} F1: {skor.mean():.3f}  (std: {skor.std():.3f})")
    print()
    return sonuc


def degerlendir(ad, model, X_train, X_test, y_train, y_test):
    model.fit(X_train, y_train)
    tahmin = model.predict(X_test)
    print(f"=== Test Sonucu: {ad} ===")
    print(f"F1 (spam): {f1_score(y_test, tahmin):.3f}")
    print(classification_report(y_test, tahmin, target_names=["ham", "spam"], zero_division=0))

    fig, ax = plt.subplots(figsize=(5, 4))
    ConfusionMatrixDisplay.from_predictions(
        y_test, tahmin, display_labels=["ham", "spam"], ax=ax, cmap="Purples"
    )
    ax.set_title(f"Karışıklık Matrisi - {ad}")
    fig.tight_layout()
    fig.savefig(CIKTI_KLASORU / "karisiklik_matrisi.png", dpi=150)
    plt.close(fig)
    return model


def spam_kelimelerini_ciz(X_train, y_train, n=15):
    """Lojistik regresyonda spam'e en çok işaret eden kelimeleri çizer."""
    model = make_pipeline(
        TfidfVectorizer(stop_words="english"),
        LogisticRegression(max_iter=1000, class_weight="balanced"),
    )
    model.fit(X_train, y_train)
    kelimeler = model[0].get_feature_names_out()
    katsayilar = pd.Series(model[1].coef_[0], index=kelimeler).nlargest(n).sort_values()

    fig, ax = plt.subplots(figsize=(7, 5))
    katsayilar.plot.barh(ax=ax, color="#7b4fa3")
    ax.set_title(f"Spam'i en çok işaret eden {n} kelime")
    ax.set_xlabel("Katsayı")
    fig.tight_layout()
    fig.savefig(CIKTI_KLASORU / "spam_kelimeleri.png", dpi=150)
    plt.close(fig)


def yeni_mesajlari_tahmin_et(model):
    print("=== Yeni Mesaj Denemeleri ===")
    mesajlar = [
        "Congratulations! You won a free prize, click the link to claim",
        "Are we meeting at the library after class?",
        "URGENT: verify your account now or it will be suspended",
    ]
    for m, t in zip(mesajlar, model.predict(mesajlar)):
        print(f"[{'SPAM' if t else 'ham '}] {m}")


def main():
    parser = argparse.ArgumentParser(description="SMS spam tespiti")
    parser.add_argument("--veri", help="Veri dosyası yolu (.csv veya .tsv)")
    args = parser.parse_args()

    CIKTI_KLASORU.mkdir(exist_ok=True)
    df = veriyi_yukle(veri_dosyasini_bul(args.veri))
    veriyi_incele(df)

    X_train, X_test, y_train, y_test = train_test_split(
        df["mesaj"], df["spam_mi"], test_size=0.2,
        stratify=df["spam_mi"], random_state=RANDOM_STATE,
    )

    modeller = modelleri_kur()
    cv = modelleri_karsilastir(modeller, X_train, y_train)
    en_iyi = max(cv, key=cv.get)
    model = degerlendir(en_iyi, modeller[en_iyi], X_train, X_test, y_train, y_test)
    spam_kelimelerini_ciz(X_train, y_train)
    yeni_mesajlari_tahmin_et(model)
    print(f"\nGrafikler '{CIKTI_KLASORU}' klasörüne kaydedildi.")


if __name__ == "__main__":
    main()
