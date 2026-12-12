"""SMS Spam Tespiti - Streamlit arayüzü

Çalıştırmak için:  streamlit run app.py
"""

import streamlit as st
from sklearn.calibration import CalibratedClassifierCV
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.svm import LinearSVC

from main import RANDOM_STATE, ORNEK_DOSYA, veri_dosyasini_bul, veriyi_yukle

ORNEK_MESAJLAR = {
    "Spam örneği": "Congratulations! You won a free prize, click the link to claim",
    "Normal mesaj örneği": "Are we meeting at the library after class?",
}


@st.cache_resource(show_spinner="Model eğitiliyor...")
def modeli_egit():
    """Veriyi yükler, modeli eğitir. Sonuç önbelleğe alınır (bir kez çalışır)."""
    dosya = veri_dosyasini_bul()
    df = veriyi_yukle(dosya)
    X_train, X_test, y_train, y_test = train_test_split(
        df["mesaj"], df["spam_mi"], test_size=0.2,
        stratify=df["spam_mi"], random_state=RANDOM_STATE,
    )
    # LinearSVC olasılık vermez; CalibratedClassifierCV ile güven yüzdesi elde ediyoruz
    model = make_pipeline(
        TfidfVectorizer(stop_words="english", ngram_range=(1, 2)),
        CalibratedClassifierCV(LinearSVC(class_weight="balanced"), cv=3),
    )
    model.fit(X_train, y_train)
    return model, len(df), model.score(X_test, y_test), dosya == ORNEK_DOSYA


st.set_page_config(page_title="SMS Spam Tespiti", page_icon="📩")
st.title("📩 SMS Spam Tespiti")
st.write("Bir mesaj yaz, model spam olup olmadığını tahmin etsin. (Model İngilizce mesajlarla eğitildi.)")

model, mesaj_sayisi, dogruluk, ornek_mi = modeli_egit()

if ornek_mi:
    st.warning(
        "Gerçek veri seti bulunamadı, küçük örnek veriyle eğitildi. "
        "Sonuçlar güvenilir değil. `data/spam.csv` dosyasını ekle."
    )

# Örnek butonları metin kutusunu doldurur
if "mesaj" not in st.session_state:
    st.session_state["mesaj"] = ""
sutunlar = st.columns(len(ORNEK_MESAJLAR))
for sutun, (ad, metin) in zip(sutunlar, ORNEK_MESAJLAR.items()):
    if sutun.button(ad):
        st.session_state["mesaj"] = metin

mesaj = st.text_area("Mesaj", key="mesaj", height=120, placeholder="Mesajı buraya yaz...")

if st.button("Tahmin et", type="primary"):
    if not mesaj.strip():
        st.info("Önce bir mesaj yaz.")
    else:
        spam_olasiligi = float(model.predict_proba([mesaj])[0][1])
        if spam_olasiligi >= 0.5:
            st.error(f"🚨 SPAM  (güven: %{spam_olasiligi * 100:.0f})")
        else:
            st.success(f"✅ Normal mesaj  (güven: %{(1 - spam_olasiligi) * 100:.0f})")
        st.progress(spam_olasiligi, text=f"Spam olasılığı: %{spam_olasiligi * 100:.0f}")

st.caption(f"Model {mesaj_sayisi} mesajla eğitildi · test doğruluğu: %{dogruluk * 100:.1f}")
