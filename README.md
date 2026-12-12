# SMS Spam Tespiti

**[Canlı demo](https://spam-tespiti-x5akyu5e2gpmzmi2n44c9v.streamlit.app)**: uygulamayı tarayıcıdan dene.

Bir SMS mesajının **spam** (istenmeyen) mi yoksa **ham** (normal) mi olduğunu tahmin eden basit bir makine öğrenmesi projesi.

## Neler yapıyor?

- Mesajları **TF-IDF** ile sayısal özelliklere çevirir (tek kelime + iki kelimelik gruplar)
- 3 modeli karşılaştırır: **Naive Bayes**, **Lojistik Regresyon**, **Lineer SVM**
- Spam sınıfı az olduğu için doğruluk yerine **F1 skoru** kullanır (5 katlı çapraz doğrulama)
- En iyi modeli test verisinde değerlendirir, **karışıklık matrisi** ve **spam'i en çok işaret eden kelimeler** grafiğini kaydeder
- Yeni mesajlar için tahmin örneği gösterir

## Sonuçlar

Kaggle'daki **SMS Spam Collection** veri setiyle (5.169 benzersiz mesaj: 4.516 ham, 653 spam) elde edilen sonuçlar:

| Model | Çapraz doğrulama F1 (5 kat) |
|---|---|
| Naive Bayes | 0.731 |
| Lojistik Regresyon | 0.905 |
| **Lineer SVM** | **0.928** |

En iyi model olan Lineer SVM, ayrılan test verisinde (1.034 mesaj) şu sonuçları verdi:

| Sınıf | Kesinlik | Duyarlılık | F1 |
|---|---|---|---|
| ham | 0.98 | 1.00 | 0.99 |
| spam | 0.97 | 0.89 | 0.92 |

Genel doğruluk %98. Model, spam dediği mesajların %97'sinde haklı; gerçek spam mesajların ise yaklaşık %89'unu yakalıyor.

![Karışıklık matrisi](sonuclar/karisiklik_matrisi.png)
![Spam kelimeleri](sonuclar/spam_kelimeleri.png)

## Kurulum

```bash
pip install -r requirements.txt
```

## Veri seti

Proje, **SMS Spam Collection** veri setiyle çalışır (UCI Machine Learning Repository, Almeida ve Hidalgo; Kaggle üzerinden alındı). Veri seti `data/spam.csv` olarak repoda hazırdır.

Kendi dosyanı kullanmak istersen `python main.py --veri dosya_yolu` komutunu kullan. Kaynaklar:

- **Kaggle:** "SMS Spam Collection Dataset" → `spam.csv`
- **UCI:** "SMS Spam Collection" → `SMSSpamCollection`

`data/spam.csv` bulunamazsa program, `data/ornek_mesajlar.tsv` içindeki 40 mesajlık küçük örnekle çalışır. Bu örnek sadece kodu denemek içindir, sonuçları anlamlı değildir.

## Çalıştırma

```bash
python main.py
# veya dosyayı kendin belirt:
python main.py --veri data/spam.csv
```

Grafikler `sonuclar/` klasörüne kaydedilir.

## Web arayüzü (Streamlit)

Modeli tarayıcıdan denemek için:

```bash
streamlit run app.py
```

Açılan sayfada bir mesaj yaz ya da örnek butonlarından birini seç. Model mesajın spam olup olmadığını ve güven yüzdesini gösterir. Model her açılışta veriden eğitilir (birkaç saniye sürer).

## Klasör yapısı

```
spam-tespiti/
├── main.py
├── app.py
├── requirements.txt
├── data/
│   └── ornek_mesajlar.tsv
└── sonuclar/
```

## Geliştirme fikirleri

- Türkçe SMS/e-posta veri setiyle denemek
- Hiperparametre ayarı (`GridSearchCV`)
- Eğitilen modeli `joblib` ile kaydetmek

## Kullanılan araçlar

Python, scikit-learn, pandas, matplotlib
