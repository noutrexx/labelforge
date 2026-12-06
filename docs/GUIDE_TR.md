# Adım Adım Ne Yapacağım?

Elimde 3 defter var. Hepsi Kaggle'da, sırayla çalışacak. Bilgisayarıma hiçbir şey kurmam gerekmiyor.

| Defter | Ne yapar | Süre |
| --- | --- | --- |
| `notebooks/01_pilot_upper_bound.ipynb` | Veriyi indirir, kümelere ayırır, iki büyük modeli 800 görüntüde dener | ~40 dk |
| `notebooks/02_pseudo_labeling.ipynb` | Tüm eğitim verisini (~16.500 görüntü) iki büyük modelle etiketler | ~3–4 saat |
| `notebooks/03_phase1_experiments.ipynb` | YOLO'yu farklı etiketlerle eğitir, sonuç tablosunu çıkarır | deney başına 2–3 saat |

## Kullanılanlar (bunları indirmeme gerek yok, defterler kendisi indiriyor)

| Ne | Link | Açıklama |
| --- | --- | --- |
| Pascal VOC veri seti | [Resmi sayfa](http://host.robots.ox.ac.uk/pascal/VOC/) | 20 sınıflı, elle etiketli veri seti. Defter Ultralytics'in [GitHub kopyasından](https://github.com/ultralytics/assets/releases/tag/v0.0.0) indiriyor (resmi site sık çöküyor). |
| Grounding DINO | [huggingface.co/IDEA-Research/grounding-dino-tiny](https://huggingface.co/IDEA-Research/grounding-dino-tiny) | 1. etiketleyici büyük model |
| OWLv2 | [huggingface.co/google/owlv2-base-patch16-ensemble](https://huggingface.co/google/owlv2-base-patch16-ensemble) | 2. etiketleyici büyük model |
| YOLO11 nano | [docs.ultralytics.com/models/yolo11](https://docs.ultralytics.com/models/yolo11/) | Eğitilecek küçük model |
| Kaggle | [kaggle.com](https://www.kaggle.com) | Ücretsiz GPU (haftada ~30 saat) |

---

## 0. Kaggle hesabını hazırla (bir kere, 5 dk)

1. [kaggle.com](https://www.kaggle.com) → **Register** ile hesap aç.
2. [kaggle.com/settings](https://www.kaggle.com/settings) → **Phone Verification** → telefonunu doğrula.
   Bunu yapmazsan GPU ve internet açılmaz.

## 1. Defter 01'i çalıştır (~40 dk, ekranın başında)

1. [kaggle.com/code](https://www.kaggle.com/code) → **+ New Notebook**.
2. Üst menü **File → Import Notebook** → `notebooks/01_pilot_upper_bound.ipynb` dosyasını seç → **Import**.
3. Sağ panel **Session options**:
   - **Accelerator:** `GPU T4 x2` (yoksa `GPU P100`)
   - **Internet:** `On`
4. Üstte **Run All**.
5. Bekle. Bittiğinde şunlara bak:
   - "Ölçüm fonksiyonları testi geçti." yazısı (en üstte)
   - Kümelerin görüntü sayıları ve "Test kümesinde de bulunan eğitim görüntüsü sayısı"
   - İki modelin **mAP** değerleri, sınıf tablosu ve grafik
   - **korunan_dogru_orani** ve **elenen_yanlis_orani** (hocanın sorduğu)
   - 6 örnek resim (yeşil = gerçek, kırmızı = Grounding DINO, mavi = OWLv2)
6. Sağ üstte **Save Version → Quick Save** ile kaydet.

**Hata çıkarsa:** Hatanın son 20 satırını kopyalayıp bana gönder.

### 1b. Üst sınır modeli (arka planda, 2–3 saat)

1. Aynı defterde ilk ayar hücresinde `RUN_BASELINE = False` → `True` yap.
2. **Save Version → Save & Run All (Commit) → Save**.
3. Tarayıcıyı kapatabilirsin. Bitince Kaggle e-posta atar.
4. Defterin sayfasında **Output** sekmesinde `out/sonuc_ust_sinir.json` → **test_mAP50** değeri = üst sınır.

## 2. Defter 02'yi çalıştır (arka planda, ~3–4 saat)

1. Yeni defter aç, `notebooks/02_pseudo_labeling.ipynb` dosyasını içe aktar (1. adımdaki gibi).
2. Ayarlar: GPU + Internet On.
3. Direkt **Save Version → Save & Run All (Commit)**.
4. Bitince **Output**'ta şunlar olmalı: `etiket_gdino.json`, `etiket_owlv2.json`, `esikler.json`, `etiket_kalitesi.csv`, `etiket_kalitesi.png`, `ortak_tespit.json`.

**Yarıda kalırsa (12 saat sınırı veya hata):**
Sağ panel **+ Add Input → Your Work → 02 defteri** → ekle → tekrar **Save & Run All**. Biten kısımları atlar.

## 3. Defter 03'ü çalıştır (iki kez, her biri ~6–9 saat)

**1. çalıştırma**

1. Yeni defter aç, `notebooks/03_phase1_experiments.ipynb` dosyasını içe aktar.
2. GPU + Internet On.
3. Sağ panel **+ Add Input → Your Work** → **02 defterini** ekle. 1b'yi yaptıysan **01 defterini** de ekle.
4. Ayar hücresi: `EXPERIMENTS = ["gdino", "owlv2", "ortak"]` (olduğu gibi bırak).
5. **Save Version → Save & Run All (Commit)**.

**2. çalıştırma**

1. Sonuç tablosunda `gdino`, `owlv2`, `ortak` arasında **test_mAP50** değeri en yüksek olanı bul.
2. Ayar hücresi:
   - `EXPERIMENTS = ["karisik_p10", "sadece_p10"]`
   - `AUTO_SOURCE = "..."` → 1. maddede bulduğun ad
3. **+ Add Input → Your Work → 03 defteri** (1. çalıştırmanın çıktısı) ekle.
4. **Save & Run All (Commit)**.
5. Sonunda `asama1_sonuclar.csv` ve `asama1_sonuclar.png` = **Aşama 1'in bütün sonuçları**.

## 4. Sonra

- Sonuç tablosunu ve grafikleri bana gönder, birlikte yorumlayalım.
- Sonuçları hocaya kısa bir mail ile ilet, Aşama 2 için görüş al.

## Bilmen gerekenler

- Kaggle haftalık GPU kotası ~30 saat. Kalan süre: sağ üstte profil → **Settings** veya defterin sağ panelinde görünür.
- Bir oturum en fazla **12 saat** sürer. Bu yüzden işler parçalara bölündü.
- **Run All** ekranın başında olmanı ister; sekmeyi kapatırsan durur. **Save & Run All (Commit)** arka planda çalışır.
- Defterlerdeki ortak kodu değiştirme: kümelerin her defterde aynı çıkması buna bağlı. Değiştirirsen defter "Kümeler önceki defterle aynı değil!" hatası verir.
