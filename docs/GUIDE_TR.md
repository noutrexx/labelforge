# Çalıştırma rehberi

Deneyler 7 Kaggle defterinden oluşur. Önce 01, sonra 02 çalışır; 03–07 bu ikisinin çıktısını kullanır ve birbirinden bağımsızdır.
Bilgisayara bir şey kurmak gerekmez.

| Defter | Ne yapar | Süre |
| --- | --- | --- |
| `notebooks/01_pilot_upper_bound.ipynb` | Veriyi indirir, kümelere ayırır, iki büyük modeli 800 görüntüde dener, üst sınır modelini eğitir | ~2,5 saat |
| `notebooks/02_pseudo_labeling.ipynb` | Tüm eğitim verisini (~16.500 görüntü) iki büyük modelle etiketler | ~3–4 saat |
| `notebooks/03_phase1_experiments.ipynb` | YOLO'yu farklı etiketlerle eğitir (Aşama 1 ve 2) | deney başına ~2 saat |
| `notebooks/04_label_noise.ipynb` | Elle etiketlere bilerek eksik / yanlış kutu ekler | deney başına ~2 saat |
| `notebooks/05_seed_repeat_1.ipynb`, `06_seed_repeat_2.ipynb` | Ana deneyleri iki farklı tohumla tekrarlar | deney başına ~2 saat |
| `notebooks/07_active_selection.ipynb` | Elle etiketlenecek görüntüyü modele seçtirir | deney başına ~2 saat |

## Kullanılanlar (defterler kendisi indirir)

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

## 1. Defter 01: pilot ve üst sınır

1. [kaggle.com/code](https://www.kaggle.com/code) → **+ New Notebook**.
2. Üst menü **File → Import Notebook** → `notebooks/01_pilot_upper_bound.ipynb` → **Import**.
3. Sağ panel **Session options**: **Accelerator** `GPU T4 x2`, **Internet** `On`.
4. **Save Version → Save & Run All (Commit) → Save**. Arka planda çalışır, tarayıcı kapatılabilir.
5. Bitince kontrol et:
   - "Ölçüm fonksiyonları testi geçti." yazısı
   - Kümelerin görüntü sayıları: 800 doğrulama, 15.751 eğitim, 4.952 test
   - İki modelin **mAP** değerleri, sınıf tablosu ve grafik
   - **korunan_dogru_orani** ve **elenen_yanlis_orani**
   - 6 örnek resim (yeşil = gerçek, kırmızı = Grounding DINO, mavi = OWLv2)
   - `out/sonuc_ust_sinir.json` içindeki **test_mAP50** = üst sınır

## 2. Defter 02: otomatik etiketleme

1. `notebooks/02_pseudo_labeling.ipynb` dosyasını aynı şekilde içe aktar, ayarlar aynı.
2. **Save & Run All (Commit)**.
3. Bitince **Output**'ta şunlar olmalı: `etiket_gdino.json`, `etiket_owlv2.json`, `esikler.json`, `etiket_kalitesi.csv`, `etiket_kalitesi.png`, `ortak_tespit.json`.

**Yarıda kalırsa (12 saat sınırı veya hata):**
Sağ panel **+ Add Input → Your Work → 02 defteri** → ekle → tekrar **Save & Run All**. Biten kısımları atlar.

## 3. Defter 03–07: YOLO deneyleri

Her defter için:

1. Defteri içe aktar, GPU ve Internet ayarlarını yap.
2. **+ Add Input → Your Work** → **01** ve **02** defterlerini ekle.
3. **Save & Run All (Commit)**. Sonuç tablosu ve grafik `out/` klasörüne yazılır.

Defter 03'te deneyler 12 saat sınırı yüzünden birkaç çalıştırmaya bölünür. Ayar hücresindeki `EXPERIMENTS` listesi sırayla:

1. `["gdino", "owlv2", "ortak"]`
2. `["karisik_p10", "sadece_p10"]`
3. `["owlv2_sinif", "gdino_sinif", "karisik_p5", "karisik_p25", "sadece_p5", "sadece_p25"]`

`AUTO_SOURCE`, 1. çalıştırmada **doğrulama** mAP'si en yüksek çıkan etikettir (`owlv2`). Test sonucuna göre seçilmez; test kümesi yalnızca son ölçüm içindir.
Biten deneyler, önceki çalıştırmanın çıktısı girdi olarak eklenirse atlanır.

## 4. Sonuçları toplama

Çıktılar `results/` altına indirildikten sonra bilgisayarda (Python 3.12+):

```bash
python tools/summarize_results.py    # results/ozet.csv ve results/ozet_sinif.csv
python -m pytest tests               # ölçüm ve etiketleme kodunun testleri (numpy, pytest)
```

## Notlar

- Kaggle haftalık GPU kotası ~30 saat. Kalan süre: sağ üstte profil → **Settings** veya defterin sağ panelinde görünür.
- Bir oturum en fazla **12 saat** sürer. Bu yüzden işler parçalara bölündü.
- **Run All** ekranın başında olmanı ister; sekmeyi kapatırsan durur. **Save & Run All (Commit)** arka planda çalışır.
- Defterlerdeki ortak kodu değiştirme: kümelerin her defterde aynı çıkması buna bağlı. Değiştirirsen defter "Kümeler önceki defterle aynı değil!" hatası verir.
