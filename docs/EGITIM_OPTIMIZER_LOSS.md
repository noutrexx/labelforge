# YOLO11n eğitimi: optimizer ve loss

Bu projede YOLO'nun optimizer ve loss kodları değiştirilmedi; Ultralytics'in standart ayarları kullanıldı.
Bilerek sabit bırakıldı: deneyler arasında değişen tek şey eğitim etiketleri, sonuçtaki fark yalnızca etiketten gelsin diye.

Eğitimi başlatan kod bizim: [`src/common.py` → `train_and_test`](../src/common.py#L621-L658).
Aşağıdaki linkler Kaggle'da kullanılan Ultralytics **8.4.236** sürümünün kaynak koduna gider.

---

## 0. Model nasıl öğreniyor?

YOLO11n'in içinde 2,6 milyon sayı (ağırlık) var. Her eğitim adımında şu döngü döner:

1. **Tahmin:** 32 resimlik grup modele verilir, model kutu ve sınıf tahmin eder.
2. **Hata (loss):** Tahminler gerçek etiketlerle karşılaştırılır, "ne kadar yanıldın" puanı çıkar.
3. **Geri yayılım:** Her ağırlığın hatayı hangi yönde artırdığı hesaplanır (gradyan).
4. **Güncelleme (optimizer):** Her ağırlık, hatayı azaltan yöne biraz kaydırılır.

Bütün eğitim resimleri bir kez geçince 1 epoch olur; burada 50 epoch yapıldı.
Loss **neyin** düzeltileceğini, optimizer **nasıl** düzeltileceğini söyler.

Döngünün kodu: [trainer.py, satır 478-689](https://github.com/ultralytics/ultralytics/blob/v8.4.236/ultralytics/engine/trainer.py#L478-L689)

---

## 1. Optimizer

Kod: [trainer.py, satır 1226-1235](https://github.com/ultralytics/ultralytics/blob/v8.4.236/ultralytics/engine/trainer.py#L1226-L1235)

### Kavramlar
| Kavram | Değer | Anlamı |
|---|---|---|
| Öğrenme oranı | 0,01 | Her adımda ne kadar büyük düzeltme yapılacağı. Çok büyükse model savrulur, çok küçükse yavaş öğrenir. |
| Momentum | 0,9 | Önceki adımların yönü hatırlanır (yokuştan yuvarlanan top gibi). Zikzak çizmeyi önler. |
| Ağırlık küçültme | 0,0005 | Ağırlıklar her adımda çok az küçültülür; model ezberleyemez (overfitting azalır). |

### "auto" kuralı
Ultralytics toplam güncelleme sayısına bakarak optimizer'ı kendisi seçer:

| Durum | Seçilen | Öğrenme oranı | Bu projede |
|---|---|---|---|
| 10.000'den fazla güncelleme | **MuSGD** (SGD tabanlı) | 0,01 | Tam eğitim kümesi, ~12.300 güncelleme |
| 10.000 veya az | **AdamW** | 0,002 × 5 / (4 + 20) = 0,000417 | Yalnız %5-%25 elle etiketli küçük kümeler |

- Uzun eğitimde momentumlu SGD daha iyi genelleşir: görmediği test resimlerinde daha başarılıdır.
- AdamW her ağırlık için ayrı adım büyüklüğü ayarlar, az adımda hızlı öğrenir.
- Kaggle çıktısında görünen satır: `optimizer: MuSGD(lr=0.01, momentum=0.9)`

### Öğrenme oranı eğitim boyunca
- **Isınma (ilk 3 epoch):** Öğrenme oranı yavaşça artar. Model hazır COCO ağırlıklarıyla başlar; büyük ilk adım bu bilgiyi bozardı.
- **Azalma:** Sonra düz bir çizgiyle azalır, son epoch'ta başlangıcın %1'i olur. Başta kaba öğrenme, sonda ince ayar.
- **64'lük güncelleme:** Grup 32 resim, ama ağırlıklar 64 resimde bir güncellenir (iki grubun gradyanı toplanır); daha kararlı.

Ağırlıkları güncelleyen adım: [trainer.py, satır 930-940](https://github.com/ultralytics/ultralytics/blob/v8.4.236/ultralytics/engine/trainer.py#L930-L940)

---

## 2. Loss (hata puanı)

Kod: [loss.py, satır 463-484](https://github.com/ultralytics/ultralytics/blob/v8.4.236/ultralytics/utils/loss.py#L463-L484)

**Toplam hata = 7,5 × kutu hatası + 0,5 × sınıf hatası + 1,5 × kenar hatası**

YOLO resmi binlerce küçük noktaya böler, her noktada "nesne var mı, kutusu ne" diye tahmin yapar.
Önce hangi tahminin hangi gerçek nesneye ait olduğu eşleştirilir, sonra hata üç parçadan hesaplanır.

### a) Sınıf hatası (cls): BCE, ikili çapraz entropi
- Her tahmin 20 sınıfın her birine ayrı olasılık verir ("insan mı? %90", "köpek mi? %3").
- Olasılıklar **sigmoid** ile 0-1 arasına alınır; her sınıf ayrı bir evet / hayır sorusu.
- **Neden softmax değil?** Softmax sınıfların toplamını 1'e zorlar ("kesin tek bir sınıf"). Sigmoid "hiçbiri" diyebilir (arka plan) ve iki sınıfa benzeyen nesnede (kanepe / sandalye) ikisini birden düşünebilir.
- Doğru sınıfa yüksek olasılık verilirse hata küçük; emin olup yanılmak en ağır cezayı alır.

### b) Kutu hatası (box): CIoU

Kod: [loss.py, satır 139-143](https://github.com/ultralytics/ultralytics/blob/v8.4.236/ultralytics/utils/loss.py#L139-L143)

- **IoU** = iki kutunun kesişim alanı / birleşim alanı. Tam örtüşme 1, hiç örtüşmeme 0.
- Hata = **1 − IoU**: kutular örtüştükçe hata sıfıra iner.
- Sadece IoU yetmez: kutular hiç kesişmiyorsa IoU hep 0'dır, model hangi yöne gideceğini bilemez. **CIoU** iki ceza ekler:
  - **Merkez mesafesi:** merkezler uzaksa ceza büyük; kutu kesişmese bile doğru yöne çekilir.
  - **En-boy oranı:** gerçek kutu uzun ve inceyse (ayakta insan), tahmin de öyle olmalı.
- Ağırlığı en büyük parça (7,5): nesne tanımada asıl zor iş kutuyu doğru yere koymak.

### c) Kenar hatası (dfl): Distribution Focal Loss
- Model kutunun kenarını tek sayı değil, **olasılık dağılımı** olarak tahmin eder ("sol kenar %70 ihtimalle 5. noktada, %30 ihtimalle 6. noktada").
- Bulanık ya da yarısı görünen nesnelerde kenar belirsizdir; model bunu ifade edebilir.
- Doğru kenara en yakın iki noktaya verilen olasılık düşükse hata büyür; kenarlar daha keskin oturur.

### Normalleştirme
Her parça resimdeki nesne miktarına bölünür; kalabalık bir resim tek başına toplamı şişirmez.

---

## 3. Aktivasyon (bonus)
- Her evrişim bloğu: **Conv2d → BatchNorm → SiLU**. SiLU(x) = x × sigmoid(x).
- ReLU gibi negatif değerleri tamamen sıfırlamaz; "ölü nöron" sorunu olmaz, eğrisi yumuşaktır.
- Kod: [conv.py](https://github.com/ultralytics/ultralytics/blob/v8.4.236/ultralytics/nn/modules/conv.py)

---

## 4. Kaggle'da nerede görülür
- **Optimizer:** çıktıda `optimizer:` satırı.
- **Loss:** her epoch için `box_loss`, `cls_loss`, `dfl_loss` sütunları; epoch ilerledikçe üçü de düşer.
- **Grafik:** sonuç klasöründeki `egitim_egrileri.png`.

## Kısa özet
Loss üç parçalı: sınıf hatası BCE, kutu hatası CIoU, kenar hatası DFL (ağırlıklar 0,5 / 7,5 / 1,5).
Optimizer otomatik seçildi: uzun eğitimde momentumlu SGD (MuSGD), öğrenme oranı 0,01'den başlayıp %1'ine iner, ilk 3 epoch ısınma.
Bunlar YOLO'nun standart ayarları; değiştirilmedi ki deneyler arasındaki fark yalnızca etiketten gelsin.
