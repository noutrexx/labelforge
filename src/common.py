# %% [markdown]
# ---
# ## Ortak kod
# Bu bölüm bütün defterlerde aynıdır. Veri kümeleri her defterde birebir aynı çıksın diye burayı **değiştirme**.

# %%
import subprocess
import sys
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "ultralytics"], check=False)

import os
import json
import random
import hashlib
import zipfile
import shutil
import time
import urllib.request
import xml.etree.ElementTree as ET
from pathlib import Path
from collections import Counter

import numpy as np

SEED = 42        # bütün rastgele işlemler bu tohumdan başlar, sonuçlar tekrar üretilebilir
VAL_N = 800      # doğrulama kümesindeki görüntü sayısı

# Klasörler: Kaggle'da /kaggle/working, kendi bilgisayarımızda ./work
ON_KAGGLE = Path("/kaggle/working").exists()
if ON_KAGGLE:
    WORK = Path("/kaggle/working")
    RAW = Path("/tmp/voc")          # ham veri /tmp'ye iner, çıktıya kaydedilmez
    YOLO_DIR = Path("/tmp/yolo")
else:
    WORK = Path("work")
    RAW = WORK / "raw"
    YOLO_DIR = WORK / "yolo"
INPUT = Path("/kaggle/input")       # önceki defterlerin çıktıları buraya eklenir (Add Input)
OUT = WORK / "out"
OUT.mkdir(parents=True, exist_ok=True)

# Pascal VOC'un 20 sınıfı
CLASSES = ["aeroplane", "bicycle", "bird", "boat", "bottle", "bus", "car", "cat", "chair", "cow",
           "diningtable", "dog", "horse", "motorbike", "person", "pottedplant", "sheep", "sofa",
           "train", "tvmonitor"]
# Etiketleyici modellere metin olarak verilen adlar. "diningtable" gibi bitişik adları
# modeller tanımıyor, bu yüzden günlük İngilizce kullanılır. Sıra CLASSES ile aynı.
NAMES = ["airplane", "bicycle", "bird", "boat", "bottle", "bus", "car", "cat", "chair", "cow",
         "dining table", "dog", "horse", "motorcycle", "person", "potted plant", "sheep", "sofa",
         "train", "tv monitor"]
assert len(CLASSES) == 20 and len(NAMES) == 20

# Etiketleyici modellerin kutuları bu düşük eşiklerle kaydedilir. Asıl eşik sonradan doğrulama
# kümesinde seçilir; düşük kaydedersek her eşiği modeli tekrar çalıştırmadan deneyebiliriz.
LOW = {"gdino": 0.15, "owlv2": 0.05}


def find_input(name, include_out=True):
    """Dosyayı önce bu oturumun çıktısında, sonra eklenen girdilerde (Add Input) arar. Yoksa None."""
    places = [INPUT]
    if include_out:
        places = [OUT, INPUT]
    for place in places:
        if not place.exists():
            continue
        hits = sorted(place.rglob(name))
        if hits:
            return hits[0]
    return None

# %% [markdown]
# ### Ölçüm fonksiyonları
# AP hesabı VOC usulü: IoU ≥ 0,5 ise doğru sayılır, "difficult" işaretli nesneler ne doğru ne yanlış sayılır.
# En alttaki küçük test hata bulursa defter burada durur.

# %%
def iou(box, boxes):
    """Bir kutunun (x1, y1, x2, y2) bir kutu listesindeki her kutuyla IoU'su (kesişim / birleşim)."""
    boxes = np.asarray(boxes, dtype=float).reshape(-1, 4)
    # kesişim dikdörtgeninin köşeleri
    x1 = np.maximum(box[0], boxes[:, 0])
    y1 = np.maximum(box[1], boxes[:, 1])
    x2 = np.minimum(box[2], boxes[:, 2])
    y2 = np.minimum(box[3], boxes[:, 3])
    inter = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)   # kesişmiyorsa 0

    area = (box[2] - box[0]) * (box[3] - box[1])
    areas = (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])
    union = area + areas - inter
    return inter / (union + 1e-9)    # 1e-9: sıfıra bölmeyi önler


def match_class(preds, recs, c, iou_thr=0.5):
    """Bir sınıfın tahminlerini gerçek kutularla eşleştirir.

    preds: {görüntü_id: [(sınıf, skor, kutu), ...]}
    Döner: ([(skor, durum, gerçek_kutu_anahtarı), ...], gerçek nesne sayısı)
    durum: 1 = doğru, 0 = yanlış, -1 = difficult nesne (hesaba katılmaz)
    """
    # Her görüntüdeki bu sınıfa ait gerçek kutular
    gts = {}
    npos = 0
    for r in recs:
        objs = [o for o in r["objs"] if o["c"] == c]
        if not objs:
            continue
        boxes = np.array([o["b"] for o in objs], float)
        difficult = np.array([o["d"] for o in objs], bool)
        used = np.zeros(len(objs), bool)       # bir gerçek kutu yalnızca bir kez doğru sayılır
        gts[r["id"]] = (boxes, difficult, used)
        npos += sum(1 for o in objs if not o["d"])

    # Bu sınıfın bütün tahminleri, skoru yüksek olan önce
    ids = {r["id"] for r in recs}
    dets = []
    for rid, ds in preds.items():
        if rid not in ids:
            continue
        for cls, score, box in ds:
            if cls == c:
                dets.append((score, rid, box))
    dets.sort(key=lambda d: -d[0])

    out = []
    for score, rid, box in dets:
        if rid not in gts:                      # görüntüde bu sınıftan nesne yok
            out.append((score, 0, None))
            continue
        boxes, difficult, used = gts[rid]
        overlaps = iou(box, boxes)
        j = int(overlaps.argmax())              # en çok örtüşen gerçek kutu
        if overlaps[j] < iou_thr:
            out.append((score, 0, None))
        elif difficult[j]:
            out.append((score, -1, None))
        elif used[j]:                           # aynı nesneye ikinci kutu: yanlış
            out.append((score, 0, None))
        else:
            used[j] = True
            out.append((score, 1, (rid, c, j)))
    return out, npos


def voc_ap(matched, npos):
    """Precision-recall eğrisinin altındaki alan (VOC2010 ve sonrası, bütün noktalar)."""
    flags = [f for _, f, _ in matched if f != -1]
    if npos == 0:
        return float("nan")
    if not flags:
        return 0.0
    flags = np.array(flags)
    tp = np.cumsum(flags == 1)
    fp = np.cumsum(flags == 0)
    recall = tp / npos
    precision = tp / np.maximum(tp + fp, 1e-9)

    # Eğrinin başına ve sonuna nokta ekle, precision'ı sağdan sola azalmayan hale getir
    mrec = np.concatenate([[0], recall, [1]])
    mpre = np.concatenate([[0], precision, [0]])
    for i in range(len(mpre) - 2, -1, -1):
        mpre[i] = max(mpre[i], mpre[i + 1])
    # recall'un değiştiği yerlerde dikdörtgenlerin alanını topla
    idx = np.where(mrec[1:] != mrec[:-1])[0]
    return float(np.sum((mrec[idx + 1] - mrec[idx]) * mpre[idx + 1]))


def counts_at(matched, thr):
    """Skoru eşik üstündeki tahminlerde (doğru, yanlış) sayısı.
    Eşleştirme skor sırasıyla yapıldığı için sonradan eşikle kesmek doğru sonuç verir."""
    tp = 0
    fp = 0
    for score, flag, _ in matched:
        if score < thr:
            continue
        if flag == 1:
            tp += 1
        elif flag == 0:
            fp += 1
    return tp, fp


def evaluate(preds, recs):
    """Her sınıf için AP ve eşleştirme listesi."""
    res = {}
    for c in range(len(CLASSES)):
        matched, npos = match_class(preds, recs, c)
        res[c] = {"ap": voc_ap(matched, npos), "matched": matched, "npos": npos}
    return res


def mean_ap(ev):
    """Sınıfların AP ortalaması (mAP)."""
    return float(np.nanmean([e["ap"] for e in ev.values()]))


def prf(ev, thr=0.0):
    """Bütün sınıflar birlikte precision, recall ve F1."""
    TP = FP = NPOS = 0
    for e in ev.values():
        tp, fp = counts_at(e["matched"], thr)
        TP += tp
        FP += fp
        NPOS += e["npos"]
    p = TP / max(TP + FP, 1)     # bulduklarımızın ne kadarı doğru
    r = TP / max(NPOS, 1)        # gerçek nesnelerin ne kadarını bulduk
    f1 = 2 * p * r / max(p + r, 1e-9)
    return p, r, f1


def best_threshold(ev, grid=np.round(np.arange(0.05, 0.96, 0.05), 2)):
    """0,05 ile 0,95 arasında, bütün sınıflar birlikte F1'i en yüksek yapan güven eşiği.
    F1 seçtik çünkü precision ile recall'u birlikte dengeler: yalnız precision'a bakmak
    eşiği çok yükseltir (eksik etiket), yalnız recall'a bakmak çok düşürür (yanlış etiket)."""
    f1s = [prf(ev, t)[2] for t in grid]
    return float(grid[int(np.argmax(f1s))])


def self_test():
    recs = [{"id": "a", "objs": [{"c": 0, "b": [0, 0, 10, 10], "d": 0}, {"c": 0, "b": [20, 20, 30, 30], "d": 1}]},
            {"id": "b", "objs": [{"c": 1, "b": [0, 0, 10, 10], "d": 0}]}]
    # gerçek etiketleri tahmin olarak verirsek AP 1 olmalı
    gt_preds = {r["id"]: [(o["c"], 1.0, o["b"]) for o in r["objs"] if not o["d"]] for r in recs}
    ev = evaluate(gt_preds, recs)
    assert ev[0]["ap"] == 1.0 and ev[1]["ap"] == 1.0, ev
    # difficult nesne yok sayılır, aynı nesneye ikinci kutu yanlıştır
    p = {"a": [(0, 0.9, [0, 0, 10, 10]), (0, 0.8, [20, 20, 30, 30]), (0, 0.7, [0, 0, 10, 10])]}
    m, npos = match_class(p, recs, 0)
    assert [f for _, f, _ in m] == [1, -1, 0] and npos == 1, m
    # önce yanlış sonra doğru kutu: AP 0,5
    p = {"a": [(0, 0.9, [50, 50, 60, 60]), (0, 0.8, [0, 0, 10, 10])]}
    assert abs(voc_ap(*match_class(p, recs, 0)) - 0.5) < 1e-9
    # yarısı örtüşen iki kare: IoU 1/3
    assert abs(iou([0, 0, 10, 10], [[5, 0, 15, 10]])[0] - 1 / 3) < 1e-9
    print("Ölçüm fonksiyonları testi geçti.")


self_test()

# %% [markdown]
# ### Veriyi indir ve oku
# İlk çalıştırmada üç zip, toplam ~2,8 GB indirilir (5–10 dk).

# %%
URL = "https://github.com/ultralytics/assets/releases/download/v0.0.0/"
ZIPS = ["VOCtrainval_06-Nov-2007.zip", "VOCtest_06-Nov-2007.zip", "VOCtrainval_11-May-2012.zip"]


def download_voc():
    RAW.mkdir(parents=True, exist_ok=True)
    for z in ZIPS:
        done = RAW / (z + ".done")      # bu dosya varsa zip daha önce açılmış demektir
        if done.exists():
            continue
        dst = RAW / z
        print("indiriliyor:", z)
        urllib.request.urlretrieve(URL + z, dst)
        with zipfile.ZipFile(dst) as f:
            f.extractall(RAW)
        dst.unlink()
        done.touch()


def find_year(year, split):
    """İçinde istenen bölüm listesi olan VOC klasörünü bulur (zip'ler farklı klasörlere açılabiliyor)."""
    for p in RAW.rglob("Annotations"):
        d = p.parent
        if d.name == year and (d / "ImageSets" / "Main" / f"{split}.txt").exists():
            return d
    raise FileNotFoundError(f"{year} {split} bulunamadı, {RAW} klasörünü kontrol et")


def parse(year_dir, split):
    """VOC XML etiketlerini okur. Her görüntü: {id, path, w, h, objs: [{c, b, d}]}"""
    ids = (year_dir / "ImageSets" / "Main" / f"{split}.txt").read_text().split()
    recs = []
    for i in ids:
        root = ET.parse(year_dir / "Annotations" / f"{i}.xml").getroot()
        w = int(float(root.find("size/width").text))
        h = int(float(root.find("size/height").text))
        objs = []
        for o in root.findall("object"):
            name = o.find("name").text.strip()
            if name not in CLASSES:
                continue
            bb = o.find("bndbox")
            x1 = float(bb.find("xmin").text)
            y1 = float(bb.find("ymin").text)
            x2 = float(bb.find("xmax").text)
            y2 = float(bb.find("ymax").text)
            d = o.find("difficult")
            difficult = int(d.text) if d is not None and d.text else 0
            # VOC piksel sayımı 1'den başlar, biz 0'dan başlatıyoruz
            objs.append({"c": CLASSES.index(name), "b": [x1 - 1, y1 - 1, x2, y2], "d": difficult})
        recs.append({"id": i, "path": str(year_dir / "JPEGImages" / f"{i}.jpg"), "w": w, "h": h, "objs": objs})
    return recs


download_voc()
pool = parse(find_year("VOC2007", "trainval"), "trainval") + parse(find_year("VOC2012", "trainval"), "trainval")
test = parse(find_year("VOC2007", "test"), "test")
print(f"Eğitim havuzu: {len(pool)} görüntü, test: {len(test)} görüntü")

# %% [markdown]
# ### Eğitim / test ayrılığı ve bölümleme
# Test görüntüleri dosya özetiyle (MD5) eğitim havuzunda aranır; aynısı bulunursa havuzdan çıkarılır.
# Elle etiketli kümeler iç içedir (%5 ⊂ %10 ⊂ %25) ve her sınıf %5'lik kümede en az 20 görüntüde bulunur.

# %%
def md5(p):
    return hashlib.md5(Path(p).read_bytes()).hexdigest()


# Aynı görüntü hem eğitimde hem testte olursa test sonucu şişer; o yüzden çıkarıyoruz.
test_hashes = {md5(r["path"]) for r in test}
dups = [r["id"] for r in pool if md5(r["path"]) in test_hashes]
print("Test kümesinde de bulunan eğitim görüntüsü sayısı:", len(dups))
pool = [r for r in pool if r["id"] not in set(dups)]

# Havuzu karıştır: ilk 800 doğrulama, geri kalanı eğitim
rng = random.Random(SEED)
ids = sorted(r["id"] for r in pool)
rng.shuffle(ids)
val_ids = ids[:VAL_N]
train_ids = ids[VAL_N:]
by_id = {r["id"]: r for r in pool}


def class_image_counts(id_list):
    """Her sınıfın kaç görüntüde geçtiği."""
    cnt = Counter()
    for i in id_list:
        cnt.update({o["c"] for o in by_id[i]["objs"] if not o["d"]})
    return cnt


# Elle etiketlenecek görüntüler: eğitim kümesini karıştırıp baştan %5, %10, %25 alıyoruz.
# %5'lik kümede her sınıf en az 20 görüntüde yoksa başka bir karıştırma deniyoruz.
for extra in range(50):
    order = train_ids[:]
    random.Random(SEED + 1000 + extra).shuffle(order)
    n5 = round(len(order) * 0.05)
    n10 = round(len(order) * 0.10)
    n25 = round(len(order) * 0.25)
    counts = class_image_counts(order[:n5])
    if min(counts.get(c, 0) for c in range(20)) >= 20:
        break
else:
    raise RuntimeError("Sınıf dengesi sağlanamadı")
manual = {"p5": order[:n5], "p10": order[:n10], "p25": order[:n25]}

splits = {"seed": SEED, "manual_seed": SEED + 1000 + extra, "removed_duplicates": dups,
          "val": val_ids, "train": train_ids, "test": [r["id"] for r in test], **manual}
prev = find_input("splits.json", include_out=False)
if prev:   # önceki bir defterin çıktısı eklendiyse kümeler birebir aynı mı?
    old = json.loads(prev.read_text())
    for k in ("val", "train", "test", "p5", "p10", "p25"):
        assert old[k] == splits[k], f"{k} kümesi önceki defterle aynı değil!"
    print("Kümeler önceki defterle birebir aynı.")
(OUT / "splits.json").write_text(json.dumps(splits))
print({k: len(v) for k, v in splits.items() if isinstance(v, list)})

val = [by_id[i] for i in val_ids]
train = [by_id[i] for i in train_ids]

# %% [markdown]
# ### Etiketleyici modeller ve etiket yardımcıları

# %%
def clip_box(b, r):
    """Kutuyu görüntünün sınırları içine kırpar."""
    return [max(0.0, b[0]), max(0.0, b[1]), min(float(r["w"]), b[2]), min(float(r["h"]), b[3])]


def nms(dets, thr=0.5):
    """Non-maximum suppression: aynı sınıfta IoU > thr olan kutulardan yalnızca skoru en yüksek olan kalır.
    Etiketleyici modeller bir nesneye birden çok kutu verebiliyor; bunları teke indiriyoruz."""
    import torch
    from torchvision.ops import batched_nms
    if not dets:
        return dets
    classes = torch.tensor([d[0] for d in dets])
    scores = torch.tensor([d[1] for d in dets], dtype=torch.float32)
    boxes = torch.tensor([d[2] for d in dets], dtype=torch.float32)
    keep = batched_nms(boxes, scores, classes, thr)     # batched: her sınıf kendi içinde
    return [dets[i] for i in keep.tolist()]


def phrase_to_class(phrase, names=NAMES):
    """Grounding DINO'nun döndürdüğü kelime grubunu sınıf numarasına çevirir. Bulamazsa None."""
    p = phrase.strip().lower()
    if not p:
        return None
    if p in names:
        return names.index(p)
    # "cat dog" gibi birleşik çıktı: içinde geçen en uzun sınıf adı
    inside = [i for i, n in enumerate(names) if n in p]
    if inside:
        return max(inside, key=lambda i: len(names[i]))
    # "potted" gibi yarım çıktı: onu içeren ilk sınıf adı
    for i, n in enumerate(names):
        if p in n:
            return i
    return None


assert phrase_to_class("potted plant") == 15 and phrase_to_class("tv") == 19 and phrase_to_class("dining") == 10
assert phrase_to_class("motorcycle") == 13 and phrase_to_class("") is None


def _rounded(dets):
    """Dosya küçük olsun diye skor 4, koordinat 1 basamağa yuvarlanır."""
    return [(c, round(s, 4), [round(v, 1) for v in b]) for c, s, b in dets]


def load_gdino(names=NAMES, low=LOW["gdino"]):
    """Grounding DINO'yu yükler, tek görüntüde tahmin yapan fonksiyonu döndürür."""
    import torch
    from PIL import Image
    from transformers import AutoProcessor, AutoModelForZeroShotObjectDetection
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    model_id = "IDEA-Research/grounding-dino-tiny"
    proc = AutoProcessor.from_pretrained(model_id)
    model = AutoModelForZeroShotObjectDetection.from_pretrained(model_id).to(dev).eval()
    text = ". ".join(names) + "."        # "airplane. bicycle. ... tv monitor."

    def predict(r):
        img = Image.open(r["path"]).convert("RGB")
        inputs = proc(images=img, text=text, return_tensors="pt").to(dev)
        with torch.no_grad():
            outputs = model(**inputs)
        kw = dict(text_threshold=0.25, target_sizes=[img.size[::-1]])
        try:
            res = proc.post_process_grounded_object_detection(outputs, inputs.input_ids, threshold=low, **kw)[0]
        except TypeError:   # eski transformers sürümlerinde parametrenin adı farklı
            res = proc.post_process_grounded_object_detection(outputs, inputs.input_ids, box_threshold=low, **kw)[0]
        labels = res["text_labels"] if "text_labels" in res else res["labels"]
        dets = []
        for box, score, label in zip(res["boxes"].tolist(), res["scores"].tolist(), labels):
            c = phrase_to_class(label, names)
            if c is not None:
                dets.append((c, float(score), clip_box(box, r)))
        return _rounded(nms(dets))

    return predict


def load_owlv2(names=NAMES, low=LOW["owlv2"]):
    """OWLv2'yi yükler, tek görüntüde tahmin yapan fonksiyonu döndürür."""
    import torch
    from PIL import Image
    from transformers import Owlv2Processor, Owlv2ForObjectDetection
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    model_id = "google/owlv2-base-patch16-ensemble"
    proc = Owlv2Processor.from_pretrained(model_id)
    model = Owlv2ForObjectDetection.from_pretrained(model_id).to(dev).eval()
    queries = [f"a photo of a {n}" for n in names]

    def predict(r):
        img = Image.open(r["path"]).convert("RGB")
        inputs = proc(text=[queries], images=img, return_tensors="pt").to(dev)
        with torch.no_grad():
            outputs = model(**inputs)
        # OWLv2 görüntüyü kareye tamamlıyor, bu yüzden kutular uzun kenara göre ölçeklenir
        side = max(img.size)
        sizes = torch.tensor([[side, side]], device=dev)
        try:
            res = proc.image_processor.post_process_object_detection(outputs=outputs, threshold=low, target_sizes=sizes)[0]
        except AttributeError:   # yeni transformers sürümlerinde fonksiyon taşındı
            res = proc.post_process_grounded_object_detection(outputs=outputs, threshold=low, target_sizes=sizes)[0]
        dets = []
        for box, score, label in zip(res["boxes"].tolist(), res["scores"].tolist(), res["labels"].tolist()):
            dets.append((int(label), float(score), clip_box(box, r)))
        return _rounded(nms(dets))

    return predict


LOADERS = {"gdino": load_gdino, "owlv2": load_owlv2}


def run_model(predict, recs, desc=""):
    """Tahmin fonksiyonunu bütün görüntülerde çalıştırır. Döner: (tahminler, görüntü başına ms)."""
    from tqdm.auto import tqdm
    out = {}
    t0 = time.time()
    for r in tqdm(recs, desc=desc):
        out[r["id"]] = predict(r)
    ms = (time.time() - t0) / max(len(recs), 1) * 1000
    return out, ms


def save_preds(preds, path):
    Path(path).write_text(json.dumps(preds))


def load_preds(path):
    data = json.loads(Path(path).read_text())
    return {k: [tuple(d) for d in v] for k, v in data.items()}


def consensus(A, B, ta, tb, thr=0.5):
    """Ortak tespit: iki modelin de aynı sınıfta IoU ≥ thr ile bulduğu kutular.
    Kutu ve skor, iki modelin kutusunun ortalamasıdır."""
    out = {}
    for rid in set(A) | set(B):
        a = [d for d in A.get(rid, []) if d[1] >= ta]
        b = [d for d in B.get(rid, []) if d[1] >= tb]
        keep = []
        used = set()                    # B'nin her kutusu bir kez eşleşebilir
        for c, s, box in sorted(a, key=lambda d: -d[1]):
            cand = [(j, d) for j, d in enumerate(b) if d[0] == c and j not in used]
            if not cand:
                continue
            overlaps = iou(box, [d[2] for _, d in cand])
            k = int(overlaps.argmax())
            if overlaps[k] >= thr:
                j, d = cand[k]
                used.add(j)
                mean_box = list((np.array(box) + np.array(d[2])) / 2)
                keep.append((c, (s + d[1]) / 2, mean_box))
        out[rid] = keep
    return out


def found_and_fp(ev, thr):
    """Eşik üstünde doğru bulunan gerçek nesneler (küme olarak) ve yanlış kutu sayısı."""
    found = set()
    fp = 0
    for e in ev.values():
        for score, flag, key in e["matched"]:
            if score < thr:
                continue
            if flag == 1:
                found.add(key)
            elif flag == 0:
                fp += 1
    return found, fp


def consensus_report(EV_a, EV_b, EV_c, ta, tb):
    """Ortak tespit kaç yanlışı eledi, kaç doğruyu korudu?"""
    found_a, fp_a = found_and_fp(EV_a, ta)
    found_b, fp_b = found_and_fp(EV_b, tb)
    found_c, fp_c = found_and_fp(EV_c, 0)
    return {"gdino_yanlis": fp_a, "owlv2_yanlis": fp_b, "ortak_yanlis": fp_c,
            "elenen_yanlis_orani_gdinoya_gore": round(1 - fp_c / max(fp_a, 1), 3),
            "elenen_yanlis_orani_owlv2ye_gore": round(1 - fp_c / max(fp_b, 1), 3),
            "korunan_dogru_orani": round(len(found_c) / max(len(found_a | found_b), 1), 3)}


def gt_labels(recs):
    """Gerçek (elle) etiketler. "difficult" nesneler eğitimde kullanılmaz, Ultralytics'in VOC dönüşümü de böyle yapıyor."""
    return {r["id"]: [(o["c"], o["b"]) for o in r["objs"] if not o["d"]] for r in recs}


def label_quality(labels, recs):
    """Bir etiket setinin gerçek etiketlere göre precision, recall ve F1'i."""
    preds = {}
    for r in recs:
        preds[r["id"]] = [(c, 1.0, b) for c, b in labels.get(r["id"], [])]
    p, r, f = prf(evaluate(preds, recs), 0)
    return {"precision": round(p, 3), "recall": round(r, 3), "f1": round(f, 3)}


def write_yolo_dataset(name, train_recs, train_labels):
    """YOLO'nun okuduğu klasör yapısını kurar.
    Eğitim etiketleri deneye göre değişir; doğrulama ve test her zaman gerçek etikettir.
    Görüntüler kopyalanmaz, hard link ile bağlanır (diskte yer kaplamaz)."""
    root = YOLO_DIR / name
    if root.exists():
        shutil.rmtree(root)
    parts = [("train", train_recs, train_labels),
             ("val", val, gt_labels(val)),
             ("test", test, gt_labels(test))]
    for split, recs, labels in parts:
        (root / "images" / split).mkdir(parents=True, exist_ok=True)
        (root / "labels" / split).mkdir(parents=True, exist_ok=True)
        for r in recs:
            img = root / "images" / split / f"{r['id']}.jpg"
            try:
                os.link(r["path"], img)
            except OSError:
                shutil.copy(r["path"], img)
            # YOLO biçimi: sınıf x_merkez y_merkez genişlik yükseklik (0-1 arası)
            w, h = r["w"], r["h"]
            lines = []
            for c, b in labels.get(r["id"], []):
                xc = (b[0] + b[2]) / 2 / w
                yc = (b[1] + b[3]) / 2 / h
                bw = (b[2] - b[0]) / w
                bh = (b[3] - b[1]) / h
                lines.append(f"{c} {xc:.6f} {yc:.6f} {bw:.6f} {bh:.6f}")
            (root / "labels" / split / f"{r['id']}.txt").write_text("\n".join(lines))
    yaml = root / "data.yaml"
    names = "".join(f"  {i}: {n}\n" for i, n in enumerate(CLASSES))
    yaml.write_text(f"path: {root}\ntrain: images/train\nval: images/val\ntest: images/test\nnames:\n{names}")
    return yaml

# %% [markdown]
# ### Hedef model: YOLO11n eğitimi
# Bütün deneylerde model ve ayarlar aynıdır; değişen tek şey eğitim etiketleridir.
# Aşağıdaki ayarların hepsi Ultralytics'in varsayılan değerleridir; neden seçildiklerini görmek için açıkça yazıldı.

# %%
def show_model_details(model):
    """Modelin içinden okunan bilgiler: katman, filtre, aktivasyon, parametre sayısı."""
    import torch.nn as nn
    net = model.model
    convs = [m for m in net.modules() if isinstance(m, nn.Conv2d)]
    acts = sorted({type(m).__name__ for m in net.modules() if isinstance(m, (nn.SiLU, nn.ReLU, nn.LeakyReLU, nn.Sigmoid))})
    params = sum(p.numel() for p in net.parameters())
    print(f"YOLO11n: {len(convs)} evrişim katmanı, {sum(m.out_channels for m in convs)} filtre, "
          f"{params / 1e6:.1f} M parametre, aktivasyon: {', '.join(acts)}")


def train_and_test(name, yaml, extra=None, seed=SEED):
    """YOLO11n'i eğitir, son epoch ağırlıklarıyla (last.pt) test kümesinde ölçer, sonucu json'a yazar."""
    from ultralytics import YOLO

    # COCO'da önceden eğitilmiş ağırlıklarla başlıyoruz (transfer öğrenme): 50 epoch'ta
    # sıfırdan eğitim yakınsamaz, hazır ağırlıklar hem hızlı hem kararlı öğrenir.
    model = YOLO(YOLO_WEIGHTS)
    show_model_details(model)
    # Aktivasyon: her evrişim bloğu Conv2d -> BatchNorm -> SiLU. SiLU(x) = x * sigmoid(x).
    #   ReLU gibi negatifte sıfıra kesmediği için "ölü nöron" sorunu yok, eğrisi yumuşak.
    #   Çıkışta sınıf skorları sigmoid ile 0-1 arasına alınır. Bunlar mimarinin parçası,
    #   eğitim ayarıyla değişmiyor.

    model.train(
        data=str(yaml),
        epochs=EPOCHS,        # 50: 40. epoch'tan sonra doğrulama mAP'si artık değişmiyor; bir deney ~2 saat
        imgsz=640,            # YOLO'nun önceden eğitildiği boyut
        batch=32,             # T4'ün 16 GB belleğine rahat sığıyor
        seed=seed,
        deterministic=True,   # aynı tohum aynı sonucu versin

        # Optimizer: "auto" kuralı güncelleme sayısına bakar (epoch x görüntü / 64):
        #   10.000'den fazla  -> MuSGD, lr 0.01, momentum 0.9  (tam eğitim kümesi, ~12.300 güncelleme)
        #   10.000 veya az    -> AdamW, lr 0.002*5/(4+20) = 0.000417  (sadece_pN gibi küçük kümeler)
        #   Uzun eğitimde momentumlu SGD daha iyi genelleşir; az adımda AdamW daha hızlı öğrenir.
        #   Kural bütün deneylerde aynı olduğu için karşılaştırma adil.
        optimizer="auto",
        weight_decay=0.0005,  # ağırlıkları küçük tutar, aşırı öğrenmeyi (overfitting) azaltır
        warmup_epochs=3.0,    # ilk 3 epoch öğrenme oranı yavaşça artar; başta büyük adım ağırlıkları bozar
        lrf=0.01,             # öğrenme oranı doğrusal azalır, sonda başlangıcın %1'i olur
        cos_lr=False,
        nbs=64,               # 64 görüntüde bir güncelleme: batch 32 ile iki batch'in gradyanı toplanır

        # Kayıp (loss) üç parçanın ağırlıklı toplamı:
        #   box: CIoU kaybı. Kutunun yeri, boyutu ve en-boy oranı. Asıl iş bu, ağırlığı en büyük.
        #   cls: BCE (ikili çapraz entropi). Softmax yerine her sınıf ayrı ayrı "var / yok" diye
        #        sigmoid ile puanlanır; bir kutu birden çok sınıfa benzeyebilir.
        #   dfl: Distribution Focal Loss. Kutunun kenarlarını tek sayı yerine olasılık dağılımı
        #        olarak öğrenir; sınırı belirsiz nesnelerde kenarlar daha doğru çıkar.
        box=7.5,
        cls=0.5,
        dfl=1.5,

        # Veri artırma: model aynı görüntüyü her epoch farklı görür, ezberlemez.
        mosaic=1.0,           # 4 görüntüyü tek görüntüde birleştirir: küçük nesne ve kalabalık sahne
        close_mosaic=10,      # son 10 epoch mosaic kapalı: model gerçek görüntülere alışarak biter
        fliplr=0.5,           # yarı olasılıkla yatay çevirme
        scale=0.5,            # ±%50 büyütme/küçültme
        hsv_h=0.015, hsv_s=0.7, hsv_v=0.4,   # renk, doygunluk, parlaklık oynaması

        amp=True,             # karışık hassasiyet (FP16): T4'te daha hızlı, doğruluk pratikte aynı
        workers=4,
        device=0,
        project=str((OUT / "runs").resolve()),   # tam yol: göreli yol runs/detect altına taşınıyor
        name=name,
        exist_ok=True,
        plots=True,
    )

    # Test için best.pt yerine last.pt: best.pt doğrulama kümesine (elle etiket) göre seçilir,
    # otomatik etiket deneylerine gizlice elle etiket karışırdı. Son epoch herkes için aynı kural.
    last = Path(model.trainer.save_dir) / "weights" / "last.pt"   # Ultralytics'in gerçekten kaydettiği yer
    m = YOLO(str(last)).val(data=str(yaml), split="test", batch=32, project=str(OUT / "runs"),
                            name=name + "_test", exist_ok=True)
    class_ap = {}
    for i, ap in zip(m.box.ap_class_index, m.box.ap50):
        class_ap[CLASSES[i]] = round(float(ap), 4)
    result = {"deney": name,
              "test_mAP50": round(float(m.box.map50), 4),
              "test_mAP50_95": round(float(m.box.map), 4),
              "sinif_AP50": class_ap,
              "hiz_ms": m.speed,
              **(extra or {})}
    (OUT / f"sonuc_{name}.json").write_text(json.dumps(result, indent=1))
    print(f"{name}: test mAP@0.5 = {result['test_mAP50']:.3f}, mAP@0.5:0.95 = {result['test_mAP50_95']:.3f}")
    return result
