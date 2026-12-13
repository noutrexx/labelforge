# %% [markdown]
# ---
# ## Ortak kod
# Bu bölüm üç defterde de aynıdır. Kümelerin her defterde birebir aynı çıkması için **değiştirme**.

# %%
import subprocess, sys
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "ultralytics"], check=False)

import os, json, random, hashlib, zipfile, shutil, time, urllib.request
import xml.etree.ElementTree as ET
from pathlib import Path
from collections import Counter
import numpy as np

SEED, VAL_N = 42, 800
ON_KAGGLE = Path("/kaggle/working").exists()
WORK = Path("/kaggle/working") if ON_KAGGLE else Path("work")
RAW = Path("/tmp/voc") if ON_KAGGLE else WORK / "raw"       # ham veri: çıktıya kaydedilmez
YOLO_DIR = Path("/tmp/yolo") if ON_KAGGLE else WORK / "yolo"
INPUT = Path("/kaggle/input")
OUT = WORK / "out"
OUT.mkdir(parents=True, exist_ok=True)

CLASSES = ["aeroplane", "bicycle", "bird", "boat", "bottle", "bus", "car", "cat", "chair", "cow",
           "diningtable", "dog", "horse", "motorbike", "person", "pottedplant", "sheep", "sofa",
           "train", "tvmonitor"]
# Büyük modellere verilecek doğal adlar (sıra CLASSES ile aynı)
NAMES = ["airplane", "bicycle", "bird", "boat", "bottle", "bus", "car", "cat", "chair", "cow",
         "dining table", "dog", "horse", "motorcycle", "person", "potted plant", "sheep", "sofa",
         "train", "tv monitor"]
assert len(CLASSES) == len(NAMES) == 20
# Büyük modellerin kutuları bu düşük eşiklerle kaydedilir; asıl eşik sonradan doğrulama kümesinde seçilir.
LOW = {"gdino": 0.15, "owlv2": 0.05}


def find_input(name, include_out=True):
    """Dosyayı önce bu oturumun çıktısında, sonra eklenen girdilerde (Add Input) arar."""
    bases = ([OUT] if include_out else []) + [INPUT]
    for base in bases:
        if base.exists():
            hits = sorted(base.rglob(name))
            if hits:
                return hits[0]
    return None

# %% [markdown]
# ### Ölçüm fonksiyonları
# AP hesabı VOC usulü: IoU ≥ 0,5, "difficult" nesneler ne doğru ne yanlış sayılır. Altta küçük bir test var: hata varsa defter burada durur.

# %%
def iou(b, B):
    """b: [x1,y1,x2,y2], B: (n,4). b ile B'deki her kutunun IoU'su."""
    B = np.asarray(B, dtype=float).reshape(-1, 4)
    ix1, iy1 = np.maximum(b[0], B[:, 0]), np.maximum(b[1], B[:, 1])
    ix2, iy2 = np.minimum(b[2], B[:, 2]), np.minimum(b[3], B[:, 3])
    inter = np.clip(ix2 - ix1, 0, None) * np.clip(iy2 - iy1, 0, None)
    area = (b[2] - b[0]) * (b[3] - b[1])
    areas = (B[:, 2] - B[:, 0]) * (B[:, 3] - B[:, 1])
    return inter / (area + areas - inter + 1e-9)


def match_class(preds, recs, c, iou_thr=0.5):
    """Bir sınıf için tahminleri gerçek kutularla eşleştirir.
    preds: {img_id: [(c, score, box), ...]}. Döner: [(score, flag, gt_key)] ve npos.
    flag 1 = doğru, 0 = yanlış, -1 = difficult (yok sayılır)."""
    gts, npos = {}, 0
    for r in recs:
        objs = [o for o in r["objs"] if o["c"] == c]
        if objs:
            gts[r["id"]] = (np.array([o["b"] for o in objs], float),
                            np.array([o["d"] for o in objs], bool),
                            np.zeros(len(objs), bool))
            npos += sum(1 for o in objs if not o["d"])
    ids = {r["id"] for r in recs}
    dets = [(s, rid, b) for rid, ds in preds.items() if rid in ids for (cc, s, b) in ds if cc == c]
    dets.sort(key=lambda d: -d[0])
    out = []
    for s, rid, b in dets:
        if rid not in gts:
            out.append((s, 0, None)); continue
        boxes, diff, used = gts[rid]
        ov = iou(b, boxes)
        j = int(ov.argmax())
        if ov[j] >= iou_thr:
            if diff[j]:
                out.append((s, -1, None))
            elif not used[j]:
                used[j] = True; out.append((s, 1, (rid, c, j)))
            else:
                out.append((s, 0, None))
        else:
            out.append((s, 0, None))
    return out, npos


def voc_ap(matched, npos):
    """Tüm noktalı (VOC2010+) AP."""
    m = [f for _, f, _ in matched if f != -1]
    if npos == 0:
        return float("nan")
    if not m:
        return 0.0
    tp = np.cumsum(np.array(m) == 1); fp = np.cumsum(np.array(m) == 0)
    rec = tp / npos; prec = tp / np.maximum(tp + fp, 1e-9)
    mrec = np.concatenate([[0], rec, [1]]); mpre = np.concatenate([[0], prec, [0]])
    for i in range(len(mpre) - 2, -1, -1):
        mpre[i] = max(mpre[i], mpre[i + 1])
    idx = np.where(mrec[1:] != mrec[:-1])[0]
    return float(np.sum((mrec[idx + 1] - mrec[idx]) * mpre[idx + 1]))


def counts_at(matched, thr):
    """Eşik üstündeki tahminler için (doğru, yanlış). Eşleştirme skor sırasıyla yapıldığı için sonradan kesmek doğrudur."""
    tp = sum(1 for s, f, _ in matched if s >= thr and f == 1)
    fp = sum(1 for s, f, _ in matched if s >= thr and f == 0)
    return tp, fp


def evaluate(preds, recs):
    res = {}
    for c in range(len(CLASSES)):
        m, npos = match_class(preds, recs, c)
        res[c] = {"ap": voc_ap(m, npos), "matched": m, "npos": npos}
    return res


def mean_ap(ev):
    return float(np.nanmean([e["ap"] for e in ev.values()]))


def prf(ev, thr=0.0):
    """Tüm sınıflar birlikte precision / recall / F1."""
    TP = FP = NP = 0
    for c, e in ev.items():
        tp, fp = counts_at(e["matched"], thr); TP += tp; FP += fp; NP += e["npos"]
    p = TP / max(TP + FP, 1); r = TP / max(NP, 1)
    return p, r, 2 * p * r / max(p + r, 1e-9)


def best_threshold(ev, grid=np.round(np.arange(0.05, 0.96, 0.05), 2)):
    """Tüm sınıflar birlikte F1'i en yüksek yapan eşik."""
    f1 = [prf(ev, t)[2] for t in grid]
    return float(grid[int(np.argmax(f1))])


def self_test():
    recs = [{"id": "a", "objs": [{"c": 0, "b": [0, 0, 10, 10], "d": 0}, {"c": 0, "b": [20, 20, 30, 30], "d": 1}]},
            {"id": "b", "objs": [{"c": 1, "b": [0, 0, 10, 10], "d": 0}]}]
    gt_preds = {r["id"]: [(o["c"], 1.0, o["b"]) for o in r["objs"] if not o["d"]] for r in recs}
    ev = evaluate(gt_preds, recs)
    assert ev[0]["ap"] == 1.0 and ev[1]["ap"] == 1.0, ev           # gerçek etiket = AP 1
    p = {"a": [(0, 0.9, [0, 0, 10, 10]), (0, 0.8, [20, 20, 30, 30]), (0, 0.7, [0, 0, 10, 10])]}
    m, npos = match_class(p, recs, 0)
    assert [f for _, f, _ in m] == [1, -1, 0] and npos == 1, m      # difficult yok sayılır, ikinci kutu yanlış
    p = {"a": [(0, 0.9, [50, 50, 60, 60]), (0, 0.8, [0, 0, 10, 10])]}
    assert abs(voc_ap(*match_class(p, recs, 0)) - 0.5) < 1e-9        # önce yanlış sonra doğru = AP 0,5
    assert abs(iou([0, 0, 10, 10], [[5, 0, 15, 10]])[0] - 1 / 3) < 1e-9
    print("Ölçüm fonksiyonları testi geçti.")

self_test()

# %% [markdown]
# ### Veriyi indir ve oku
# İlk çalıştırmada ~3,6 GB indirilir (5–10 dk).

# %%
URL = "https://github.com/ultralytics/assets/releases/download/v0.0.0/"
ZIPS = ["VOCtrainval_06-Nov-2007.zip", "VOCtest_06-Nov-2007.zip", "VOCtrainval_11-May-2012.zip"]


def download_voc():
    RAW.mkdir(parents=True, exist_ok=True)
    for z in ZIPS:
        done = RAW / (z + ".done")
        if done.exists():
            continue
        dst = RAW / z
        print("indiriliyor:", z); urllib.request.urlretrieve(URL + z, dst)
        with zipfile.ZipFile(dst) as f:
            f.extractall(RAW)
        dst.unlink(); done.touch()


def find_year(year, split):
    """İçinde istenen bölüm listesi olan VOC klasörünü bulur (zip'ler farklı klasörlere açılabilir)."""
    for p in RAW.rglob("Annotations"):
        d = p.parent
        if d.name == year and (d / "ImageSets" / "Main" / f"{split}.txt").exists():
            return d
    raise FileNotFoundError(f"{year} {split} bulunamadı, {RAW} klasörünü kontrol et")


def parse(year_dir, split):
    ids = (year_dir / "ImageSets" / "Main" / f"{split}.txt").read_text().split()
    recs = []
    for i in ids:
        root = ET.parse(year_dir / "Annotations" / f"{i}.xml").getroot()
        w = int(float(root.find("size/width").text)); h = int(float(root.find("size/height").text))
        objs = []
        for o in root.findall("object"):
            name = o.find("name").text.strip()
            if name not in CLASSES:
                continue
            bb = o.find("bndbox")
            x1, y1, x2, y2 = (float(bb.find(k).text) for k in ("xmin", "ymin", "xmax", "ymax"))
            d = o.find("difficult")
            objs.append({"c": CLASSES.index(name), "b": [x1 - 1, y1 - 1, x2, y2],   # VOC 1'den başlar
                         "d": int(d.text) if d is not None and d.text else 0})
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

test_hashes = {md5(r["path"]) for r in test}
dups = [r["id"] for r in pool if md5(r["path"]) in test_hashes]
print("Test kümesinde de bulunan eğitim görüntüsü sayısı:", len(dups))
pool = [r for r in pool if r["id"] not in set(dups)]

rng = random.Random(SEED)
ids = sorted(r["id"] for r in pool)
rng.shuffle(ids)
val_ids, train_ids = ids[:VAL_N], ids[VAL_N:]
by_id = {r["id"]: r for r in pool}


def class_image_counts(id_list):
    cnt = Counter()
    for i in id_list:
        cnt.update({o["c"] for o in by_id[i]["objs"] if not o["d"]})
    return cnt


for extra in range(50):
    order = train_ids[:]
    random.Random(SEED + 1000 + extra).shuffle(order)
    n5, n10, n25 = (round(len(order) * p) for p in (0.05, 0.10, 0.25))
    if min(class_image_counts(order[:n5]).get(c, 0) for c in range(20)) >= 20:
        break
else:
    raise RuntimeError("Sınıf dengesi sağlanamadı")
manual = {"p5": order[:n5], "p10": order[:n10], "p25": order[:n25]}

splits = {"seed": SEED, "manual_seed": SEED + 1000 + extra, "removed_duplicates": dups,
          "val": val_ids, "train": train_ids, "test": [r["id"] for r in test], **manual}
prev = find_input("splits.json", include_out=False)
if prev:   # başka bir defterin çıktısı eklendiyse kümeler aynı mı?
    old = json.loads(prev.read_text())
    assert all(old[k] == splits[k] for k in ("val", "train", "test", "p5", "p10", "p25")), "Kümeler önceki defterle aynı değil!"
    print("Kümeler önceki defterle birebir aynı.")
(OUT / "splits.json").write_text(json.dumps(splits))
print({k: len(v) for k, v in splits.items() if isinstance(v, list)})

val = [by_id[i] for i in val_ids]
train = [by_id[i] for i in train_ids]

# %% [markdown]
# ### Model ve etiket yardımcıları

# %%
def clip_box(b, r):
    return [max(0.0, b[0]), max(0.0, b[1]), min(float(r["w"]), b[2]), min(float(r["h"]), b[3])]


def nms(dets, thr=0.5):
    """Aynı sınıfta üst üste binen kutulardan skoru düşük olanları siler."""
    import torch
    from torchvision.ops import batched_nms
    if not dets:
        return dets
    keep = batched_nms(torch.tensor([d[2] for d in dets], dtype=torch.float32),
                       torch.tensor([d[1] for d in dets], dtype=torch.float32),
                       torch.tensor([d[0] for d in dets]), thr)
    return [dets[i] for i in keep.tolist()]


def phrase_to_class(phrase, names=NAMES):
    """Grounding DINO'nun döndürdüğü kelime grubunu sınıf numarasına çevirir."""
    p = phrase.strip().lower()
    if not p:
        return None
    if p in names:
        return names.index(p)
    inside = [i for i, n in enumerate(names) if n in p]          # "cat dog" gibi birleşik çıktılar
    if inside:
        return max(inside, key=lambda i: len(names[i]))
    partial = [i for i, n in enumerate(names) if p in n]         # "potted" -> potted plant
    return partial[0] if partial else None

assert phrase_to_class("potted plant") == 15 and phrase_to_class("tv") == 19 and phrase_to_class("dining") == 10
assert phrase_to_class("motorcycle") == 13 and phrase_to_class("") is None


def _rounded(dets):
    return [(c, round(s, 4), [round(v, 1) for v in b]) for c, s, b in dets]


def load_gdino(names=NAMES, low=LOW["gdino"]):
    """Grounding DINO'yu yükler, tek görüntü için tahmin fonksiyonu döndürür."""
    import torch
    from PIL import Image
    from transformers import AutoProcessor, AutoModelForZeroShotObjectDetection
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    mid = "IDEA-Research/grounding-dino-tiny"
    proc = AutoProcessor.from_pretrained(mid)
    model = AutoModelForZeroShotObjectDetection.from_pretrained(mid).to(dev).eval()
    text = ". ".join(names) + "."

    def predict(r):
        img = Image.open(r["path"]).convert("RGB")
        inp = proc(images=img, text=text, return_tensors="pt").to(dev)
        with torch.no_grad():
            o = model(**inp)
        kw = dict(text_threshold=0.25, target_sizes=[img.size[::-1]])
        try:
            res = proc.post_process_grounded_object_detection(o, inp.input_ids, threshold=low, **kw)[0]
        except TypeError:   # eski transformers sürümleri
            res = proc.post_process_grounded_object_detection(o, inp.input_ids, box_threshold=low, **kw)[0]
        labels = res["text_labels"] if "text_labels" in res else res["labels"]
        dets = []
        for b, s, l in zip(res["boxes"].tolist(), res["scores"].tolist(), labels):
            c = phrase_to_class(l, names)
            if c is not None:
                dets.append((c, float(s), clip_box(b, r)))
        return _rounded(nms(dets))
    return predict


def load_owlv2(names=NAMES, low=LOW["owlv2"]):
    """OWLv2'yi yükler, tek görüntü için tahmin fonksiyonu döndürür."""
    import torch
    from PIL import Image
    from transformers import Owlv2Processor, Owlv2ForObjectDetection
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    mid = "google/owlv2-base-patch16-ensemble"
    proc = Owlv2Processor.from_pretrained(mid)
    model = Owlv2ForObjectDetection.from_pretrained(mid).to(dev).eval()
    queries = [f"a photo of a {n}" for n in names]

    def predict(r):
        img = Image.open(r["path"]).convert("RGB")
        inp = proc(text=[queries], images=img, return_tensors="pt").to(dev)
        with torch.no_grad():
            o = model(**inp)
        s = max(img.size)   # OWLv2 görüntüyü kareye tamamlar: kutular kare boyuta göre ölçeklenir
        ts = torch.tensor([[s, s]], device=dev)
        try:
            res = proc.image_processor.post_process_object_detection(outputs=o, threshold=low, target_sizes=ts)[0]
        except AttributeError:   # yeni transformers sürümleri
            res = proc.post_process_grounded_object_detection(outputs=o, threshold=low, target_sizes=ts)[0]
        dets = [(int(l), float(sc), clip_box(b, r))
                for b, sc, l in zip(res["boxes"].tolist(), res["scores"].tolist(), res["labels"].tolist())]
        return _rounded(nms(dets))
    return predict


LOADERS = {"gdino": load_gdino, "owlv2": load_owlv2}


def run_model(predict, recs, desc=""):
    """Tahmin fonksiyonunu görüntülerde çalıştırır. Döner: (tahminler, görüntü başına ms)."""
    from tqdm.auto import tqdm
    out, t0 = {}, time.time()
    for r in tqdm(recs, desc=desc):
        out[r["id"]] = predict(r)
    return out, (time.time() - t0) / max(len(recs), 1) * 1000


def save_preds(preds, path):
    Path(path).write_text(json.dumps(preds))


def load_preds(path):
    return {k: [tuple(d) for d in v] for k, v in json.loads(Path(path).read_text()).items()}


def consensus(A, B, ta, tb, thr=0.5):
    """İki modelin de aynı sınıfta IoU ≥ thr ile bulduğu kutular (kutu ve skor = ikisinin ortalaması)."""
    out = {}
    for rid in set(A) | set(B):
        a = [d for d in A.get(rid, []) if d[1] >= ta]
        b = [d for d in B.get(rid, []) if d[1] >= tb]
        keep, used = [], set()
        for c, s, box in sorted(a, key=lambda d: -d[1]):
            cand = [(j, d) for j, d in enumerate(b) if d[0] == c and j not in used]
            if not cand:
                continue
            ov = iou(box, [d[2] for _, d in cand])
            k = int(ov.argmax())
            if ov[k] >= thr:
                j, d = cand[k]; used.add(j)
                keep.append((c, (s + d[1]) / 2, list((np.array(box) + np.array(d[2])) / 2)))
        out[rid] = keep
    return out


def found_and_fp(ev, thr):
    """Eşik üstünde doğru bulunan gerçek nesneler (küme) ve yanlış kutu sayısı."""
    found, fp = set(), 0
    for e in ev.values():
        for s, f, key in e["matched"]:
            if s >= thr:
                if f == 1: found.add(key)
                elif f == 0: fp += 1
    return found, fp


def consensus_report(EV_a, EV_b, EV_c, ta, tb):
    """Ortak tespit: elenen yanlış ve korunan doğru etiket oranları."""
    fa, fpa = found_and_fp(EV_a, ta)
    fb, fpb = found_and_fp(EV_b, tb)
    fc, fpc = found_and_fp(EV_c, 0)
    return {"gdino_yanlis": fpa, "owlv2_yanlis": fpb, "ortak_yanlis": fpc,
            "elenen_yanlis_orani_gdinoya_gore": round(1 - fpc / max(fpa, 1), 3),
            "elenen_yanlis_orani_owlv2ye_gore": round(1 - fpc / max(fpb, 1), 3),
            "korunan_dogru_orani": round(len(fc) / max(len(fa | fb), 1), 3)}


def gt_labels(recs):
    """Gerçek etiketler. YOLO eğitiminde "difficult" nesneler kullanılmaz (Ultralytics'in VOC dönüşümüyle aynı)."""
    return {r["id"]: [(o["c"], o["b"]) for o in r["objs"] if not o["d"]] for r in recs}


def label_quality(labels, recs):
    """Bir etiket setinin gerçek etiketlere göre precision / recall / F1'i."""
    ev = evaluate({i: [(c, 1.0, b) for c, b in labels.get(i, [])] for i in (r["id"] for r in recs)}, recs)
    p, r, f = prf(ev, 0)
    return {"precision": round(p, 3), "recall": round(r, 3), "f1": round(f, 3)}


def write_yolo_dataset(name, train_recs, train_labels):
    """Görüntüleri hard link ile (yer kaplamadan) bağlar, etiketleri YOLO biçiminde yazar."""
    root = YOLO_DIR / name
    if root.exists():
        shutil.rmtree(root)
    for split, recs, labels in [("train", train_recs, train_labels), ("val", val, gt_labels(val)), ("test", test, gt_labels(test))]:
        (root / "images" / split).mkdir(parents=True, exist_ok=True)
        (root / "labels" / split).mkdir(parents=True, exist_ok=True)
        for r in recs:
            img = root / "images" / split / f"{r['id']}.jpg"
            try:
                os.link(r["path"], img)
            except OSError:
                shutil.copy(r["path"], img)
            w, h = r["w"], r["h"]
            lines = [f"{c} {(b[0] + b[2]) / 2 / w:.6f} {(b[1] + b[3]) / 2 / h:.6f} {(b[2] - b[0]) / w:.6f} {(b[3] - b[1]) / h:.6f}"
                     for c, b in labels.get(r["id"], [])]
            (root / "labels" / split / f"{r['id']}.txt").write_text("\n".join(lines))
    yaml = root / "data.yaml"
    yaml.write_text(f"path: {root}\ntrain: images/train\nval: images/val\ntest: images/test\n"
                    "names:\n" + "".join(f"  {i}: {n}\n" for i, n in enumerate(CLASSES)))
    return yaml


def train_and_test(name, yaml, extra=None, seed=SEED):
    """YOLO'yu eğitir, son epoch ağırlıklarıyla (last.pt) test kümesinde değerlendirir, sonucu kaydeder."""
    from ultralytics import YOLO
    YOLO(YOLO_WEIGHTS).train(data=str(yaml), epochs=EPOCHS, imgsz=640, batch=32, seed=seed, deterministic=True,
                             workers=4, device=0, project=str(OUT / "runs"), name=name, exist_ok=True, plots=True)
    last = OUT / "runs" / name / "weights" / "last.pt"
    m = YOLO(str(last)).val(data=str(yaml), split="test", batch=32, project=str(OUT / "runs"),
                            name=name + "_test", exist_ok=True)
    result = {"deney": name, "test_mAP50": round(float(m.box.map50), 4), "test_mAP50_95": round(float(m.box.map), 4),
              "sinif_AP50": {CLASSES[i]: round(float(v), 4) for i, v in zip(m.box.ap_class_index, m.box.ap50)},
              "hiz_ms": m.speed, **(extra or {})}
    (OUT / f"sonuc_{name}.json").write_text(json.dumps(result, indent=1))
    print(f"{name}: test mAP@0.5 = {result['test_mAP50']:.3f}, mAP@0.5:0.95 = {result['test_mAP50_95']:.3f}")
    return result
