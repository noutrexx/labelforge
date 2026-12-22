# %% [markdown]
# ---
# ## Etiket setleri
# Eşikler 02 defterinin doğrulama kümesinde seçtiği değerlerdir; burada yeniden hesaplanıp karşılaştırılır.
#
# | Deney adı | Eğitim etiketleri |
# |---|---|
# | `ust_sinir` | %100 elle etiket |
# | `gdino`, `owlv2` | otomatik etiket, tek (global) eşik |
# | `gdino_sinif`, `owlv2_sinif` | otomatik etiket, sınıfa özel eşik |
# | `ortak` | iki modelin ortak bulduğu kutular |
# | `karisik_pN` | `AUTO_SOURCE` etiketleri + %N elle etiket (N = 5, 10, 25) |
# | `sadece_pN` | yalnızca %N elle etiketli görüntüler |
# | `eksik_N` | elle etiketlerin %N'i silinmiş |
# | `yanlis_N` | elle etiketlere, kutu sayısının %N'i kadar OWLv2 yanlış kutusu eklenmiş |
# | `belirsiz_pN` | `AUTO_SOURCE` etiketleri + OWLv2'nin eşiğe yakın skorlu kutusu en çok olan %N görüntü elle |
# | `anlasmazlik_pN` | `AUTO_SOURCE` etiketleri + iki modelin en çok anlaşamadığı %N görüntü elle |
# | `<ad>_sK` | `<ad>` ile aynı etiketler, eğitim tohumu SEED + K (tekrar deneyi) |

# %%
GRID = np.round(np.arange(0.05, 0.96, 0.05), 2)


def class_thresholds(ev, grid=GRID):
    """Her sınıf için F1'i en yüksek yapan eşik (doğrulama kümesinde)."""
    out = {}
    for c, e in ev.items():
        f1 = []
        for t in grid:
            tp, fp = counts_at(e["matched"], t)
            p = tp / max(tp + fp, 1)
            r = tp / max(e["npos"], 1)
            f1.append(2 * p * r / max(p + r, 1e-9))
        out[c] = float(grid[int(np.argmax(f1))])
    return out


L = {}    # etiketleyici modelin tahminleri
EV = {}   # bu tahminlerin doğrulama kümesindeki ölçümü
for n in ("gdino", "owlv2"):
    f = find_input(f"etiket_{n}.json")
    if f:
        L[n] = load_preds(f)
        EV[n] = evaluate(L[n], val)
print("Bulunan etiket dosyaları:", list(L) or "yok (02 defterinin çıktısını Add Input ile ekle)")
thr = {n: best_threshold(EV[n]) for n in L}
prev_thr = find_input("esikler.json")
if prev_thr:
    old = json.loads(prev_thr.read_text())
    assert old == {n: thr[n] for n in old}, "Eşikler 02 ile aynı değil"
class_thr = {n: class_thresholds(EV[n]) for n in L}
print("Eşikler:", thr)
for n in class_thr:
    print(n, "sınıf eşikleri:", {CLASSES[c]: t for c, t in class_thr[n].items()})


def auto_labels(src, per_class=False):
    """Otomatik etiketler: skoru eşiğin üstündeki kutular. src: "gdino", "owlv2" veya "ortak"."""
    if src == "ortak":
        C = consensus(L["gdino"], L["owlv2"], thr["gdino"], thr["owlv2"])
        return {i: [(c, b) for c, s, b in C.get(i, [])] for i in train_ids}
    # 1) FİLTRELEME
    # Etiketleyici model her kutuya bir güven skoru (0-1) veriyor.
    # Skoru eşiğin üstündeki kutuyu etiket olarak alıyoruz, altındakini atıyoruz.
    # Eşik doğrulama kümesinde F1'i en yüksek yapan değer: OWLv2 0,20, Grounding DINO 0,45.
    labels = {}
    for i in train_ids:                          # her eğitim görüntüsü
        kept = []
        for c, s, b in L[src].get(i, []):        # c: sınıf, s: skor, b: kutu
            limit = class_thr[src][c] if per_class else thr[src]   # sınıfa özel ya da tek eşik
            if s >= limit:                       # eşiği geçen kutu kalır
                kept.append((c, b))
        labels[i] = kept
    return labels


def drop_boxes(labels, frac, seed=SEED):
    """Kutuların tam olarak %frac'ını rastgele siler (eksik etiket)."""
    keys = [(i, j) for i in sorted(labels) for j in range(len(labels[i]))]
    random.Random(seed).shuffle(keys)
    drop = set(keys[:round(frac * len(keys))])
    return {i: [x for j, x in enumerate(v) if (i, j) not in drop] for i, v in labels.items()}


def false_boxes(preds, recs):
    """Hiçbir gerçek nesneyle (aynı sınıf, IoU ≥ 0,5) eşleşmeyen tahminler, skora göre azalan sırada."""
    out = []
    for r in recs:
        for c, s, b in preds.get(r["id"], []):
            same = [o["b"] for o in r["objs"] if o["c"] == c]   # difficult da dahil: onların üstüne yanlış kutu koyma
            if not same or iou(b, same).max() < 0.5:
                out.append((s, r["id"], c, b))
    out.sort(key=lambda d: -d[0])
    return out


def add_false_boxes(labels, frac, pool):
    """Kutu sayısının %frac'ı kadar yanlış kutu ekler (yanlış etiket). En emin yanlışlar önce: gerçekçi hatalar."""
    n = round(frac * sum(len(v) for v in labels.values()))
    assert len(pool) >= n, f"Yanlış kutu havuzu yetmiyor: {len(pool)} < {n}"
    out = {i: list(v) for i, v in labels.items()}
    for _, i, c, b in pool[:n]:
        out[i].append((c, b))
    return out


def _check_noise():
    lab = {"a": [(0, [0, 0, 10, 10]), (1, [5, 5, 9, 9])], "b": [(0, [0, 0, 4, 4]), (2, [1, 1, 3, 3])]}
    d = drop_boxes(lab, 0.5)
    assert sum(map(len, d.values())) == 2 and set(d) == set(lab)
    recs = [{"id": "a", "objs": [{"c": 0, "b": [0, 0, 10, 10], "d": 0}]}]
    pool = false_boxes({"a": [(0, 0.9, [0, 0, 10, 10]), (0, 0.8, [50, 50, 60, 60]), (3, 0.7, [0, 0, 10, 10])]}, recs)
    assert [(s, c) for s, _, c, _ in pool] == [(0.8, 0), (0.7, 3)]
    added = add_false_boxes({"a": [(0, [0, 0, 10, 10])] * 4}, 0.5, pool)
    assert len(added["a"]) == 6
    ev = {0: {"matched": [(0.9, 1, None), (0.5, 0, None), (0.2, 1, None)], "npos": 2}}
    assert class_thresholds(ev, np.array([0.1, 0.6, 0.9]))[0] == 0.1


_check_noise()


def rank_by(scores, seed=SEED):
    """Puanı yüksek görüntü önce; eşit puanlılar sabit tohumlu rastgele sırada."""
    rng = random.Random(seed + 7)
    tie = {i: rng.random() for i in sorted(scores)}
    return sorted(scores, key=lambda i: (-scores[i], tie[i]))


assert rank_by({"a": 0, "b": 3, "c": 1})[:2] == ["b", "c"] and sorted(rank_by({"x": 1, "y": 1})) == ["x", "y"]


def selection_scores(kind):
    """Elle etiketlenecek görüntüyü seçmek için puan; yalnızca model tahminleri kullanılır, gerçek etiket kullanılmaz."""
    if kind == "belirsiz":      # OWLv2'nin karar eşiğine yakın skorlu kutuları: modelin kararsız kaldığı nesneler
        lo, hi = thr["owlv2"] / 2, thr["owlv2"] * 1.5
        return {i: sum(lo <= s < hi for _, s, _ in L["owlv2"].get(i, [])) for i in train_ids}
    # 2) AKILLI SEÇİM (anlaşmazlık)
    # Her görüntüde iki modelin kutularını sayıyoruz, ikisinin ortak bulduklarını çıkarıyoruz.
    # Geriye kalan = anlaşamadıkları kutu sayısı. Bu sayı en yüksek %10 görüntüyü insan etiketliyor.
    # Gerçek etiket hiç kullanılmıyor, yalnızca modellerin tahminleri.
    C = consensus(L["gdino"], L["owlv2"], thr["gdino"], thr["owlv2"])   # iki modelin ortak bulduğu kutular
    scores = {}
    for i in train_ids:
        n_gdino = sum(s >= thr["gdino"] for _, s, _ in L["gdino"].get(i, []))   # Grounding DINO'nun kutu sayısı
        n_owlv2 = sum(s >= thr["owlv2"] for _, s, _ in L["owlv2"].get(i, []))   # OWLv2'nin kutu sayısı
        scores[i] = n_gdino + n_owlv2 - 2 * len(C.get(i, []))   # ortaklar iki kez sayıldı, ikisini de çıkar
    return scores


def build(name):
    """Deney adına göre (eğitim görüntüleri, eğitim etiketleri, ek bilgi)."""
    kind, arg = name, ""
    if name[-1].isdigit():             # karisik_p10 -> kind "karisik", arg "p10"
        kind, _, arg = name.rpartition("_")
    if name == "ust_sinir":
        return train, gt_labels(train), {}
    if name in ("gdino", "owlv2", "ortak"):
        return train, auto_labels(name), {}
    if name in ("gdino_sinif", "owlv2_sinif"):
        src = name.split("_")[0]
        return train, auto_labels(src, per_class=True), {"sinif_esikleri": {CLASSES[c]: t for c, t in class_thr[src].items()}}
    if kind == "karisik":   # karisik_p10
        labels = auto_labels(AUTO_SOURCE)
        human = gt_labels([by_id[i] for i in manual[arg]])
        labels.update(human)   # elle etiketli görüntülerde gerçek etiket
        return train, labels, {"otomatik_kaynak": AUTO_SOURCE, "elle_kutu": sum(map(len, human.values()))}
    if kind in ("belirsiz", "anlasmazlik"):   # belirsiz_p10: rastgele yerine model seçiyor, bütçe aynı
        chosen = rank_by(selection_scores(kind))[:len(manual[arg])]
        human = gt_labels([by_id[i] for i in chosen])
        labels = auto_labels(AUTO_SOURCE)
        labels.update(human)
        covered = {c for v in human.values() for c, _ in v}
        return train, labels, {"otomatik_kaynak": AUTO_SOURCE, "secim": kind, "elle_goruntu": len(chosen),
                               "elle_kutu": sum(map(len, human.values())), "kapsanan_sinif": len(covered)}
    if kind == "sadece":    # sadece_p10
        recs = [by_id[i] for i in manual[arg]]
        return recs, gt_labels(recs), {}
    if kind == "eksik":     # eksik_25
        return train, drop_boxes(gt_labels(train), int(arg) / 100), {}
    if kind == "yanlis":    # yanlis_25
        pool = false_boxes(L["owlv2"], train)
        return train, add_false_boxes(gt_labels(train), int(arg) / 100, pool), {"yanlis_kaynak": "owlv2"}
    raise ValueError(f"Bilinmeyen deney: {name}")


def split_seed(name):
    """`owlv2_s1` → ("owlv2", SEED + 1): aynı etiketler, farklı eğitim tohumu. Veri bölmesi değişmez."""
    import re
    m = re.fullmatch(r"(.+)_s(\d+)", name)
    return (m[1], SEED + int(m[2])) if m else (name, SEED)


assert split_seed("karisik_p10_s2") == ("karisik_p10", SEED + 2) and split_seed("eksik_25") == ("eksik_25", SEED)


def run(experiments):
    for name in experiments:
        if find_input(f"sonuc_{name}.json"):
            print(name, "daha önce yapılmış, atlanıyor")
            continue
        base, seed = split_seed(name)
        recs, labels, info = build(base)
        extra = {"egitim_goruntu": len(recs), "egitim_kutu": sum(len(v) for v in labels.values()),
                 "etiket_kalitesi": label_quality(labels, recs), "esikler": thr, "egitim_tohumu": seed, **info}
        print(name, {k: v for k, v in extra.items() if k != "sinif_esikleri"})
        yaml = write_yolo_dataset(name, recs, labels)
        train_and_test(name, yaml, extra, seed=seed)
        shutil.rmtree(YOLO_DIR / name, ignore_errors=True)


def summary(csv_name, title):
    """Bu çalıştırmanın ve girdi olarak eklenen önceki çalıştırmaların bütün sonuçları."""
    import pandas as pd
    import matplotlib.pyplot as plt
    results = {}
    for base in [INPUT, OUT]:   # bu oturumunki en son okunur, aynı adlıları ezer
        if base.exists():
            for f in base.rglob("sonuc_*.json"):
                r = json.loads(f.read_text())
                results[r["deney"]] = r
    top = results.get("ust_sinir", {}).get("test_mAP50")
    rows = []
    for n in sorted(results):
        r = results[n]
        q = r.get("etiket_kalitesi", {})
        rows.append({"deney": n, "egitim_goruntu": r.get("egitim_goruntu"),
                     "etiket_precision": q.get("precision"), "etiket_recall": q.get("recall"),
                     "test_mAP50": r["test_mAP50"], "test_mAP50_95": r["test_mAP50_95"],
                     "ust_sinirin_yuzdesi": round(100 * r["test_mAP50"] / top, 1) if top else None})
    tablo = pd.DataFrame(rows)
    tablo.to_csv(OUT / csv_name, index=False)
    print(tablo.to_string())
    if len(tablo):
        fig, ax = plt.subplots(figsize=(max(9, len(tablo) * 1.2), 4))
        ax.bar(tablo.deney, tablo.test_mAP50, color="steelblue")
        if top:
            ax.axhline(top, color="gray", ls="--", label="üst sınır")
            ax.legend()
        for i, v in enumerate(tablo.test_mAP50):
            ax.text(i, v + 0.01, f"{v:.3f}", ha="center")
        ax.set_ylabel("test mAP@0.5")
        ax.set_ylim(0, 1)
        ax.set_title(title)
        plt.xticks(rotation=20)
        plt.tight_layout()
        plt.savefig(OUT / csv_name.replace(".csv", ".png"), dpi=120)
        plt.show()
    return tablo
