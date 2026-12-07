# %% [markdown]
# # 03 – Aşama 1 deneyleri
#
# Yol haritasındaki Adım 6. Her deney aynı YOLO nano modelini aynı ayarlarla eğitir; değişen tek şey eğitim etiketleridir.
#
# | Deney | Eğitim etiketleri | Soru |
# |---|---|---|
# | `ust_sinir` | %100 elle etiket | Üst sınır |
# | `gdino` | Grounding DINO, seçilen eşik | S1 |
# | `owlv2` | OWLv2, seçilen eşik | S1 |
# | `ortak` | İki modelin ortak bulduğu kutular | S3 |
# | `karisik_p10` | En iyi otomatik etiket + %10 elle etiket | S4 |
# | `sadece_p10` | Sadece %10 elle etiketli görüntüler | S4 (kontrol) |
#
# **Hazırlık:** Sağ panel → **Add Input → Your Work** → **02 defterinin** çıktısını ekle (etiket dosyaları için).
# `ust_sinir`'i 01'de çalıştırdıysan onun çıktısını da ekle: o deney atlanır.
#
# **Süre:** Her deney 2–3 saat. Bir çalıştırmada en fazla 3 deney sığar (Kaggle sınırı 12 saat).
# `EXPERIMENTS` listesini doldur, **Save Version → Save & Run All (Commit)** ile çalıştır.
# Sonraki çalıştırmada önceki çalıştırmanın çıktısını da girdi olarak ekle: biten deneyler atlanır ve hepsi aynı tabloda toplanır.

# %%
# ---------------- AYARLAR ----------------
EXPERIMENTS = ["karisik_p10", "sadece_p10"]   # ilk çalıştırma: ["gdino", "owlv2", "ortak"]
AUTO_SOURCE = "owlv2"   # karisik_p10 için doğrulama mAP'si en yüksek otomatik etiket (gdino 0.753, owlv2 0.773, ortak 0.733); test kümesi seçimde kullanılmaz
EPOCHS = 50
YOLO_WEIGHTS = "yolo11n.pt"

# %% INCLUDE common.py

# %% [markdown]
# ---
# ## Etiket setlerini hazırla
# Eşikler 02 defterinin doğrulama kümesinde seçtiği değerlerdir; burada yeniden hesaplanıp karşılaştırılır.

# %%
L = {}
for n in ("gdino", "owlv2"):
    f = find_input(f"etiket_{n}.json")
    if f:
        L[n] = load_preds(f)
print("Bulunan etiket dosyaları:", list(L) or "yok (02 defterinin çıktısını Add Input ile ekle)")
thr = {n: best_threshold(evaluate(L[n], val)) for n in L}
prev_thr = find_input("esikler.json")
if prev_thr:
    assert json.loads(prev_thr.read_text()) == {n: thr[n] for n in json.loads(prev_thr.read_text())}, "Eşikler 02 ile aynı değil"
print("Eşikler:", thr)


def auto_labels(src):
    if src == "ortak":
        C = consensus(L["gdino"], L["owlv2"], thr["gdino"], thr["owlv2"])
        return {i: [(c, b) for c, s, b in C.get(i, [])] for i in train_ids}
    return {i: [(c, b) for c, s, b in L[src].get(i, []) if s >= thr[src]] for i in train_ids}


def build(name):
    """Deney adına göre (eğitim görüntüleri, eğitim etiketleri)."""
    if name == "ust_sinir":
        return train, gt_labels(train)
    if name in ("gdino", "owlv2", "ortak"):
        return train, auto_labels(name)
    if name == "karisik_p10":
        labels = auto_labels(AUTO_SOURCE)
        labels.update(gt_labels([by_id[i] for i in manual["p10"]]))   # %10'luk görüntülerde gerçek etiket
        return train, labels
    if name == "sadece_p10":
        recs = [by_id[i] for i in manual["p10"]]
        return recs, gt_labels(recs)
    raise ValueError(f"Bilinmeyen deney: {name}")

# %% [markdown]
# ## Deneyleri çalıştır

# %%
for name in EXPERIMENTS:
    if find_input(f"sonuc_{name}.json"):
        print(name, "daha önce yapılmış, atlanıyor"); continue
    recs, labels = build(name)
    extra = {"egitim_goruntu": len(recs), "egitim_kutu": sum(len(v) for v in labels.values()),
             "etiket_kalitesi": label_quality(labels, recs), "esikler": thr,
             "otomatik_kaynak": AUTO_SOURCE if name == "karisik_p10" else None}
    print(name, extra)
    yaml = write_yolo_dataset(name, recs, labels)
    train_and_test(name, yaml, extra)
    shutil.rmtree(YOLO_DIR / name, ignore_errors=True)

# %% [markdown]
# ## Sonuç tablosu
# Bu çalıştırmanın ve girdi olarak eklenen önceki çalıştırmaların bütün sonuçları.

# %%
import pandas as pd
results = {}
for base in [INPUT, OUT]:   # bu oturumunki en son okunur, aynı adlıları ezer
    if base.exists():
        for f in base.rglob("sonuc_*.json"):
            r = json.loads(f.read_text()); results[r["deney"]] = r
order = ["ust_sinir", "gdino", "owlv2", "ortak", "karisik_p10", "sadece_p10"]
top = results.get("ust_sinir", {}).get("test_mAP50")
rows = []
for n in sorted(results, key=lambda n: order.index(n) if n in order else 99):
    r = results[n]; q = r.get("etiket_kalitesi", {})
    rows.append({"deney": n, "egitim_goruntu": r.get("egitim_goruntu"),
                 "etiket_precision": q.get("precision"), "etiket_recall": q.get("recall"),
                 "test_mAP50": r["test_mAP50"], "test_mAP50_95": r["test_mAP50_95"],
                 "ust_sinirin_yuzdesi": round(100 * r["test_mAP50"] / top, 1) if top else None})
tablo = pd.DataFrame(rows)
tablo.to_csv(OUT / "asama1_sonuclar.csv", index=False)
try:
    display(tablo)
except NameError:
    print(tablo.to_string())

# %%
import matplotlib.pyplot as plt
if len(tablo):
    fig, ax = plt.subplots(figsize=(9, 4))
    ax.bar(tablo.deney, tablo.test_mAP50, color="steelblue")
    if top:
        ax.axhline(top, color="gray", ls="--", label="üst sınır")
        ax.legend()
    for i, v in enumerate(tablo.test_mAP50):
        ax.text(i, v + 0.01, f"{v:.3f}", ha="center")
    ax.set_ylabel("test mAP@0.5"); ax.set_ylim(0, 1); ax.set_title("Aşama 1: deneylerin test sonuçları")
    plt.tight_layout(); plt.savefig(OUT / "asama1_sonuclar.png", dpi=120); plt.show()
