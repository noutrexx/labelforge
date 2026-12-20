# %% [markdown]
# # 02 – Tüm verinin otomatik etiketlenmesi
#
# Yol haritasındaki Adım 5. Grounding DINO ve OWLv2, doğrulama + eğitim kümesindeki tüm görüntüleri (~16.500) etiketler.
# Sonra doğrulama kümesinde her model için en iyi eşik seçilir ve eğitim kümesinde etiket kalitesi ölçülür.
#
# **Süre:** Grounding DINO ~1 saat, OWLv2 ~2–3 saat. Bu yüzden **Save Version → Save & Run All (Commit)** ile arka planda çalıştır.
#
# **Yarıda kalırsa:** İş 2.000'lik parçalar halinde kaydedilir. Yarıda kalan çalıştırmanın çıktısını sağ panelden
# **Add Input → Your Work → bu defter** ile ekle ve tekrar çalıştır: bitmiş parçalar atlanır.
#
# **Çıktılar:** `out/etiket_gdino.json`, `out/etiket_owlv2.json`, `out/esikler.json`, `out/etiket_kalitesi.csv`.
# Bu çıktılar 03 numaralı defterin girdisi olacak.

# %%
# ---------------- AYARLAR ----------------
MODELS = ["gdino", "owlv2"]
CHUNK = 2000
EPOCHS = 50                 # bu defterde kullanılmaz
YOLO_WEIGHTS = "yolo11n.pt" # bu defterde kullanılmaz

# %% INCLUDE common.py

# %% [markdown]
# ---
# ## Etiketleme (parça parça, kaldığı yerden devam eder)

# %%
recs_all = val + train          # önce doğrulama kümesi: eşik seçimi için ilk o lazım
n_chunks = (len(recs_all) + CHUNK - 1) // CHUNK
speed = {}
for name in MODELS:
    pdir = OUT / "preds" / name
    pdir.mkdir(parents=True, exist_ok=True)
    if INPUT.exists():   # önceki çalıştırmanın parçaları
        for f in INPUT.glob(f"**/preds/{name}/*.json"):
            if not (pdir / f.name).exists():
                shutil.copy(f, pdir / f.name)
    todo = [k for k in range(n_chunks) if not (pdir / f"{k:03d}.json").exists()]
    print(f"{name}: {n_chunks} parçadan {len(todo)} tanesi yapılacak")
    if todo:
        predict = LOADERS[name]()
        times = []
        for k in todo:
            preds, ms = run_model(predict, recs_all[k * CHUNK:(k + 1) * CHUNK], desc=f"{name} {k + 1}/{n_chunks}")
            save_preds(preds, pdir / f"{k:03d}.json")
            times.append(ms)
        speed[name] = round(float(np.mean(times)))
        del predict
        import gc
        import torch
        gc.collect()
        torch.cuda.empty_cache()
    merged = {}
    for k in range(n_chunks):
        merged.update(load_preds(pdir / f"{k:03d}.json"))
    assert len(merged) == len(recs_all), f"{name}: eksik görüntü var"
    save_preds(merged, OUT / f"etiket_{name}.json")
if speed:
    (OUT / "etiketleme_hiz_ms.json").write_text(json.dumps(speed))
    print("Görüntü başına süre (ms):", speed)

# %% [markdown]
# ## Eşik seçimi (doğrulama kümesi) ve etiket kalitesi (eğitim kümesi)

# %%
import pandas as pd
L = {n: load_preds(OUT / f"etiket_{n}.json") for n in MODELS}
EVv = {n: evaluate(L[n], val) for n in MODELS}
thr = {n: best_threshold(EVv[n]) for n in MODELS}
(OUT / "esikler.json").write_text(json.dumps(thr))
print("Seçilen eşikler:", thr)

rows, EVt = [], {}
for n in MODELS:
    EVt[n] = evaluate(L[n], train)
    for t in np.round(np.arange(0.05, 0.96, 0.05), 2):   # eşik taraması (S1): eğitim gerektirmez
        p, r, f = prf(EVt[n], t)
        rows.append({"model": n, "esik": t, "precision": round(p, 3), "recall": round(r, 3), "f1": round(f, 3),
                     "secilen": t == thr[n]})
tarama = pd.DataFrame(rows)
tarama.to_csv(OUT / "etiket_kalitesi.csv", index=False)
try:
    display(tarama[tarama.secilen])
except NameError:
    print(tarama[tarama.secilen].to_string())

# %%
import matplotlib.pyplot as plt
fig, axes = plt.subplots(1, len(MODELS), figsize=(6 * len(MODELS), 4), squeeze=False)
for ax, n in zip(axes[0], MODELS):
    d = tarama[tarama.model == n]
    for col in ("precision", "recall", "f1"):
        ax.plot(d.esik, d[col], marker="o", ms=3, label=col)
    ax.axvline(thr[n], color="gray", ls="--", label="seçilen eşik")
    ax.set_title(f"{n}: eşiğe göre etiket kalitesi (eğitim kümesi)")
    ax.set_xlabel("güven eşiği")
    ax.set_ylim(0, 1)
    ax.legend()
plt.tight_layout()
plt.savefig(OUT / "etiket_kalitesi.png", dpi=120)
plt.show()

# %% [markdown]
# ## Ortak tespit (eğitim kümesi)

# %%
if set(MODELS) == {"gdino", "owlv2"}:
    EVt["ortak"] = evaluate(consensus(L["gdino"], L["owlv2"], thr["gdino"], thr["owlv2"]), train)
    rep = consensus_report(EVt["gdino"], EVt["owlv2"], EVt["ortak"], thr["gdino"], thr["owlv2"])
    rep["ortak_precision_recall_f1"] = [round(v, 3) for v in prf(EVt["ortak"], 0)]
    (OUT / "ortak_tespit.json").write_text(json.dumps(rep, indent=1))
    for k, v in rep.items():
        print(f"{k}: {v}")
