# %% [markdown]
# # 01 – Veri hazırlığı, büyük model pilotu ve üst sınır modeli
#
# Yol haritasındaki Adım 2, 3 ve 4:
#
# 1. Pascal VOC'u indirir, eğitim / doğrulama / test kümelerine ayırır, elle etiketli %5 / %10 / %25 kümelerini seçer.
# 2. Grounding DINO ve OWLv2'yi 800 görüntülük doğrulama kümesinde çalıştırır (pilot): sınıf bazında AP, en iyi eşik, ortak tespit oranları, örnek görüntüler.
# 3. İstenirse YOLO nano'yu %100 elle etiketle eğitir (üst sınır) ve test kümesinde değerlendirir.
#
# **Kaggle ayarları (sağ panel):** Accelerator = **GPU T4 x2**, Internet = **On**.
#
# **Nasıl çalıştırılır:**
# - İlk sefer: aşağıdaki ayarlarla **Run All** (~30–40 dk).
# - Üst sınır eğitimi 2–3 saat sürer: `RUN_BASELINE = True` yap, **Save Version → Save & Run All (Commit)** ile arka planda çalıştır.
#
# Sonuçlar `/kaggle/working/out` klasörüne yazılır (sağ panel → Output).

# %%
# ---------------- AYARLAR ----------------
RUN_PILOT = True       # büyük modelleri doğrulama kümesinde çalıştır
PILOT_N = 800          # hızlı bir bakış için 100 yapabilirsin
RUN_BASELINE = True    # True: %100 elle etiketle YOLO eğitimi (2-3 saat)
EPOCHS = 50
YOLO_WEIGHTS = "yolo11n.pt"

# %% INCLUDE common.py

# %% [markdown]
# ---
# ## Pilot: büyük modeller doğrulama kümesinde

# %%
if RUN_PILOT:
    pilot = val[:PILOT_N]
    speed = {}
    for name in ("gdino", "owlv2"):
        f = OUT / f"pilot_{name}.json"
        if f.exists():
            print(name, "daha önce çalıştırılmış, dosyadan okunuyor")
            continue
        preds, ms = run_model(LOADERS[name](), pilot, desc=name)
        save_preds(preds, f)
        speed[name] = round(ms)
        print(f"{name}: görüntü başına {ms:.0f} ms")
    P = {n: load_preds(OUT / f"pilot_{n}.json") for n in ("gdino", "owlv2")}
    if speed:
        (OUT / "pilot_hiz_ms.json").write_text(json.dumps(speed))

# %% [markdown]
# ### Sınıf bazında AP ve en iyi tek eşik
# Eşik, tüm sınıflar birlikte F1'i en yüksek yapan değer olarak seçilir (sadece doğrulama kümesinde).

# %%
if RUN_PILOT:
    import pandas as pd
    EV = {n: evaluate(P[n], pilot) for n in P}
    best = {n: best_threshold(EV[n]) for n in EV}
    for n in EV:
        p, r, f = prf(EV[n], best[n])
        print(f"{n}: mAP@0.5 = {mean_ap(EV[n]):.3f} | en iyi eşik {best[n]} -> "
              f"precision {p:.2f}, recall {r:.2f}, F1 {f:.2f}")
    rows = []
    for c in range(20):
        row = {"sınıf": CLASSES[c], "nesne": EV["gdino"][c]["npos"]}
        for n in EV:
            tp, _ = counts_at(EV[n][c]["matched"], best[n])
            row[f"{n}_AP"] = round(EV[n][c]["ap"], 3)
            row[f"{n}_recall"] = round(tp / max(EV[n][c]["npos"], 1), 2)
        rows.append(row)
    table = pd.DataFrame(rows)
    table.to_csv(OUT / "pilot_sinif_tablosu.csv", index=False)
    (OUT / "pilot_esikler.json").write_text(json.dumps(best))
    zayif = table[(table.gdino_recall < 0.5) | (table.owlv2_recall < 0.5)]
    print("\nRecall'u %50'nin altında kalan sınıflar:", ", ".join(zayif["sınıf"]) or "yok")
    try:
        display(table)
    except NameError:
        print(table.to_string())

# %%
if RUN_PILOT:
    import matplotlib.pyplot as plt
    x = np.arange(20)
    fig, ax = plt.subplots(figsize=(12, 4))
    ax.bar(x - 0.2, table.gdino_AP, 0.4, label="Grounding DINO")
    ax.bar(x + 0.2, table.owlv2_AP, 0.4, label="OWLv2")
    ax.set_xticks(x)
    ax.set_xticklabels(CLASSES, rotation=60, ha="right")
    ax.set_ylabel("AP@0.5")
    ax.set_ylim(0, 1)
    ax.legend()
    ax.set_title("Pilot: sınıf bazında AP (doğrulama kümesi)")
    plt.tight_layout()
    plt.savefig(OUT / "pilot_sinif_ap.png", dpi=120)
    plt.show()

# %% [markdown]
# ### Ortak tespit: kaç yanlış elendi, kaç doğru korundu?

# %%
if RUN_PILOT:
    EV["ortak"] = evaluate(consensus(P["gdino"], P["owlv2"], best["gdino"], best["owlv2"]), pilot)
    summary = consensus_report(EV["gdino"], EV["owlv2"], EV["ortak"], best["gdino"], best["owlv2"])
    summary["ortak_precision_recall_f1"] = [round(v, 3) for v in prf(EV["ortak"], 0)]
    (OUT / "pilot_ortak_tespit.json").write_text(json.dumps(summary, indent=1))
    for k, v in summary.items():
        print(f"{k}: {v}")

# %% [markdown]
# ### Gözle kontrol
# Yeşil = gerçek etiket, kırmızı = Grounding DINO, mavi = OWLv2 (seçilen eşiklerle).

# %%
if RUN_PILOT:
    from PIL import Image
    import matplotlib.patches as patches
    sample = random.Random(SEED).sample(pilot, 6)
    fig, axes = plt.subplots(2, 3, figsize=(18, 11))
    for ax, r in zip(axes.flat, sample):
        ax.imshow(Image.open(r["path"]))
        ax.axis("off")
        ax.set_title(r["id"])
        boxes = [(o["b"], CLASSES[o["c"]], "lime") for o in r["objs"]]
        boxes += [(b, CLASSES[c], "red") for c, s, b in P["gdino"].get(r["id"], []) if s >= best["gdino"]]
        boxes += [(b, CLASSES[c], "dodgerblue") for c, s, b in P["owlv2"].get(r["id"], []) if s >= best["owlv2"]]
        for b, lab, col in boxes:
            ax.add_patch(patches.Rectangle((b[0], b[1]), b[2] - b[0], b[3] - b[1], fill=False, ec=col, lw=2))
            ax.text(b[0], b[1] - 2, lab, color=col, fontsize=9, weight="bold")
    plt.tight_layout()
    plt.savefig(OUT / "pilot_ornekler.png", dpi=90)
    plt.show()

# %% [markdown]
# ---
# ## Üst sınır: YOLO nano, %100 elle etiket
# Doğrulama olarak 800'lük küme kullanılır, test kümesine eğitim boyunca dokunulmaz. Değerlendirmede son epoch (`last.pt`) kullanılır.

# %%
if RUN_BASELINE:
    yaml = write_yolo_dataset("ust_sinir", train, gt_labels(train))
    train_and_test("ust_sinir", yaml, {"etiket_kalitesi": {"precision": 1.0, "recall": 1.0, "f1": 1.0}})
