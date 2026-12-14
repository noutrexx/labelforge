# %% [markdown]
# # 07 – Akıllı seçim deneyi
#
# 03'te elle etiketlenecek görüntüler **rastgele** seçildi (`karisik_p5`, `karisik_p10`). Burada aynı sayıda görüntüyü
# **model seçer**; geri kalan her şey aynıdır. Seçimde gerçek etiket kullanılmaz, yalnızca 02'deki model tahminleri kullanılır.
#
# | Deney | Elle etiketlenen görüntüler |
# |---|---|
# | `belirsiz_p5`, `belirsiz_p10` | OWLv2'nin eşiğe yakın skorlu (kararsız) kutusu en çok olan görüntüler |
# | `anlasmazlik_p5`, `anlasmazlik_p10` | Grounding DINO ile OWLv2'nin en çok anlaşamadığı görüntüler |
#
# Karşılaştırma: `karisik_p5` 0,763, `karisik_p10` 0,771 (rastgele seçim). Seçilen görüntüler daha kalabalık olabileceği için
# elle çizilen kutu sayısı da (`elle_kutu`) kaydedilir.
#
# **Hazırlık:** Sağ panel → **Add Input → Your Work** → **01** ve **02 defterlerinin** çıktısını ekle.

# %%
# ---------------- AYARLAR ----------------
EXPERIMENTS = ["belirsiz_p10", "anlasmazlik_p10", "belirsiz_p5", "anlasmazlik_p5"]
AUTO_SOURCE = "owlv2"
EPOCHS = 50
YOLO_WEIGHTS = "yolo11n.pt"

# %% INCLUDE common.py

# %% INCLUDE experiments.py

# %% [markdown]
# ## Seçilen görüntüler
# Rastgele seçimle karşılaştırma: görüntü başına elle kutu sayısı ve kapsanan sınıf sayısı.

# %%
for kind in ("belirsiz", "anlasmazlik"):
    sc = selection_scores(kind)
    for p in ("p5", "p10"):
        chosen = rank_by(sc)[:len(manual[p])]
        for ad, ids_ in ((kind, chosen), ("rastgele", manual[p])):
            h = gt_labels([by_id[i] for i in ids_])
            print(f"{p} {ad:12s} görüntü={len(ids_)} kutu={sum(map(len, h.values()))} "
                  f"sınıf={len({c for v in h.values() for c, _ in v})}")

# %% [markdown]
# ## Deneyleri çalıştır

# %%
run(EXPERIMENTS)

# %% [markdown]
# ## Sonuç tablosu

# %%
tablo = summary("secim_sonuclar.csv", "Elle etiketlenecek görüntü seçimi")
