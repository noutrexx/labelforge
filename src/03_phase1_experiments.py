# %% [markdown]
# # 03 – Aşama 1 ve 2 deneyleri
#
# Her deney aynı YOLO nano modelini aynı ayarlarla eğitir; değişen tek şey eğitim etiketleridir.
#
# | Aşama | Deneyler | Soru |
# |---|---|---|
# | 1 | `gdino`, `owlv2` | S1: tek eşikli otomatik etiket |
# | 1 | `ortak` | S3: iki modelin ortak kutuları |
# | 1 | `karisik_p10`, `sadece_p10` | S4: %10 elle etiket ve kontrolü |
# | 2 | `gdino_sinif`, `owlv2_sinif` | S2: sınıfa özel eşik |
# | 2 | `karisik_p5`, `karisik_p25`, `sadece_p5`, `sadece_p25` | S4: %5 ve %25 elle etiket |
#
# **Hazırlık:** Sağ panel → **Add Input → Your Work** → **01** ve **02 defterlerinin** çıktısını ekle.
#
# **Süre:** Tam veriyle bir deney ~2 saat, `sadece_*` deneyleri çok daha kısa. Bir çalıştırma en fazla 12 saat sürebilir.
# `EXPERIMENTS` listesini doldur, **Save Version → Save & Run All (Commit)** ile çalıştır.

# %%
# ---------------- AYARLAR ----------------
EXPERIMENTS = ["owlv2_sinif", "gdino_sinif", "karisik_p5", "karisik_p25", "sadece_p5", "sadece_p25"]
# önceki çalıştırmalar: ["gdino", "owlv2", "ortak"], ["karisik_p10", "sadece_p10"]
AUTO_SOURCE = "owlv2"   # karisik_* için doğrulama mAP'si en yüksek otomatik etiket (gdino 0.753, owlv2 0.773, ortak 0.733); test kümesi seçimde kullanılmaz
EPOCHS = 50
YOLO_WEIGHTS = "yolo11n.pt"

# %% INCLUDE common.py

# %% INCLUDE experiments.py

# %% [markdown]
# ## Deneyleri çalıştır

# %%
run(EXPERIMENTS)

# %% [markdown]
# ## Sonuç tablosu

# %%
tablo = summary("asama_sonuclar.csv", "Etiket kaynağına göre test sonuçları")
