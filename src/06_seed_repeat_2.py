# %% [markdown]
# # 06 – Tekrar deneyi (tohum 2)
#
# Aşama 1'deki farklar 1–2 puan; bunların eğitimdeki rastgelelikten mi yoksa etiketlerden mi geldiğini görmek için
# ana deneyler **aynı etiketlerle, farklı bir eğitim tohumuyla** tekrarlanır. Veri bölmesi, elle etiketli alt kümeler
# ve eşikler değişmez; yalnızca YOLO eğitiminin tohumu `SEED + 2` olur.
# 05 ve 06 defterleri aynıdır, yalnızca tohum farklıdır; ikisi aynı anda çalıştırılabilir.
#
# **Hazırlık:** Sağ panel → **Add Input → Your Work** → **01** ve **02 defterlerinin** çıktısını ekle.

# %%
# ---------------- AYARLAR ----------------
BASE = ["ust_sinir", "owlv2", "gdino", "ortak", "karisik_p10"]
EXPERIMENTS = [f"{n}_s2" for n in BASE]
AUTO_SOURCE = "owlv2"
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
tablo = summary("tekrar_sonuclar.csv", "Tekrar deneyi (tohum 2)")
