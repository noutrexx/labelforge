# %% [markdown]
# # 04 – Etiket hatası deneyi
#
# Aşama 1'de en kirli etiketler (OWLv2) en iyi modeli verdi, en temiz etiketler (ortak kutular) kazandırmadı.
# Buradan çıkan hipotez: **YOLO yanlış kutuya, eksik kutudan daha dayanıklı.** Bu defter hipotezi kontrollü olarak sınar.
#
# Elle etiketlere bilerek iki tür hata eklenir; geri kalan her şey üst sınır eğitimiyle aynıdır:
#
# | Deney | Eğitim etiketleri |
# |---|---|
# | `eksik_25`, `eksik_50` | elle etiketlerin %25 / %50'si rastgele silinir |
# | `yanlis_25`, `yanlis_50` | elle etiketlere, kutu sayısının %25 / %50'si kadar yanlış kutu eklenir |
#
# Yanlış kutular rastgele üretilmez: OWLv2'nin eğitim kümesinde gerçek bir nesneyle eşleşmeyen tahminlerinden,
# en emin olduklarından başlanarak alınır. Böylece eklenen hata, otomatik etiketlemede gerçekten görülen türdendir.
# Karşılaştırma için Aşama 1 ölçümleri: OWLv2 etiketlerinde eksik oranı ~%31, yanlış kutu / gerçek kutu ~%46.
#
# **Hazırlık:** Sağ panel → **Add Input → Your Work** → **01** ve **02 defterlerinin** çıktısını ekle.

# %%
# ---------------- AYARLAR ----------------
EXPERIMENTS = ["eksik_25", "yanlis_25", "eksik_50", "yanlis_50"]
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
tablo = summary("hata_deneyi_sonuclar.csv", "Etiket hatası türüne göre test sonuçları")
