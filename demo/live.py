"""Canlı demo: eğittiğimiz YOLO11n modeli kameradaki nesneleri bulur ve listeler.

Kullanım:
    pip install ultralytics pillow
    python demo/live.py last.pt              # kamera
    python demo/live.py last.pt video.mp4    # video veya görüntü dosyası
Tuşlar: q çıkış, s ekran görüntüsü. Ağırlıklar (.pt) repoda yok, Kaggle çıktısından indirilir.
"""
import sys
import time

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from ultralytics import YOLO

# 1) MODELİ YÜKLE
model = YOLO(sys.argv[1])
CONF = 0.25          # skoru bunun altındaki kutular gösterilmez

TR = {"aeroplane": "uçak", "bicycle": "bisiklet", "bird": "kuş", "boat": "tekne", "bottle": "şişe",
      "bus": "otobüs", "car": "araba", "cat": "kedi", "chair": "sandalye", "cow": "inek",
      "diningtable": "yemek masası", "dog": "köpek", "horse": "at", "motorbike": "motosiklet",
      "person": "insan", "pottedplant": "saksı bitkisi", "sheep": "koyun", "sofa": "kanepe",
      "train": "tren", "tvmonitor": "ekran"}
FONT = ImageFont.truetype("arial.ttf", 22)   # Türkçe harfler için (OpenCV yazamıyor)

# 2) KAMERAYI (veya verilen dosyayı) AÇ
camera = cv2.VideoCapture(sys.argv[2] if len(sys.argv) > 2 else 0)
if not camera.isOpened():
    sys.exit("Görüntü açılamadı: kamera bağlı mı, başka program kullanıyor mu?")

while True:
    ok, frame = camera.read()
    if not ok:
        break

    # 3) MODEL TAHMİN ETSİN
    start = time.time()
    result = model(frame, conf=CONF, verbose=False)[0]
    ms = (time.time() - start) * 1000

    # 4) KUTULARI ÇİZ, SAĞA LİSTEYİ YAZ
    h, w = frame.shape[:2]
    img = Image.new("RGB", (w + 320, h), (25, 25, 30))                # görüntü + sağda koyu panel
    img.paste(Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)))
    draw = ImageDraw.Draw(img)
    draw.text((w + 20, 15), f"Bulunan: {len(result.boxes)}   {ms:.0f} ms", font=FONT, fill="white")

    for k, box in enumerate(result.boxes, 1):                         # skoru yüksek olan önce gelir
        name = TR[result.names[int(box.cls)]]
        score = float(box.conf)
        color = f"hsv({int(box.cls) * 7 % 20 * 18}, 75%, 100%)"        # her sınıfın rengi sabit
        x1, y1, x2, y2 = box.xyxy[0].tolist()
        draw.rectangle((x1, y1, x2, y2), outline=color, width=3)       # kutu
        draw.text((x1 + 4, y1 + 2), str(k), font=FONT, fill=color)    # kutunun numarası
        draw.text((w + 20, 25 + 32 * k), f"{k}. {name}  %{score * 100:.0f}", font=FONT, fill=color)

    cv2.imshow("Labelforge canli", cv2.cvtColor(np.array(img), cv2.COLOR_RGB2BGR))
    key = cv2.waitKey(1) & 0xFF
    if key == ord("s"):                                               # ekran görüntüsü kaydet
        img.save(time.strftime("demo_%H%M%S.png"))
    if key == ord("q"):
        break

camera.release()
cv2.destroyAllWindows()
