# Rulman Titreşim Sinyallerinde Açıklanabilir Arıza Teşhisi

CWRU rulman veri setinde (12 kHz titreşim) dört sınıflı arıza teşhisi:
**Normal, İç bilezik (IR), Bilye (B), Dış bilezik (OR)**.

* **Ön işleme:** 48→12 kHz polifaz yeniden örnekleme, sıfır fazlı Butterworth
  bant geçiren filtre, Hann pencereleme, FFT bant enerjileri, dalgacık paket
  dönüşümü, zaman istatistikleri, Hilbert zarf spektrumu (BPFI/BPFO/BSF), spektrogram.
* **Modeller:** Random Forest, SVM-RBF (öznitelik tabanlı), 1D-CNN (ham dalga)
  ve gürültü artırmalı 1D-CNN.
* **Metrikler:** SNR, spektral yakınsama, DTW mesafesi, makro-F1 (+ sınıf bazında F1),
  McNemar testi, birini-dışarıda-bırak yük çapraz doğrulaması.
* **Açıklanabilirlik:** TreeSHAP, Gini, öznitelik ailesi permütasyonu,
  CNN için frekans bandı örtme (occlusion).

Hazırlayan: **Mert Ali Benli** (2300005384) — Matematik ve Bilgisayar Bilimleri

Teknik rapor: [`rapor/Sinyal Teknik Rapor.pdf`](rapor/Sinyal%20Teknik%20Rapor.pdf)

## Çalıştırma

```bash
python -m pip install -r requirements.txt
python veri_indir.py          # CWRU kayıtları -> data/raw/cwru/
python -m src.sinyal          # tüm deney (~8 dk, CPU)
```

Çıktılar `outputs/sinyal/` altına yazılır: `sonuclar.json` (tüm sayısal sonuçlar),
`tablolar/*.csv`, `sekiller/*.png`. Teknik rapor `rapor/` klasöründedir.
Ham veri (`data/`) depoya eklenmez; `veri_indir.py` ile indirilir.

**Doğrulama:** Depodaki `outputs/sinyal/` çıktıları yukarıdaki üç komutla, 2 çekirdekli
bir CPU'da (Python 3.13, NumPy 2.5, scikit-learn 1.9, PyTorch 2.15) yaklaşık 7 dakikada
yeniden üretilmiştir. Rapordaki bütün sayılar bu çıktılarla birebir aynıdır.

## Tekrarlanabilirlik ve sızıntı önleme

* Tüm rastgelelik `src/ortak.py → TOHUM = 2300` ile sabittir (NumPy, PyTorch, scikit-learn).
* Bölme **yük koşuluna göre** yapılır: eğitim 0-1-2 HP, test görülmemiş 3 HP.
  Aynı kaydın örtüşen pencereleri hiçbir zaman eğitim ve testte birlikte bulunmaz.
* Ölçekleme istatistikleri (CNN girdi ortalaması/sapması, SVM `StandardScaler`)
  yalnızca eğitim penceresinden öğrenilir.

## Klasör yapısı

```
veri_indir.py      ham veriyi indirir (asıl kaynak dosyada belirtilmiştir)
src/ortak.py       tohum, yollar, grafik stili
src/sinyal.py      ön işleme, öznitelik çıkarımı, modeller, metrikler, açıklanabilirlik
outputs/sinyal/    üretilen tablo, şekil ve JSON sonuçları
rapor/             teknik rapor (PDF) ve kaynak kod eki (Kodlar.pdf)
```
