"""
SİNYAL İŞLEME: Rulman arıza teşhisi (CWRU titreşim verisi)

Soru: Motorun tahrik ucundaki (drive-end) ivmeölçerden alınan 1024 örneklik
(~85 ms) bir titreşim penceresine bakarak rulmanın durumu
{Normal, İç bilezik (IR), Bilye (B), Dış bilezik (OR)} sınıflarından hangisidir?

Bu modülü sıradan CWRU çalışmalarından ayıran üç tasarım kararı:
  1) Bölme kayıt/yük bazlıdır: eğitim 0-1-2 HP yük kayıtları, test 3 HP yükü.
     Aynı kaydın örtüşen pencereleri hem eğitimde hem testte olursa doğruluk
     yapay olarak ~%100 çıkar (veri sızıntısı). Burada model hiç görmediği
     bir çalışma koşulunda sınanır.
  2) Normal kayıtlar 48 kHz, arıza kayıtları 12 kHz örneklenmiştir. Normal
     sinyal polifaz filtreyle 12 kHz'e indirgenir; aksi halde model arızayı
     değil örnekleme hızını öğrenir.
  3) Rulman geometrisinden türetilen karakteristik arıza frekansları (BPFI,
     BPFO, BSF) zarf (Hilbert) spektrumundan fiziksel öznitelik olarak çıkarılır.

Çalıştırma:  python -m src.sinyal
"""
from __future__ import annotations

import time

import numpy as np
import pandas as pd
import pywt
from scipy import signal as sg
from scipy.stats import kurtosis, skew
from skimage.restoration import denoise_wavelet
from sklearn.ensemble import RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.metrics import confusion_matrix, f1_score, classification_report
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from .ortak import TOHUM, VERI, cikti_klasoru, json_yaz, stil, tohumla

FS = 12_000
PENCERE = 1024
SINIFLAR = ["Normal", "IR", "B", "OR"]
YUK = {1797: 0, 1772: 1, 1750: 2, 1730: 3}  # rpm -> HP
# SKF 6205-2RS JEM rulmanı için şaft frekansına (fr) oranlar (CWRU dokümantasyonu)
ORAN = {"BPFI": 5.4152, "BPFO": 3.5848, "BSF": 2.3357}

CIK = cikti_klasoru("sinyal")
plt = stil()


# --------------------------------------------------------------------- veri
def kayitlari_oku() -> list[dict]:
    kayitlar = []
    for rpm in YUK:
        dosyalar = [(f"{rpm}_Normal", "Normal")] + [
            (f"{rpm}_{c}_{d}_DE12", "OR" if c == "OR@6" else c)
            for c in ("IR", "B", "OR@6")
            for d in (7, 14, 21)
        ]
        for ad, sinif in dosyalar:
            x = np.load(VERI / "cwru" / f"{ad}.npz")["DE"].ravel().astype(np.float64)
            if sinif == "Normal":  # 48 kHz -> 12 kHz (anti-aliasing dahil polifaz)
                x = sg.resample_poly(x, up=1, down=4)
            kayitlar.append(dict(ad=ad, sinif=sinif, rpm=rpm, yuk=YUK[rpm], x=x))
    return kayitlar


def bant_geciren(dusuk=10.0, yuksek=5_500.0, derece=4):
    """Sıfır fazlı (filtfilt) Butterworth bant geçiren filtre katsayıları (SOS)."""
    return sg.butter(derece, [dusuk, yuksek], btype="bandpass", fs=FS, output="sos")


SOS_GENIS = bant_geciren()
SOS_REZONANS = bant_geciren(2_000.0, 5_000.0)  # zarf analizi için rezonans bandı


def pencerele(x: np.ndarray, adim: int) -> np.ndarray:
    n = (len(x) - PENCERE) // adim + 1
    idx = np.arange(PENCERE)[None, :] + adim * np.arange(n)[:, None]
    return x[idx]


# --------------------------------------------------------------- öznitelik
FFT_BANT = 32
_frek = np.fft.rfftfreq(PENCERE, 1 / FS)
_bant_kenar = np.linspace(0, FS / 2, FFT_BANT + 1)
FFT_ADLARI = [f"FFT {int(a)}-{int(b)} Hz" for a, b in zip(_bant_kenar[:-1], _bant_kenar[1:])]
WP_ADLARI = [f"WP düğüm {i}" for i in range(8)]
ZAMAN_ADLARI = ["RMS", "tepe", "tepe-tepe", "basıklık", "çarpıklık", "tepe faktörü",
                "şekil faktörü", "darbe faktörü"]
ZARF_ADLARI = ["zarf@BPFI", "zarf@BPFO", "zarf@2xBSF", "zarf@fr"]
OZNITELIK_ADLARI = ZAMAN_ADLARI + FFT_ADLARI + WP_ADLARI + ZARF_ADLARI


def _zarf_tepesi(spek: np.ndarray, f0: float, tol: float = 12.0) -> float:
    m = (_frek > f0 - tol) & (_frek < f0 + tol)
    return spek[:, m].max(axis=1) if m.any() else np.zeros(len(spek))


def oznitelik_cikar(P: np.ndarray, rpm: int) -> np.ndarray:
    """P: (n, 1024) filtrelenmiş pencereler -> (n, 52) öznitelik matrisi."""
    rms = np.sqrt((P**2).mean(1))
    tepe = np.abs(P).max(1)
    ort_mutlak = np.abs(P).mean(1)
    zaman = np.c_[rms, tepe, P.max(1) - P.min(1), kurtosis(P, axis=1), skew(P, axis=1),
                  tepe / rms, rms / ort_mutlak, tepe / ort_mutlak]

    G = np.abs(np.fft.rfft(P * np.hanning(PENCERE), axis=1)) ** 2
    bant = np.stack([G[:, (_frek >= a) & (_frek < b)].sum(1)
                     for a, b in zip(_bant_kenar[:-1], _bant_kenar[1:])], axis=1)
    fft_oz = np.log10(bant / bant.sum(1, keepdims=True) + 1e-12)  # göreli log-enerji

    wp = []
    for p in P:
        agac = pywt.WaveletPacket(p, "db4", mode="symmetric", maxlevel=3)
        e = np.array([np.sum(d.data**2) for d in agac.get_level(3, order="freq")])
        wp.append(e / e.sum())
    wp = np.log10(np.array(wp) + 1e-12)

    # zarf spektrumu: rezonans bandı -> Hilbert -> |.| -> FFT
    R = sg.sosfiltfilt(SOS_REZONANS, P, axis=1)
    zarf = np.abs(sg.hilbert(R, axis=1))
    zarf -= zarf.mean(1, keepdims=True)
    Z = np.abs(np.fft.rfft(zarf * np.hanning(PENCERE), axis=1))
    Z /= Z[:, (_frek > 5) & (_frek < 600)].mean(1, keepdims=True) + 1e-12
    fr = rpm / 60.0
    zarf_oz = np.c_[_zarf_tepesi(Z, ORAN["BPFI"] * fr), _zarf_tepesi(Z, ORAN["BPFO"] * fr),
                    _zarf_tepesi(Z, 2 * ORAN["BSF"] * fr), _zarf_tepesi(Z, fr)]
    return np.c_[zaman, fft_oz, wp, zarf_oz]


def veri_kalitesi(kayit: dict) -> dict:
    """Ham kayıt üzerinde veri kalitesi denetimi:
    eksik (NaN/inf) örnek, sensör doygunluğu (kırpılma) ve sabit kalan (donmuş) sinyal parçaları."""
    x = kayit["x"]
    eksik = int((~np.isfinite(x)).sum())
    xa = np.abs(x[np.isfinite(x)])
    kirpilma = float(np.mean(xa >= 0.999 * xa.max()))          # tepe değerine yapışık örnek oranı
    degisim = np.flatnonzero(np.diff(x) != 0)
    en_uzun_sabit = int(np.max(np.diff(np.r_[-1, degisim, len(x) - 1]))) if len(x) > 1 else 0
    return dict(kayit=kayit["ad"], eksik_ornek=eksik, kirpilma_orani=kirpilma, en_uzun_sabit_dizi=en_uzun_sabit)


def eksik_doldur(x: np.ndarray) -> np.ndarray:
    """NaN/inf örnekleri komşu geçerli örnekler arasında doğrusal enterpolasyonla doldurur.
    (CWRU kayıtlarında eksik örnek bulunmadı; fonksiyon boru hattının sağlamlığı için vardır.)"""
    gecerli = np.isfinite(x)
    if gecerli.all():
        return x
    i = np.arange(len(x))
    return np.interp(i, i[gecerli], x[gecerli])


AYKIRI_ESIK = 6.0
AYKIRI_KAYIT = []  # pencere düzeyi aykırı değer taramasının raporu


def aykiri_pencere_skoru(P: np.ndarray) -> np.ndarray:
    """Kayıt içi sağlam z-skoru: z = (v - medyan) / (1.4826 * MAD), v = log(RMS).
    Medyan/MAD yalnızca ilgili EĞİTİM kaydının pencerelerinden hesaplanır."""
    v = np.log(np.sqrt((P**2).mean(1)) + 1e-12)
    med = np.median(v)
    return (v - med) / (1.4826 * np.median(np.abs(v - med)) + 1e-12)


def aykiri_pencere_maskesi(P: np.ndarray, esik: float = AYKIRI_ESIK) -> np.ndarray:
    """Çıkarılacak pencereler: sensör kaynaklı olabilecekler.
      * z < -esik  → sinyal kaybı / kablo kopması (enerji aniden düşer)
      * kırpılma   → pencerenin %1'inden fazlası ölçüm tavanına yapışık (doygunluk)
    z > +esik olan YÜKSEK enerjili pencereler çıkarılmaz, yalnızca raporlanır: rulman
    kusurunun darbeleri fiziksel olarak gerçektir ve tam da öğrenilmesi gereken bilgidir."""
    z = aykiri_pencere_skoru(P)
    tepe = np.abs(P).max()
    kirpik = (np.abs(P) >= 0.999 * tepe).mean(1) > 0.01
    return (z < -esik) | kirpik


def veri_kur(kayitlar, egitim_yukleri=(0, 1, 2), test_yuku=3):
    """Eğitim pencereleri %75 örtüşmeli; test pencereleri örtüşmesiz.
    Her eğitim kaydının son %15'lik zaman dilimi doğrulama (early stopping) için ayrılır.
    Aykırı pencere taraması yalnızca EĞİTİM pencerelerine uygulanır; test verisine dokunulmaz.
    Not: geniş bant filtre (sosfiltfilt) kaydın tamamına, eğitim/doğrulama kesiminden önce uygulanır.
    İleri-geri filtrenin etkisi kesim noktasının çevresindeki kısa bir bölümle (~30 ms) sınırlıdır ve yalnızca
    erken durdurmada kullanılan doğrulama kümesini etkiler; test kayıtları ayrı kayıtlar olduğu için
    test sonuçlarına sızıntı olmaz."""
    parcalar = {"egitim": [], "dogrulama": [], "test": []}
    for k in kayitlar:
        xf = sg.sosfiltfilt(SOS_GENIS, eksik_doldur(k["x"]))
        y = SINIFLAR.index(k["sinif"])
        if k["yuk"] in egitim_yukleri:
            kes = int(len(xf) * 0.85)
            for ad, seg, adim in (("egitim", xf[:kes], 256), ("dogrulama", xf[kes:], PENCERE)):
                P = pencerele(seg, adim)
                if ad == "egitim":
                    m = aykiri_pencere_maskesi(P)
                    yuksek = int((aykiri_pencere_skoru(P) > AYKIRI_ESIK).sum())
                    AYKIRI_KAYIT.append(dict(kayit=k["ad"], test_yuku=test_yuku, pencere=len(P),
                                             aykiri=int(m.sum()), yuksek_enerjili_tutulan=yuksek))
                    P = P[~m]
                parcalar[ad].append((P, np.full(len(P), y), k["rpm"], k["ad"]))
        elif k["yuk"] == test_yuku:
            P = pencerele(xf, PENCERE)
            parcalar["test"].append((P, np.full(len(P), y), k["rpm"], k["ad"]))
    return parcalar


def birlestir(parca, oznitelik=True):
    X = np.vstack([oznitelik_cikar(P, rpm) if oznitelik else P for P, _, rpm, _ in parca])
    y = np.concatenate([y for _, y, _, _ in parca])
    return X, y


# ---------------------------------------------------------------- 1D-CNN
def cnn_modeli():
    import torch.nn as nn

    def blok(gir, cik, k):
        return nn.Sequential(nn.Conv1d(gir, cik, k, padding=k // 2), nn.BatchNorm1d(cik),
                             nn.ReLU(), nn.MaxPool1d(2))

    return nn.Sequential(
        nn.Conv1d(1, 24, kernel_size=48, stride=4, padding=22), nn.BatchNorm1d(24), nn.ReLU(),
        nn.MaxPool1d(2),           # geniş ilk çekirdek: düşük frekanslı gürültüyü bastıran öğrenilebilir filtre bankası
        blok(24, 32, 9), blok(32, 48, 7), blok(48, 64, 5),
        nn.AdaptiveAvgPool1d(1), nn.Flatten(), nn.Dropout(0.3), nn.Linear(64, len(SINIFLAR)),
    )


class CNNSiniflayici:
    def __init__(self, donem=14, lr=1.5e-3, batch=128, gurultu_artirma=False):
        self.donem, self.lr, self.batch, self.gurultu_artirma = donem, lr, batch, gurultu_artirma

    def fit(self, X, y, Xv, yv):
        import torch
        import torch.nn as nn

        tohumla()
        self.mu, self.sd = X.mean(), X.std()  # ölçekleme yalnızca eğitimden
        self.net = cnn_modeli()
        frek = np.bincount(y, minlength=len(SINIFLAR))
        agirlik = torch.tensor(len(y) / (len(SINIFLAR) * frek), dtype=torch.float32)
        kayip = nn.CrossEntropyLoss(weight=agirlik)
        opt = torch.optim.AdamW(self.net.parameters(), lr=self.lr, weight_decay=1e-4)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=self.donem)
        Xt = torch.tensor(((X - self.mu) / self.sd)[:, None, :], dtype=torch.float32)
        yt = torch.tensor(y)
        g = torch.Generator().manual_seed(TOHUM)
        en_iyi, durum, self.gecmis = -1, None, []
        for ep in range(self.donem):
            self.net.train()
            sira = torch.randperm(len(Xt), generator=g)
            top = 0.0
            for i in range(0, len(sira), self.batch):
                b = sira[i:i + self.batch]
                xb = Xt[b]
                if self.gurultu_artirma:  # batch'in yarısına SNR ~ U(-5, 20) dB beyaz gürültü
                    yari = torch.rand(len(b), generator=g) < 0.5
                    snr = -5 + 25 * torch.rand(len(b), 1, 1, generator=g)
                    guc = xb.pow(2).mean(dim=2, keepdim=True) / 10 ** (snr / 10)
                    gur = torch.randn(xb.shape, generator=g) * guc.sqrt()
                    xb = torch.where(yari[:, None, None], xb + gur, xb)
                opt.zero_grad()
                l = kayip(self.net(xb), yt[b])
                l.backward()
                opt.step()
                top += l.item() * len(b)
            sched.step()
            f1v = f1_score(yv, self.predict(Xv), average="macro")
            self.gecmis.append((ep + 1, top / len(Xt), f1v))
            if f1v > en_iyi:
                en_iyi = f1v
                durum = {k: v.clone() for k, v in self.net.state_dict().items()}
        self.net.load_state_dict(durum)
        return self

    def predict_proba(self, X):
        import torch

        self.net.eval()
        with torch.no_grad():
            Xt = torch.tensor(((X - self.mu) / self.sd)[:, None, :], dtype=torch.float32)
            return torch.softmax(torch.cat([self.net(Xt[i:i + 512]) for i in range(0, len(Xt), 512)]), 1).numpy()

    def predict(self, X):
        return self.predict_proba(X).argmax(1)


# ------------------------------------------------- sinyal kalitesi metrikleri
def snr_db(ref, tahmin):
    return 10 * np.log10(np.sum(ref**2) / np.sum((tahmin - ref) ** 2))


def spektral_yakinsama(ref, tahmin):
    """SC = || |STFT(ref)| - |STFT(tahmin)| ||_F / || |STFT(ref)| ||_F  (küçük = iyi)"""
    _, _, A = sg.stft(ref, FS, nperseg=256)
    _, _, B = sg.stft(tahmin, FS, nperseg=256)
    return np.linalg.norm(np.abs(A) - np.abs(B)) / np.linalg.norm(np.abs(A))


def dtw(a, b, bant=40):
    """Sakoe-Chiba bantlı Dinamik Zaman Bükmesi; |a_i - b_j| maliyeti, O(n*bant)."""
    n, m = len(a), len(b)
    D = np.full((n + 1, m + 1), np.inf)
    D[0, 0] = 0.0
    for i in range(1, n + 1):
        j0, j1 = max(1, i - bant), min(m, i + bant)
        maliyet = np.abs(a[i - 1] - b[j0 - 1:j1])
        for jj, j in enumerate(range(j0, j1 + 1)):
            D[i, j] = maliyet[jj] + min(D[i - 1, j], D[i, j - 1], D[i - 1, j - 1])
    return D[n, m] / (n + m)


def dalgacik_gurultu_giderme(x, dalgacik="db8", seviye=5):
    """VisuShrink: evrensel eşik sigma*sqrt(2 ln N), sigma = MAD(d1)/0.6745, yumuşak eşikleme."""
    k = pywt.wavedec(x, dalgacik, level=seviye)
    sigma = np.median(np.abs(k[-1])) / 0.6745
    esik = sigma * np.sqrt(2 * np.log(len(x)))
    k = [k[0]] + [pywt.threshold(c, esik, mode="soft") for c in k[1:]]
    return pywt.waverec(k, dalgacik)[: len(x)]


def gurultu_ekle(x, snr_hedef_db, rng):
    p = np.mean(x**2) / 10 ** (snr_hedef_db / 10)
    return x + rng.normal(0, np.sqrt(p), size=x.shape)


def lolo_ciz(lolo: pd.DataFrame) -> None:
    """Birini-dışarıda-bırak yük sonuçları: temiz ve 0 dB gürültülü test makro-F1."""
    fig, ax = plt.subplots(1, 2, figsize=(11, 3.4), sharey=True)
    modeller = list(dict.fromkeys(lolo.model))
    gen = 0.2
    for a, m, bas in ((ax[0], "makro_F1", "Temiz test"), (ax[1], "makro_F1_0dB", "0 dB beyaz gürültülü test")):
        for i, ad in enumerate(modeller):
            d = lolo[lolo.model == ad].sort_values("test_yuku_HP")
            a.bar(d.test_yuku_HP + (i - 1.5) * gen, d[m], width=gen, label=ad)
        a.set_xticks(range(4), [f"{k} HP" for k in range(4)]); a.set_xlabel("test edilen (eğitimde görülmeyen) yük")
        a.set_title(bas); a.set_ylim(0, 1.05)
    ax[0].set_ylabel("makro-F1")
    h, l = ax[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=4, fontsize=8, frameon=False)
    fig.tight_layout(rect=(0, 0.08, 1, 1)); fig.savefig(CIK / "sekiller" / "lolo.png"); plt.close(fig)


# --------------------------------------------------------------------- akış
def main():
    t0 = time.time()
    tohumla()
    rng = np.random.default_rng(TOHUM)
    kayitlar = kayitlari_oku()
    ozet = pd.DataFrame([dict(kayit=k["ad"], sinif=k["sinif"], yuk_HP=k["yuk"], rpm=k["rpm"],
                              ornek=len(k["x"]), sure_s=len(k["x"]) / FS) for k in kayitlar])
    ozet.to_csv(CIK / "tablolar" / "kayit_ozeti.csv", index=False)
    kalite_tab = pd.DataFrame([veri_kalitesi(k) for k in kayitlar])
    kalite_tab.round(6).to_csv(CIK / "tablolar" / "veri_kalitesi.csv", index=False)
    # Aykırı değer incelemesi: yüksek enerjili pencereler gerçekten fiziksel darbe mi?
    k_ = next(k for k in kayitlar if k["ad"] == "1797_B_21_DE12")
    P_ = pencerele(sg.sosfiltfilt(SOS_GENIS, k_["x"])[: int(len(k_["x"]) * 0.85)], 256)
    z_ = aykiri_pencere_skoru(P_)
    fig, ax = plt.subplots(1, 2, figsize=(11.5, 3.3))
    ax[0].scatter(z_, kurtosis(P_, axis=1), s=8, c=np.where(z_ > AYKIRI_ESIK, "#d1495b", "#1f5f8b"))
    ax[0].axvline(AYKIRI_ESIK, color="k", ls=":"); ax[0].axvline(-AYKIRI_ESIK, color="k", ls=":")
    ax[0].set_xlabel("sağlam z-skoru (log RMS)"); ax[0].set_ylabel("basıklık")
    ax[0].set_title("1797_B_21: pencere başına sağlam z ve basıklık")
    i_ = int(np.argmax(z_))
    ax[1].plot(np.arange(PENCERE) / FS * 1000, P_[i_], lw=.6, color="#d1495b", label=f"en yüksek z={z_[i_]:.1f}")
    ax[1].plot(np.arange(PENCERE) / FS * 1000, P_[int(np.argmin(np.abs(z_)))], lw=.6, color="#1f5f8b", alpha=.8, label="tipik pencere (z≈0)")
    ax[1].set_xlabel("ms"); ax[1].legend(fontsize=7); ax[1].set_title("İşaretlenen pencere: bilye darbe kümesi")
    fig.tight_layout(); fig.savefig(CIK / "sekiller" / "aykiri_inceleme.png"); plt.close(fig)

    # ---- Şekil: sınıf başına ham sinyal, spektrogram, zarf spektrumu
    ornek = {s: next(k for k in kayitlar if k["sinif"] == s and k["yuk"] == 1 and
                     (s == "Normal" or "_14_" in k["ad"])) for s in SINIFLAR}
    fig, ax = plt.subplots(3, 4, figsize=(13, 7.2))
    for j, s in enumerate(SINIFLAR):
        x = sg.sosfiltfilt(SOS_GENIS, ornek[s]["x"])[: FS // 5]
        ax[0, j].plot(np.arange(len(x)) / FS * 1000, x, lw=0.5)
        ax[0, j].set_title(f"{s} — zaman (1 HP)")
        ax[0, j].set_xlabel("ms")
        f, t, S = sg.spectrogram(sg.sosfiltfilt(SOS_GENIS, ornek[s]["x"])[: FS], FS, nperseg=256, noverlap=192)
        ax[1, j].pcolormesh(t, f / 1000, 10 * np.log10(S + 1e-12), shading="auto", cmap="magma")
        ax[1, j].set_ylabel("kHz"); ax[1, j].set_title("Spektrogram (dB)")
        R = sg.sosfiltfilt(SOS_REZONANS, ornek[s]["x"][: 8 * FS])
        e = np.abs(sg.hilbert(R)); e -= e.mean()
        fe, Pe = sg.welch(e, FS, nperseg=8192)
        m = fe < 400
        ax[2, j].plot(fe[m], Pe[m], lw=0.8)
        fr = ornek[s]["rpm"] / 60
        for ad, renk in (("BPFI", "#d1495b"), ("BPFO", "#3c8d5a"), ("BSF", "#edae49")):
            ax[2, j].axvline(ORAN[ad] * fr * (2 if ad == "BSF" else 1), color=renk, ls="--", lw=0.9, label=ad if j == 0 else None)
        ax[2, j].set_title("Zarf spektrumu"); ax[2, j].set_xlabel("Hz")
    ax[2, 0].legend(fontsize=7)
    fig.tight_layout(); fig.savefig(CIK / "sekiller" / "sinyal_ornekleri.png"); plt.close(fig)

    # ---- Gürültü giderme deneyi (test yükü, her sınıftan bir kayıt, giriş SNR = +5, 0, -5 dB)
    kalite = []
    for s in SINIFLAR:
        k = next(k for k in kayitlar if k["sinif"] == s and k["yuk"] == 3 and (s == "Normal" or "_7_" in k["ad"]))
        temiz = sg.sosfiltfilt(SOS_GENIS, k["x"][: 4 * FS])
        butter_ref = sg.sosfiltfilt(SOS_REZONANS, temiz)
        dilim = slice(FS, FS + PENCERE)
        norm = lambda v: (v - v.mean()) / v.std()
        for snr_in in (5, 0, -5):
            gurultulu = gurultu_ekle(temiz, snr_in, rng)
            # (referans, çıktı) çiftleri; Butterworth bant içi referansla kıyaslanır
            yontem = {
                "Gürültülü (işlemsiz)": (temiz, gurultulu),
                "Butterworth 2-5 kHz (bant içi)": (butter_ref, sg.sosfiltfilt(SOS_REZONANS, gurultulu)),
                "Dalgacık VisuShrink": (temiz, dalgacik_gurultu_giderme(gurultulu)),
                "Dalgacık BayesShrink": (temiz, denoise_wavelet(gurultulu, method="BayesShrink", mode="soft",
                                                                 wavelet="db8", rescale_sigma=True)),
                "Wiener (n=15)": (temiz, sg.wiener(gurultulu, mysize=15)),
            }
            for ad, (ref, cikis) in yontem.items():
                kalite.append(dict(sinif=s, SNR_giris_dB=snr_in, yontem=ad, SNR_cikis_dB=snr_db(ref, cikis),
                                   spektral_yakinsama=spektral_yakinsama(ref, cikis),
                                   DTW=dtw(norm(ref[dilim]), norm(cikis[dilim]))))
    kalite = pd.DataFrame(kalite)
    kalite.round(3).to_csv(CIK / "tablolar" / "sinyal_kalitesi.csv", index=False)
    ort = kalite.groupby(["yontem", "SNR_giris_dB"]).mean(numeric_only=True).reset_index()
    fig, ax = plt.subplots(1, 3, figsize=(12.5, 3.4))
    for ad, gr in ort.groupby("yontem", sort=False):
        for a, m in zip(ax, ("SNR_cikis_dB", "spektral_yakinsama", "DTW")):
            a.plot(gr.SNR_giris_dB, gr[m], marker="o", label=ad)
    for a, m in zip(ax, ("Çıkış SNR (dB) ↑", "Spektral yakınsama ↓", "DTW mesafesi ↓")):
        a.set_xlabel("giriş SNR (dB)"); a.set_title(m)
    ax[0].plot([-5, 5], [-5, 5], "k:", lw=0.8)
    ax[2].legend(fontsize=7)
    fig.tight_layout(); fig.savefig(CIK / "sekiller" / "gurultu_giderme.png"); plt.close(fig)

    # ---- Sınıflandırma veri kümeleri
    parca = veri_kur(kayitlar)
    Xtr_f, ytr = birlestir(parca["egitim"])
    Xva_f, yva = birlestir(parca["dogrulama"])
    Xte_f, yte = birlestir(parca["test"])
    Xtr_r, _ = birlestir(parca["egitim"], oznitelik=False)
    Xva_r, _ = birlestir(parca["dogrulama"], oznitelik=False)
    Xte_r, _ = birlestir(parca["test"], oznitelik=False)
    boyut = dict(egitim=len(ytr), dogrulama=len(yva), test=len(yte),
                 sinif_dagilimi_egitim=np.bincount(ytr).tolist(), sinif_dagilimi_test=np.bincount(yte).tolist())

    sonuc, tahminler = {}, {}
    rf = RandomForestClassifier(n_estimators=400, min_samples_leaf=2, class_weight="balanced",
                                n_jobs=-1, random_state=TOHUM).fit(Xtr_f, ytr)
    svm = make_pipeline(StandardScaler(), SVC(C=8, gamma="scale", class_weight="balanced",
                                              random_state=TOHUM)).fit(Xtr_f, ytr)
    t1 = time.time()
    cnn = CNNSiniflayici().fit(Xtr_r, ytr, Xva_r, yva)
    sure_cnn = time.time() - t1
    cnn_g = CNNSiniflayici(gurultu_artirma=True).fit(Xtr_r, ytr, Xva_r, yva)
    for ad, model, Xte in (("Random Forest (öznitelik)", rf, Xte_f), ("SVM-RBF (öznitelik)", svm, Xte_f),
                           ("1D-CNN (ham dalga)", cnn, Xte_r),
                           ("1D-CNN + gürültü artırma", cnn_g, Xte_r)):
        p = model.predict(Xte)
        tahminler[ad] = p
        sonuc[ad] = dict(makro_F1=f1_score(yte, p, average="macro"),
                         dogruluk=float((p == yte).mean()),
                         sinif_F1=dict(zip(SINIFLAR, f1_score(yte, p, average=None))))

    # ---- Gürültü altında sağlamlık: test pencerelerine 0 dB beyaz gürültü
    Xte_n = np.vstack([gurultu_ekle(P, 0, rng) for P, *_ in parca["test"]])
    Xte_n_f = np.vstack([oznitelik_cikar(gurultu_ekle(P, 0, np.random.default_rng(TOHUM + i)), rpm)
                         for i, (P, _, rpm, _) in enumerate(parca["test"])])
    sonuc["Random Forest (öznitelik)"]["makro_F1_0dB"] = f1_score(yte, rf.predict(Xte_n_f), average="macro")
    sonuc["SVM-RBF (öznitelik)"]["makro_F1_0dB"] = f1_score(yte, svm.predict(Xte_n_f), average="macro")
    sonuc["1D-CNN (ham dalga)"]["makro_F1_0dB"] = f1_score(yte, cnn.predict(Xte_n), average="macro")
    sonuc["1D-CNN + gürültü artırma"]["makro_F1_0dB"] = f1_score(yte, cnn_g.predict(Xte_n), average="macro")
    # gürültülü testte önce rezonans dışı bileşenleri atan geniş bant filtre tekrar uygulanırsa?
    Xte_nf = sg.sosfiltfilt(SOS_GENIS, Xte_n, axis=1)
    sonuc["1D-CNN + gürültü artırma"]["makro_F1_0dB_yeniden_filtre"] = f1_score(yte, cnn_g.predict(Xte_nf), average="macro")

    # ---- Karışıklık matrisleri
    fig, ax = plt.subplots(1, 4, figsize=(15, 3.6))
    for a, (ad, p) in zip(ax, tahminler.items()):
        cm = confusion_matrix(yte, p, normalize="true")
        a.imshow(cm, cmap="Blues", vmin=0, vmax=1)
        for i in range(4):
            for j in range(4):
                a.text(j, i, f"{cm[i, j]:.2f}", ha="center", va="center", fontsize=8,
                       color="white" if cm[i, j] > .6 else "black")
        a.set_xticks(range(4), SINIFLAR); a.set_yticks(range(4), SINIFLAR)
        a.set_title(f"{ad}\nmakro-F1={sonuc[ad]['makro_F1']:.3f}"); a.set_xlabel("tahmin"); a.grid(False)
    ax[0].set_ylabel("gerçek")
    fig.tight_layout(); fig.savefig(CIK / "sekiller" / "karisiklik.png"); plt.close(fig)

    # ---- Öznitelik önemi. RF testte kusursuz ve öznitelikler çok yedekli (aynı bilgi FFT, dalgacık
    # ve zaman özniteliklerinde tekrar ediyor); tekil permütasyon bu yüzden ~0 çıkar. Üç tamamlayıcı bakış:
    #   (i) Gini (MDI), (ii) TreeSHAP ortalama |SHAP|, (iii) GRUP permütasyonu (aile bazında birlikte karıştırma)
    import shap
    perm = permutation_importance(rf, Xte_f, yte, scoring="f1_macro", n_repeats=5, random_state=TOHUM, n_jobs=-1)
    alt = np.random.default_rng(TOHUM).choice(len(Xte_f), 300, replace=False)
    sv = shap.TreeExplainer(rf).shap_values(Xte_f[alt])
    sv = np.stack(sv, -1) if isinstance(sv, list) else sv          # (n, öznitelik, sınıf)
    shap_ort = np.abs(sv).mean(axis=(0, 2))
    onem = pd.DataFrame(dict(oznitelik=OZNITELIK_ADLARI, gini=rf.feature_importances_, ort_mutlak_SHAP=shap_ort,
                             permutasyon=perm.importances_mean))
    onem.sort_values("ort_mutlak_SHAP", ascending=False).round(5).to_csv(CIK / "tablolar" / "oznitelik_onemi.csv", index=False)
    aileler = {"Zaman istatistikleri": ZAMAN_ADLARI, "FFT bantları": FFT_ADLARI,
               "Dalgacık paketi": WP_ADLARI, "Zarf (BPFI/BPFO/BSF)": ZARF_ADLARI}
    grup_perm = {}
    for ad, sutunlar in aileler.items():
        j = [OZNITELIK_ADLARI.index(c) for c in sutunlar]
        kayip = []
        for r in range(5):
            Xp = Xte_f.copy()
            Xp[:, j] = Xp[np.random.default_rng(TOHUM + r).permutation(len(Xp))][:, j]
            kayip.append(1 - f1_score(yte, rf.predict(Xp), average="macro"))
        grup_perm[ad] = float(np.mean(kayip))
    # tek aile BIRAKILINCA (diğer üçü karıştırılınca) kalan performans: ailenin tek başına yeterliliği
    tek_basina = {}
    for ad, sutunlar in aileler.items():
        j = [OZNITELIK_ADLARI.index(c) for c in OZNITELIK_ADLARI if c not in sutunlar]
        Xp = Xte_f.copy(); Xp[:, j] = Xp[np.random.default_rng(TOHUM).permutation(len(Xp))][:, j]
        tek_basina[ad] = float(f1_score(yte, rf.predict(Xp), average="macro"))

    # CNN için frekans bandı örtme (occlusion): test penceresinin FFT'sinde bir bandı sıfırla
    def band_ort(X, a, b):
        F = np.fft.rfft(X, axis=1)
        F[:, (_frek >= a) & (_frek < b)] = 0
        return np.fft.irfft(F, n=PENCERE, axis=1)

    kenar16 = np.linspace(0, FS / 2, 17)
    taban = sonuc["1D-CNN (ham dalga)"]["makro_F1"]
    cnn_bant = [taban - f1_score(yte, cnn.predict(band_ort(Xte_r, a, b)), average="macro")
                for a, b in zip(kenar16[:-1], kenar16[1:])]
    rf_bant = [onem.loc[onem.oznitelik.isin(FFT_ADLARI[2 * i:2 * i + 2]), "ort_mutlak_SHAP"].sum() for i in range(16)]

    fig, ax = plt.subplots(1, 3, figsize=(15, 4.2), gridspec_kw=dict(width_ratios=[1.1, 1.3, 0.9]))
    ilk = onem.sort_values("ort_mutlak_SHAP").tail(15)
    ax[0].barh(ilk.oznitelik, ilk.ort_mutlak_SHAP, color="#1f5f8b", label="ort. |SHAP|")
    ax[0].barh(ilk.oznitelik, ilk.gini, color="#edae49", height=0.35, label="Gini (MDI)")
    ax[0].set_title("RF — ilk 15 öznitelik (TreeSHAP & Gini)"); ax[0].legend(fontsize=8)
    merkez = (kenar16[:-1] + kenar16[1:]) / 2 / 1000
    ax[1].bar(merkez - 0.08, np.array(cnn_bant) / max(np.max(np.abs(cnn_bant)), 1e-9), width=0.16,
              label="1D-CNN: bant örtme F1 kaybı (normalize)", color="#d1495b")
    ax[1].bar(merkez + 0.08, np.array(rf_bant) / max(rf_bant), width=0.16,
              label="RF: FFT bandı ort.|SHAP| (normalize)", color="#1f5f8b")
    ax[1].set_xlabel("frekans bandı merkezi (kHz)"); ax[1].set_ylabel("göreli önem")
    ax[1].set_title("Hangi frekans bantları karar verdirici?"); ax[1].legend(fontsize=8)
    ax[2].barh(list(tek_basina), list(tek_basina.values()), color="#3c8d5a")
    ax[2].set_xlim(0, 1.05); ax[2].set_title("Yalnız bu aile bilgi taşırken\nRF makro-F1 (diğerleri karıştırıldı)")
    fig.tight_layout(); fig.savefig(CIK / "sekiller" / "oznitelik_onemi.png"); plt.close(fig)

    # ---- McNemar testi: RF ve CNN aynı test pencerelerinde farklı hata yapıyor mu?
    from scipy.stats import binomtest
    rf_d = tahminler["Random Forest (öznitelik)"] == yte
    cnn_d = tahminler["1D-CNN (ham dalga)"] == yte
    b01, b10 = int((rf_d & ~cnn_d).sum()), int((~rf_d & cnn_d).sum())
    mcnemar = dict(RF_dogru_CNN_yanlis=b01, RF_yanlis_CNN_dogru=b10,
                   p=binomtest(b01, b01 + b10, 0.5).pvalue if b01 + b10 else 1.0)

    # ---- Hata analizi: test kaydı (kusur çapı) bazında doğruluk ve hataların nereye gittiği
    ana_aykiri = pd.DataFrame([a for a in AYKIRI_KAYIT if a["test_yuku"] == 3])
    kayit_adi = np.concatenate([np.full(len(yy), ad) for _, yy, _, ad in parca["test"]])
    rf_n = rf.predict(Xte_n_f)
    satirlar = []
    for ad in dict.fromkeys(kayit_adi):
        m = kayit_adi == ad
        satir = dict(kayit=ad, sinif=SINIFLAR[yte[m][0]], kusur_capi_inc=("—" if "Normal" in ad else f"0.{int(ad.split('_')[2]):03d}"),
                     pencere=int(m.sum()))
        for kisa, p in (("RF", tahminler["Random Forest (öznitelik)"]), ("CNN", tahminler["1D-CNN (ham dalga)"]),
                        ("CNN_gurultu_art", tahminler["1D-CNN + gürültü artırma"]), ("RF_0dB", rf_n)):
            satir[f"{kisa}_dogruluk"] = float((p[m] == yte[m]).mean())
            yanlis = p[m][p[m] != yte[m]]
            satir[f"{kisa}_hatalar"] = ", ".join(f"{SINIFLAR[c]}:{n}" for c, n in zip(*np.unique(yanlis, return_counts=True))) or "—"
        satirlar.append(satir)
    hata_tab = pd.DataFrame(satirlar)
    hata_tab.round(4).to_csv(CIK / "tablolar" / "hata_analizi.csv", index=False)
    # CNN'in yanlış ve doğru kararlarındaki güven (en yüksek softmax olasılığı)
    P_cnn = cnn.predict_proba(Xte_r)
    guven = dict(dogru_ortalama=float(P_cnn.max(1)[P_cnn.argmax(1) == yte].mean()),
                 yanlis_ortalama=float(P_cnn.max(1)[P_cnn.argmax(1) != yte].mean()) if (P_cnn.argmax(1) != yte).any() else None,
                 yanlis_sayisi=int((P_cnn.argmax(1) != yte).sum()))
    fig, ax = plt.subplots(1, 2, figsize=(12.5, 3.6))
    x_ = np.arange(len(hata_tab))
    for i, (kisa, et) in enumerate((("RF", "Random Forest"), ("CNN", "1D-CNN"), ("CNN_gurultu_art", "1D-CNN + gürültü art."))):
        ax[0].bar(x_ + (i - 1) * 0.27, hata_tab[f"{kisa}_dogruluk"], width=0.27, label=et)
    ax[1].bar(x_, hata_tab["RF_0dB_dogruluk"], color="#1f5f8b")
    etiket = [r.kayit.replace("1730_", "").replace("_DE12", "").replace("OR@6", "OR") for r in hata_tab.itertuples()]
    for a, bas in ((ax[0], "Temiz test: kayıt bazında doğruluk"), (ax[1], "0 dB gürültü: Random Forest kayıt bazında doğruluk")):
        a.set_xticks(x_, etiket, rotation=45, ha="right", fontsize=8); a.set_ylim(0, 1.05); a.set_title(bas)
    ax[0].legend(fontsize=7, loc="lower left"); ax[0].set_ylabel("doğruluk")
    fig.tight_layout(); fig.savefig(CIK / "sekiller" / "hata_analizi.png"); plt.close(fig)
    print(hata_tab[["kayit", "RF_dogruluk", "CNN_dogruluk", "CNN_hatalar", "CNN_gurultu_art_dogruluk", "RF_0dB_dogruluk", "RF_0dB_hatalar"]].to_string())

    # ---- Birini-dışarıda-bırak yük çapraz doğrulaması (leave-one-load-out, 4 kat)
    lolo = []
    for test_yuk in (0, 1, 2, 3):
        eg = tuple(k for k in (0, 1, 2, 3) if k != test_yuk)
        pr = veri_kur(kayitlar, egitim_yukleri=eg, test_yuku=test_yuk)
        Xa, ya = birlestir(pr["egitim"]); Xt_, yt_ = birlestir(pr["test"])
        Xar, _ = birlestir(pr["egitim"], oznitelik=False); Xvr, yv_ = birlestir(pr["dogrulama"], oznitelik=False)
        Xtr_, _ = birlestir(pr["test"], oznitelik=False)
        rng_k = np.random.default_rng(TOHUM + test_yuk)
        Xt_n = np.vstack([gurultu_ekle(P, 0, rng_k) for P, *_ in pr["test"]])
        Xt_nf = np.vstack([oznitelik_cikar(gurultu_ekle(P, 0, np.random.default_rng(TOHUM + 100 * test_yuk + i)), rpm)
                           for i, (P, _, rpm, _) in enumerate(pr["test"])])
        m_rf = RandomForestClassifier(n_estimators=400, min_samples_leaf=2, class_weight="balanced",
                                      n_jobs=-1, random_state=TOHUM).fit(Xa, ya)
        m_svm = make_pipeline(StandardScaler(), SVC(C=8, gamma="scale", class_weight="balanced",
                                                    random_state=TOHUM)).fit(Xa, ya)
        m_cnn = CNNSiniflayici().fit(Xar, ya, Xvr, yv_)
        m_cnng = CNNSiniflayici(gurultu_artirma=True).fit(Xar, ya, Xvr, yv_)
        for ad, m, Xc_, Xn_ in (("Random Forest (öznitelik)", m_rf, Xt_, Xt_nf), ("SVM-RBF (öznitelik)", m_svm, Xt_, Xt_nf),
                                ("1D-CNN (ham dalga)", m_cnn, Xtr_, Xt_n), ("1D-CNN + gürültü artırma", m_cnng, Xtr_, Xt_n)):
            lolo.append(dict(test_yuku_HP=test_yuk, model=ad, makro_F1=f1_score(yt_, m.predict(Xc_), average="macro"),
                             makro_F1_0dB=f1_score(yt_, m.predict(Xn_), average="macro")))
        print("  LOLO test yükü", test_yuk, "tamam", flush=True)
    lolo = pd.DataFrame(lolo)
    lolo.round(4).to_csv(CIK / "tablolar" / "lolo.csv", index=False)
    lolo_ozet = lolo.groupby("model", sort=False)[["makro_F1", "makro_F1_0dB"]].agg(["mean", "std", "min"]).round(4)
    lolo_ozet.to_csv(CIK / "tablolar" / "lolo_ozet.csv")
    print(lolo_ozet)
    lolo_ciz(lolo)

    # CNN öğrenme eğrisi
    g = np.array(cnn.gecmis)
    fig, a = plt.subplots(figsize=(5.5, 3))
    a.plot(g[:, 0], g[:, 1], label="eğitim kaybı"); a2 = a.twinx()
    a2.plot(g[:, 0], g[:, 2], color="#d1495b", label="doğrulama makro-F1"); a2.grid(False)
    a.set_xlabel("dönem"); a.set_ylabel("kayıp"); a2.set_ylabel("F1")
    fig.legend(loc="center right", fontsize=8); fig.tight_layout()
    fig.savefig(CIK / "sekiller" / "cnn_ogrenme.png"); plt.close(fig)

    json_yaz(dict(boyut=boyut, sonuc=sonuc, mcnemar_RF_CNN=mcnemar,
                  veri_kalitesi=dict(toplam_eksik_ornek=int(kalite_tab.eksik_ornek.sum()),
                                     max_kirpilma_orani=float(kalite_tab.kirpilma_orani.max()),
                                     max_sabit_dizi=int(kalite_tab.en_uzun_sabit_dizi.max())),
                  aykiri_pencere=dict(esik_z=AYKIRI_ESIK, egitim_pencere=int(ana_aykiri.pencere.sum()),
                                      cikarilan=int(ana_aykiri.aykiri.sum()),
                                      yuksek_enerjili_tutulan=int(ana_aykiri.yuksek_enerjili_tutulan.sum()),
                                      kayit_bazinda=ana_aykiri[(ana_aykiri.aykiri > 0) | (ana_aykiri.yuksek_enerjili_tutulan > 0)].to_dict("records")),
                  hata_analizi=hata_tab.round(4).to_dict("records"), cnn_guven=guven,
                  lolo=lolo.round(4).to_dict("records"), grup_permutasyon_F1_kaybi=grup_perm, aile_tek_basina_F1=tek_basina,
                  shap_ilk10=onem.set_index("oznitelik").ort_mutlak_SHAP.nlargest(10).round(4).to_dict(), cnn_bant_kaybi=dict(zip([f"{a:.0f}-{b:.0f}" for a, b in zip(kenar16[:-1], kenar16[1:])], cnn_bant)),
                  sinyal_kalitesi_ortalama=kalite.groupby(["yontem", "SNR_giris_dB"]).mean(numeric_only=True).round(3).reset_index().to_dict("records"),
                  cnn_egitim_suresi_s=sure_cnn, toplam_sure_s=time.time() - t0,
                  rapor_rf=classification_report(yte, tahminler["Random Forest (öznitelik)"], target_names=SINIFLAR, output_dict=True)),
             CIK / "sonuclar.json")
    print(pd.DataFrame({k: {m: v[m] for m in ("makro_F1", "dogruluk", "makro_F1_0dB")} for k, v in sonuc.items()}).T.round(4))
    print(kalite.groupby(["yontem", "SNR_giris_dB"]).mean(numeric_only=True).round(3))
    print(f"süre: {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
