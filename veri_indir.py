"""
Ham verileri data/raw/ altına indirir.

Her veri setinin ASIL kaynağı yorumlarda belirtilmiştir. İndirme için,
erişim kolaylığı nedeniyle aynı dosyaların GitHub üzerindeki birebir
kopyaları kullanılır (dosyalar değiştirilmemiştir; sadece barındırma yeri farklı).

Kullanım:  python veri_indir.py
"""
import sys
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HAM = Path(__file__).resolve().parent / "data" / "raw"
GH = "https://raw.githubusercontent.com"


def _indir(url: str, hedef: Path) -> None:
    if hedef.exists() and hedef.stat().st_size > 0:
        return
    hedef.parent.mkdir(parents=True, exist_ok=True)
    with urllib.request.urlopen(url, timeout=120) as r:
        hedef.write_bytes(r.read())


def sinyal():
    # Asıl kaynak: Case Western Reserve Univ. Bearing Data Center (.mat)
    # Kopya: srigas/CWRU_Bearing_NumPy (.npz, aynı ölçümler)
    isler = []
    for rpm in (1797, 1772, 1750, 1730):
        adlar = [f"{rpm}_Normal"] + [
            f"{rpm}_{c}_{d}_DE12" for c in ("IR", "B", "OR@6") for d in (7, 14, 21)
        ]
        for ad in adlar:
            url = f"{GH}/srigas/CWRU_Bearing_NumPy/main/Data/{rpm}%20RPM/{ad.replace('@', '%40')}.npz"
            isler.append((url, HAM / "cwru" / f"{ad}.npz"))
    with ThreadPoolExecutor(8) as ex:
        list(ex.map(lambda a: _indir(*a), isler))


MODULLER = dict(sinyal=sinyal)

if __name__ == "__main__":
    secim = sys.argv[1:] or list(MODULLER)
    for m in secim:
        print(f"[indir] {m} ...", flush=True)
        MODULLER[m]()
    print("tamam")
