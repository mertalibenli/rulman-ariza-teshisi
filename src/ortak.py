"""
Tüm modüllerin paylaştığı küçük yardımcılar.

Burada bilinçli olarak az şey var: tohum (seed) sabitleme, klasör yolları,
sonuçları JSON'a yazma ve grafiklerin aynı görsel dilde çıkması için
tek bir stil fonksiyonu. Modüle özgü her şey kendi dosyasında durur.
"""
from __future__ import annotations

import json
import os
import random
from pathlib import Path

import numpy as np

KOK = Path(__file__).resolve().parents[1]
VERI = KOK / "data" / "raw"
CIKTI = KOK / "outputs"
TOHUM = 2300  # tüm deneylerde ortak random_state


def tohumla(tohum: int = TOHUM) -> None:
    """Python, NumPy ve (yüklüyse) PyTorch üreteçlerini aynı tohuma bağlar."""
    random.seed(tohum)
    np.random.seed(tohum)
    os.environ["PYTHONHASHSEED"] = str(tohum)
    try:
        import torch

        torch.manual_seed(tohum)
        torch.use_deterministic_algorithms(True, warn_only=True)
        torch.set_num_threads(max(1, os.cpu_count() or 1))
    except ImportError:
        pass


def cikti_klasoru(modul: str) -> Path:
    yol = CIKTI / modul
    (yol / "sekiller").mkdir(parents=True, exist_ok=True)
    (yol / "tablolar").mkdir(parents=True, exist_ok=True)
    return yol


def json_yaz(veri: dict, yol: Path) -> None:
    def _donustur(o):
        if isinstance(o, (np.floating,)):
            return float(o)
        if isinstance(o, (np.integer,)):
            return int(o)
        if isinstance(o, np.ndarray):
            return o.tolist()
        return str(o)

    yol.write_text(json.dumps(veri, indent=2, ensure_ascii=False, default=_donustur), encoding="utf-8")


def stil():
    """Rapor genelinde tutarlı, sade grafik stili."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update(
        {
            "figure.dpi": 110,
            "savefig.dpi": 160,
            "savefig.bbox": "tight",
            "font.size": 9.5,
            "axes.titlesize": 10.5,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.alpha": 0.25,
            "axes.prop_cycle": matplotlib.cycler(
                color=["#1f5f8b", "#d1495b", "#3c8d5a", "#edae49", "#6c4f9c", "#7a7a7a"]
            ),
        }
    )
    return plt
