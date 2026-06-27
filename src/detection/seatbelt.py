"""seatbelt.py — emniyet_kemeri_ihlali tespiti.

Iki desteklenen model semasi (config'den):
  * present_classes: kemer TAKILI sinifi (orn. "emniyet_kemeri")
  * absent_classes : (opsiyonel) kemer TAKILMAMIS sinifi

Mantik: surucu govde bolgesinde (verilen ROI) kemer TAKILI tespiti yoksa
veya dogrudan TAKILMAMIS tespiti varsa -> emniyet_kemeri_ihlali olay adayi.
"""
from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

from src.detection.detector import Detection
from src.schema import KATEGORI_SOFOR_EYLEMI
from src.utils import iou


class SeatbeltChecker:
    def __init__(self, cfg: Dict[str, Any]) -> None:
        s = (cfg.get("detection", {}) or {}).get("seatbelt", {}) or {}
        self.present: List[str] = list(s.get("present_classes", []) or [])
        self.absent: List[str] = list(s.get("absent_classes", []) or [])

    def check(self, dets: List[Detection],
              driver_box: Optional[Tuple[float, float, float, float]]
              ) -> Optional[Dict[str, Any]]:
        """Surucu kutusuna gore kemer ihlali olay adayi (yoksa None)."""
        if driver_box is None:
            return None

        # Dogrudan "takilmamis" sinifi varsa onu kullan
        for d in dets:
            if d.cls_name in self.absent and iou(d.box, driver_box) > 0.1:
                return {
                    "kategori": KATEGORI_SOFOR_EYLEMI,
                    "etiket": "emniyet_kemeri_ihlali",
                    "confidence_score": d.conf,
                    "box": d.box,
                }

        # present_classes tanimliysa: surucu bolgesinde kemer TAKILI yoksa ihlal
        if self.present:
            belt_present = any(
                d.cls_name in self.present and iou(d.box, driver_box) > 0.1
                for d in dets
            )
            if not belt_present:
                return {
                    "kategori": KATEGORI_SOFOR_EYLEMI,
                    "etiket": "emniyet_kemeri_ihlali",
                    # kanit yoklugu -> orta-dusuk guven (debounce ile pekisir)
                    "confidence_score": 0.5,
                    "box": driver_box,
                }
        return None
