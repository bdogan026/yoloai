"""plate.py — Plaka bolgesi -> AYRI OCR -> normalize -> resmi regex dogrulama.

Akis: YOLO plaka kutusunu kirp -> (gerekirse buyut) -> OCR ile metin ->
schema.normalize_plate ile bosluk/ASCII normalize + resmi regex kontrolu.
Regex disindaki sonuc "tespit edilemedi" sayilir -> "". Esik altindaki OCR
sonuclari da bos gecilir.

OCR motoru EasyOCR (offline): model_storage_directory image'a gomulu klasore
isaret eder ve download_enabled=False ile calisma aninda indirme kapatilir.
"""
from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np

from src.detection.detector import Detection
from src.schema import normalize_plate
from src.utils import clamp_box, get_logger, select_device

LOG = get_logger()


class PlateReader:
    def __init__(self, cfg: Dict[str, Any]) -> None:
        self.cfg = cfg
        det = cfg.get("detection", {}) or {}
        self.plate_class: str = str(det.get("plate_class", "plaka"))
        p = cfg.get("plate_ocr", {}) or {}
        self.enabled: bool = bool(p.get("enabled", True))
        self.engine: str = str(p.get("engine", "easyocr")).lower()
        self.languages: List[str] = list(p.get("languages", ["en"]))
        self.min_conf: float = float(p.get("min_confidence", 0.30))
        self.upscale_h: int = int(p.get("upscale_min_height", 48))
        self.regex: str = str(p.get("regex", ""))
        self.model_dir: Optional[str] = (cfg.get("paths", {}) or {}).get("ocr_model_dir")
        self.device = select_device(cfg)
        self._reader = None
        self._init_engine()

        # En iyi plaka adayini kareler boyunca sakla
        self.best_text: str = ""
        self.best_conf: float = 0.0

    def _init_engine(self) -> None:
        if not self.enabled:
            LOG.info("Plaka OCR config'te kapali; plaka okunmayacak (hafif yol).")
            return
        if self.engine != "easyocr":
            LOG.warning("Bilinmeyen OCR motoru '%s'; plaka okunmayacak.", self.engine)
            return
        try:
            import easyocr  # lazy import
            self._reader = easyocr.Reader(
                self.languages,
                gpu=(self.device == "cuda"),
                model_storage_directory=self.model_dir,
                download_enabled=False,   # OFFLINE: calisma aninda indirme YOK
                verbose=False,
            )
            LOG.info("OCR (EasyOCR) yuklendi | dir=%s | gpu=%s",
                     self.model_dir, self.device == "cuda")
        except Exception as exc:  # gurbuzluk: OCR yoksa plaka bos kalir, cokme yok
            LOG.error("OCR yuklenemedi (%s); plaka okunamayacak.", exc)
            self._reader = None

    @property
    def ready(self) -> bool:
        return self._reader is not None

    def plate_detections(self, dets: List[Detection]) -> List[Detection]:
        return [d for d in dets if d.cls_name == self.plate_class]

    def read_from_frame(self, frame_bgr: np.ndarray, dets: List[Detection]
                        ) -> Tuple[str, float]:
        """Karedeki plaka kutu(lar)indan en guvenilir gecerli plakayi oku.

        Doner: (gecerli_plaka_or_bos, conf). En iyi sonucu iceride biriktirir.
        """
        plates = self.plate_detections(dets)
        if not plates or not self.ready:
            return "", 0.0
        # En buyuk/guvenilir plaka kutusunu sec
        plates.sort(key=lambda d: d.conf, reverse=True)
        h, w = frame_bgr.shape[:2]
        for pd in plates:
            x1, y1, x2, y2 = clamp_box(pd.box, w, h)
            crop = frame_bgr[y1:y2, x1:x2]
            text, conf = self._ocr_crop(crop)
            valid = normalize_plate(text, self.regex)
            if valid and conf >= self.min_conf:
                if conf > self.best_conf:
                    self.best_text, self.best_conf = valid, conf
                return valid, conf
        return "", 0.0

    def read_crop(self, crop_bgr: np.ndarray) -> Tuple[str, float]:
        """Verilen plaka kirpintisini oku (SAHI/bolgesel yol icin)."""
        text, conf = self._ocr_crop(crop_bgr)
        valid = normalize_plate(text, self.regex)
        if valid and conf >= self.min_conf:
            if conf > self.best_conf:
                self.best_text, self.best_conf = valid, conf
            return valid, conf
        return "", 0.0

    def _ocr_crop(self, crop_bgr: np.ndarray) -> Tuple[str, float]:
        if crop_bgr is None or crop_bgr.size == 0 or not self.ready:
            return "", 0.0
        img = self._prep(crop_bgr)
        try:
            # detail=1 -> [ (bbox, text, conf), ... ]
            res = self._reader.readtext(img, detail=1, paragraph=False)
        except Exception as exc:
            LOG.debug("OCR readtext hatasi: %s", exc)
            return "", 0.0
        if not res:
            return "", 0.0
        # Plaka tek satir: tum parcalari birlestir, conf'lari ortala
        texts, confs = [], []
        for item in res:
            try:
                _, t, cf = item
            except Exception:
                continue
            texts.append(str(t))
            confs.append(float(cf))
        if not texts:
            return "", 0.0
        text = "".join(texts)
        conf = float(np.mean(confs)) if confs else 0.0
        return text, conf

    def _prep(self, crop_bgr: np.ndarray) -> np.ndarray:
        """OCR oncesi kirpintiyi buyut + gri + kontrast."""
        h = crop_bgr.shape[0]
        if h < self.upscale_h and h > 0:
            scale = self.upscale_h / h
            crop_bgr = cv2.resize(crop_bgr, (0, 0), fx=scale, fy=scale,
                                  interpolation=cv2.INTER_CUBIC)
        gray = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2GRAY)
        gray = cv2.bilateralFilter(gray, 5, 50, 50)
        return gray

    def best(self) -> Tuple[str, float]:
        return self.best_text, self.best_conf
