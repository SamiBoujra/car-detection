"""Versioned inference artifacts (small JSON files, committed with the code that uses them).

calibration.json  the parameters fitted on the VALIDATION split in Phase 2 (temperatures, fusion weight,
                  adaptive threshold) + provenance: which results file and commit they come from, and the
                  SHA-256 of the two checkpoints they are valid for. Calibration fitted for other weights
                  is meaningless, so the Predictor checks the hashes at start-up.
class_map.json    index -> class name and metadata (make, body, year, country); the index order is the
                  output order of both models (categories sorted by id).
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path

SCHEMA_VERSION = 1


@dataclass(frozen=True)
class Calibration:
    t_yolo: float
    t_vit: float
    fusion_w: float
    fusion_t: float
    adaptive_tau: float
    adaptive_signal: str = "small margin"
    provenance: dict = field(default_factory=dict)
    verified_test_top1: dict = field(default_factory=dict)
    schema_version: int = SCHEMA_VERSION

    def __post_init__(self) -> None:
        for name in ("t_yolo", "t_vit", "fusion_t"):
            if not getattr(self, name) > 0:
                raise ValueError(f"{name} must be > 0")
        if not 0 <= self.fusion_w <= 1:
            raise ValueError("fusion_w must be in [0, 1]")
        if self.adaptive_signal != "small margin":
            raise ValueError(f"unsupported adaptive signal {self.adaptive_signal!r}")

    @property
    def version(self) -> str:
        """Short identifier: the first 8 characters of the hash of the parameters."""
        import hashlib
        key = json.dumps([self.t_yolo, self.t_vit, self.fusion_w, self.fusion_t, self.adaptive_tau])
        return hashlib.sha256(key.encode()).hexdigest()[:8]

    def save(self, path: str | Path) -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        Path(path).write_text(json.dumps(asdict(self), indent=2) + "\n", encoding="utf-8")

    @classmethod
    def load(cls, path: str | Path) -> "Calibration":
        d = json.loads(Path(path).read_text(encoding="utf-8"))
        if d.get("schema_version") != SCHEMA_VERSION:
            raise ValueError(f"{path}: schema_version {d.get('schema_version')} != {SCHEMA_VERSION}")
        return cls(**d)


@dataclass(frozen=True)
class ClassMap:
    classes: list[dict]          # [{"index", "id", "name", "make", "model", "body", "body_coarse", "year", "country"}]

    @property
    def names(self) -> list[str]:
        return [c["name"] for c in self.classes]

    def __len__(self) -> int:
        return len(self.classes)

    def save(self, path: str | Path) -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        Path(path).write_text(json.dumps({"schema_version": SCHEMA_VERSION, "classes": self.classes}, indent=1,
                                         ensure_ascii=False) + "\n", encoding="utf-8")

    @classmethod
    def load(cls, path: str | Path) -> "ClassMap":
        d = json.loads(Path(path).read_text(encoding="utf-8"))
        cm = cls(d["classes"])
        if [c["index"] for c in cm.classes] != list(range(len(cm))):
            raise ValueError(f"{path}: class indices must be 0..N-1 in order")
        return cm

    @classmethod
    def from_coco(cls, annotation_file: str | Path) -> "ClassMap":
        cats = sorted(json.loads(Path(annotation_file).read_text(encoding="utf-8"))["categories"], key=lambda c: c["id"])
        keys = ("id", "name", "make", "model", "body", "body_coarse", "year", "country")
        return cls([{"index": i, **{k: c.get(k) for k in keys}} for i, c in enumerate(cats)])
