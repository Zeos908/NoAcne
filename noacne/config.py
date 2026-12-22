"""Defaults, tuning constants, and user settings (JSON in the user config dir)."""
from __future__ import annotations

import json
import os
from dataclasses import asdict, dataclass, field, fields
from pathlib import Path

from platformdirs import user_config_dir, user_data_dir

APP_NAME = "NoAcne"
APP_VERSION = "0.1.0"
TLC_URL = "https://www.bfrb.org"

PACKAGE_DIR = Path(__file__).resolve().parent
ASSETS_DIR = PACKAGE_DIR / "assets"


def project_root() -> Path:
    # PyInstaller puts bundled data next to the executable (sys._MEIPASS).
    import sys
    base = getattr(sys, "_MEIPASS", None)
    return Path(base) if base else PACKAGE_DIR.parent


def models_dir() -> Path:
    return Path(os.environ.get("NOACNE_MODELS_DIR", project_root() / "models"))


def config_dir() -> Path:
    p = Path(os.environ.get("NOACNE_CONFIG_DIR", user_config_dir(APP_NAME, appauthor=False)))
    p.mkdir(parents=True, exist_ok=True)
    return p


def data_dir() -> Path:
    p = Path(os.environ.get("NOACNE_DATA_DIR", user_data_dir(APP_NAME, appauthor=False)))
    p.mkdir(parents=True, exist_ok=True)
    return p


BFRB_BEHAVIORS = ("picking", "nail_biting", "hair")
ALL_BEHAVIORS = (*BFRB_BEHAVIORS, "face_touch")
# Default alert thresholds (lower = more sensitive). Nail biting starts more
# sensitive (slider at 75 instead of 50).
DEFAULT_THRESHOLDS = {"nail_biting": 0.6}
BEHAVIOR_LABELS = {
    "picking": "Skin picking",
    "nail_biting": "Nail biting",
    "hair": "Hair pulling / twirling",
    "face_touch": "Face touching",
}


@dataclass
class Tuning:
    """Detection constants. Every value here is a starting point. (tune)"""
    idle_fps: float = 5.0
    active_fps: float = 15.0
    active_dist: float = 0.5  # face widths; closer than this -> active fps
    near_thr: float = 0.15  # face widths; fingertip "touching" in 2D
    window_s: float = 2.0
    stride_s: float = 0.5
    face_hold_s: float = 2.0  # reuse last face while a hand occludes it
    consecutive: int = 3  # windows above threshold before an alert
    face_touch_consecutive: int = 2
    cooldown_s: float = 30.0
    face_touch_cooldown_s: float = 10.0
    escalate_after_s: float = 10.0
    episode_gap_s: float = 2.0  # quiet time that ends an episode
    face_touch_min_dwell_s: float = 1.0
    glasses_max_s: float = 1.5  # contact at bridge/temple shorter than this is ignored
    drinking_max_s: float = 3.0  # closed grip at the mouth shorter than this is ignored
    # Contact rules for nail biting and hair pulling (distances in face widths).
    lip_tip_thr: float = 0.06  # fingertip this close to the lips counts as on them
    knuckle_lip_thr: float = 0.08  # knuckle this close to the upper lip
    hair_margin: float = 0.35  # hand points this far outside the head outline (above the ears) still touch hair
    nail_min_dwell_s: float = 1.0  # lip contact must last this long (at the default sensitivity)
    hair_min_dwell_s: float = 2.0  # hair contact must last this long
    threshold_min: float = 0.5
    threshold_max: float = 0.9
    false_alarm_step: float = 0.02
    false_alarm_decay_per_day: float = 0.01
    retrain_min_samples: int = 20


@dataclass
class Settings:
    defaults_version: int = 2  # bumped when a default changes in a way load() migrates
    onboarded: bool = False
    camera_index: int = 0
    mode: str = "both"  # "bfrb" | "skin" | "both"
    behaviors: dict = field(default_factory=lambda: {b: True for b in BFRB_BEHAVIORS})
    thresholds: dict = field(default_factory=lambda: {b: DEFAULT_THRESHOLDS.get(b, 0.7) for b in ALL_BEHAVIORS})
    # Personalization: raised by false alarms, decays slowly. Added to thresholds.
    threshold_offsets: dict = field(default_factory=lambda: {b: 0.0 for b in ALL_BEHAVIORS})
    last_false_alarm_ts: float = 0.0
    last_offset_decay_ts: float = 0.0
    alert_glow: bool = True
    alert_sound: bool = True
    sound_volume: float = 0.4
    alert_notification: bool = False
    alert_competing: bool = False
    feedback_card: bool = True
    glow_color: str = "#a4ac86"  # Forest Canopy olive
    focus_enabled: bool = False
    focus_days: list = field(default_factory=lambda: [0, 1, 2, 3, 4])  # Mon=0
    focus_start: str = "09:00"
    focus_end: str = "23:00"
    log_active_app: bool = False
    start_with_windows: bool = False
    use_classifier: bool = True
    pose_fallback: bool = True  # body pose model finds hands on top of the head
    show_sample_data: bool = False

    # ---------------------------------------------------------------- helpers
    def bfrb_enabled(self) -> set[str]:
        if self.mode == "skin":
            return set()
        return {b for b in BFRB_BEHAVIORS if self.behaviors.get(b, True)}

    def face_touch_enabled(self) -> bool:
        return self.mode in ("skin", "both")

    def threshold(self, behavior: str, tuning: Tuning | None = None) -> float:
        t = tuning or Tuning()
        base = float(self.thresholds.get(behavior, 0.7))
        off = float(self.threshold_offsets.get(behavior, 0.0))
        return max(t.threshold_min, min(t.threshold_max, base + off))

    # ------------------------------------------------------------------- I/O
    @classmethod
    def path(cls) -> Path:
        return config_dir() / "settings.json"

    @classmethod
    def load(cls) -> "Settings":
        s = cls()
        try:
            raw = json.loads(cls.path().read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return s
        known = {f.name for f in fields(cls)}
        for k, v in raw.items():
            if k in known:
                cur = getattr(s, k)
                if isinstance(cur, dict) and isinstance(v, dict):
                    cur.update(v)  # keep defaults for keys added later
                else:
                    setattr(s, k, v)
        if str(s.glow_color).lower() == "#7fb7ff":  # old default (before the Forest Canopy theme)
            s.glow_color = cls.glow_color
        if int(raw.get("defaults_version", 1)) < 2:
            # Version 2 made nail biting more sensitive by default. Move it only
            # if it was still at the old default.
            if abs(float(s.thresholds.get("nail_biting", 0.7)) - 0.7) < 1e-6:
                s.thresholds["nail_biting"] = DEFAULT_THRESHOLDS["nail_biting"]
        s.defaults_version = cls.defaults_version
        return s

    def save(self) -> None:
        p = self.path()
        tmp = p.with_suffix(".tmp")
        tmp.write_text(json.dumps(asdict(self), indent=2), encoding="utf-8")
        tmp.replace(p)


def sensitivity_to_threshold(sensitivity: int) -> float:
    """Slider 0..100 (higher = more sensitive) -> alert threshold 0.9..0.5."""
    s = max(0, min(100, int(sensitivity)))
    return round(0.9 - 0.4 * s / 100, 3)


def threshold_to_sensitivity(threshold: float) -> int:
    return int(round((0.9 - float(threshold)) / 0.4 * 100))
