"""Stats window: today, trend, when, where, what, during. Encouraging, never a score."""
from __future__ import annotations

import sys
import time
from datetime import datetime

import numpy as np
import pyqtgraph as pg
from PySide6.QtCore import Qt
from PySide6.QtWidgets import (QApplication, QButtonGroup, QFileDialog, QFrame, QGridLayout,
                               QHBoxLayout, QLabel, QMessageBox, QPushButton, QScrollArea,
                               QVBoxLayout, QWidget)

from . import stats
from .config import BEHAVIOR_LABELS, Settings
from .storage import Storage, sample_db_path
from .ui_common import ACCENT, MUTED, STYLESHEET, make_icon

pg.setConfigOptions(antialias=True, background="w", foreground="#374151")
DAYS = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]


def _card(title: str, sub: str = "") -> tuple[QFrame, QVBoxLayout]:
    f = QFrame(objectName="card")
    lay = QVBoxLayout(f)
    lay.setContentsMargins(14, 12, 14, 12)
    t = QLabel(title)
    t.setStyleSheet("font-weight: 600; font-size: 11pt;")
    lay.addWidget(t)
    if sub:
        s = QLabel(sub, objectName="subtitle")
        s.setWordWrap(True)
        lay.addWidget(s)
    return f, lay


def _stat(value: str, label: str) -> QWidget:
    w = QWidget()
    lay = QVBoxLayout(w)
    lay.setContentsMargins(0, 0, 0, 0)
    v = QLabel(value, objectName="bigNumber")
    lab = QLabel(label, objectName="subtitle")
    lab.setWordWrap(True)
    lay.addWidget(v)
    lay.addWidget(lab)
    return w


def _hbar(items: list[tuple[str, int]], height: int = 180) -> pg.PlotWidget:
    pw = pg.PlotWidget()
    pw.setFixedHeight(height)
    pw.setMenuEnabled(False)
    pw.setMouseEnabled(False, False)
    pw.hideButtons()
    if not items:
        t = pg.TextItem("No data yet", color=MUTED, anchor=(0.5, 0.5))
        pw.addItem(t)
        pw.hideAxis("left")
        pw.hideAxis("bottom")
        return pw
    labels = [k for k, _ in items][::-1]
    vals = [v for _, v in items][::-1]
    y = np.arange(len(vals))
    pw.addItem(pg.BarGraphItem(x0=0, y=y, height=0.6, width=vals, brush=pg.mkBrush(ACCENT), pen=None))
    ax = pw.getAxis("left")
    ax.setTicks([[(i, s) for i, s in enumerate(labels)]])
    ax.setWidth(150)
    ax.setStyle(hideOverlappingLabels=False)
    pw.setYRange(-0.6, len(vals) - 0.4)
    pw.setXRange(0, max(vals) * 1.1)
    return pw


class Dashboard(QWidget):
    def __init__(self, settings: Settings, storage: Storage):
        super().__init__()
        self.settings = settings
        self.real_storage = storage
        self.setWindowTitle("NoAcne - Your patterns")
        self.setWindowIcon(make_icon())
        self.setStyleSheet(STYLESHEET)
        self.resize(980, 760)
        self.days = 7
        outer = QVBoxLayout(self)
        head = QHBoxLayout()
        title = QLabel("Your patterns", objectName="title")
        head.addWidget(title)
        head.addStretch()
        self.btn_refresh = QPushButton("Refresh")
        self.btn_export = QPushButton("Export CSV…")
        self.btn_export.setToolTip("Save your episodes as a spreadsheet, e.g. to share with a therapist.")
        head.addWidget(self.btn_refresh)
        head.addWidget(self.btn_export)
        outer.addLayout(head)
        self.banner = QLabel("", objectName="banner")
        self.banner.setWordWrap(True)
        outer.addWidget(self.banner)
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.NoFrame)
        self.body = QWidget()
        self.grid = QGridLayout(self.body)
        self.grid.setSpacing(12)
        scroll.setWidget(self.body)
        outer.addWidget(scroll, 1)
        self.btn_refresh.clicked.connect(self.refresh)
        self.btn_export.clicked.connect(self.export_csv)
        self.refresh()

    # ----------------------------------------------------------------- data
    def storage(self) -> tuple[Storage, bool]:
        if self.settings.show_sample_data and sample_db_path().exists():
            return Storage(sample_db_path()), True
        return self.real_storage, False

    def refresh(self) -> None:
        st, sample = self.storage()
        eps = st.episodes()
        if sample:
            st.close()
        self.banner.setVisible(sample)
        self.banner.setText("Showing SAMPLE DATA (a made-up week for demos). Your real data is "
                            "kept separately. Turn this off in Settings > Privacy.")
        while self.grid.count():
            w = self.grid.takeAt(0).widget()
            if w:
                w.deleteLater()
        now = datetime.fromtimestamp(max([time.time()] + [e["end_ts"] for e in eps])) if sample else datetime.now()
        self._today(eps, now)
        self._trend(eps, now)
        self._heat(eps)
        self._where_what(eps)

    def _today(self, eps, now) -> None:
        s = stats.today_summary(eps, now)
        card, lay = _card("Today")
        row = QHBoxLayout()
        row.addWidget(_stat(str(s["episodes"]), "moments noticed"))
        mins = s["minutes"]
        row.addWidget(_stat(f"{mins:.1f}" if 0 < mins < 10 else f"{mins:.0f}", "minutes in total"))
        row.addWidget(_stat(f"{s['ended_after_nudge']}/{s['nudged']}" if s["nudged"] else "-",
                            "stopped within 10 s of a nudge"))
        lay.addLayout(row)
        cmp = stats.week_comparison(eps, now)
        msg = QLabel(cmp or "No moments logged yet. NoAcne is watching out for you in the background.")
        msg.setWordWrap(True)
        msg.setStyleSheet("color: #3BA776; font-size: 11pt;")
        lay.addWidget(msg)
        self.grid.addWidget(card, 0, 0, 1, 2)

    def _trend(self, eps, now) -> None:
        card, lay = _card("Trend", "Moments per day")
        row = QHBoxLayout()
        grp = QButtonGroup(card)
        for d in (7, 30):
            b = QPushButton(f"{d} days")
            b.setCheckable(True)
            b.setChecked(d == self.days)
            grp.addButton(b)
            b.clicked.connect(lambda _=False, d=d: (setattr(self, "days", d), self.refresh()))
            row.addWidget(b)
        row.addStretch()
        lay.addLayout(row)
        dates, counts = stats.daily_counts(eps, self.days, now)
        pw = pg.PlotWidget()
        pw.setFixedHeight(200)
        pw.setMenuEnabled(False)
        pw.setMouseEnabled(False, False)
        pw.hideButtons()
        x = np.arange(len(counts))
        pw.addItem(pg.BarGraphItem(x=x, height=counts, width=0.7, brush=pg.mkBrush(ACCENT), pen=None))
        step = 1 if self.days <= 7 else 5
        fmt = "%a" if self.days <= 7 else "%d %b"
        pw.getAxis("bottom").setTicks([[(i, d.strftime(fmt)) for i, d in enumerate(dates) if i % step == 0
                                        or i == len(dates) - 1]])
        pw.setYRange(0, max(counts + [1]) * 1.15)
        lay.addWidget(pw)
        self.grid.addWidget(card, 1, 0, 1, 2)

    def _heat(self, eps) -> None:
        card, lay = _card("When", "Hour of day by day of week. Darker means more moments.")
        m = stats.heatmap(eps)
        pw = pg.PlotWidget()
        pw.setFixedHeight(220)
        pw.setMenuEnabled(False)
        pw.setMouseEnabled(False, False)
        pw.hideButtons()
        img = pg.ImageItem(m.T.astype(float))  # x = hour, y = weekday
        cmap = pg.ColorMap([0, 1], [(245, 247, 250), (60, 110, 220)])
        img.setLookupTable(cmap.getLookupTable(nPts=256))
        img.setLevels([0, max(1, m.max())])
        pw.addItem(img)
        pw.getAxis("left").setTicks([[(i + 0.5, d) for i, d in enumerate(DAYS)]])
        pw.getAxis("bottom").setTicks([[(h + 0.5, f"{h:02d}") for h in range(0, 24, 3)]])
        pw.invertY(True)
        pw.setXRange(0, 24, padding=0)
        pw.setYRange(0, 7, padding=0)
        lay.addWidget(pw)
        self.grid.addWidget(card, 2, 0, 1, 2)

    def _where_what(self, eps) -> None:
        card, lay = _card("Where", "Face region")
        regions = [(k.replace("_", " "), v) for k, v in stats.by_key(eps, "region")]
        lay.addWidget(_hbar(regions))
        self.grid.addWidget(card, 3, 0)
        card, lay = _card("What", "Behavior")
        what = [(BEHAVIOR_LABELS.get(k, k), v) for k, v in stats.by_key(eps, "behavior")]
        lay.addWidget(_hbar(what))
        self.grid.addWidget(card, 3, 1)
        if self.settings.log_active_app or any(e.get("active_app") for e in eps):
            card, lay = _card("During", "Which app was in front (only logged because you opted in)")
            lay.addWidget(_hbar(stats.by_key(eps, "active_app")[:8]))
            self.grid.addWidget(card, 4, 0, 1, 2)

    def export_csv(self) -> None:
        path, _ = QFileDialog.getSaveFileName(self, "Export episodes", "noacne_episodes.csv", "CSV (*.csv)")
        if not path:
            return
        st, sample = self.storage()
        n = st.export_csv(path)
        if sample:
            st.close()
        QMessageBox.information(self, "Exported", f"Saved {n} episodes to\n{path}")


def main() -> None:
    app = QApplication.instance() or QApplication(sys.argv)
    d = Dashboard(Settings.load(), Storage())
    d.show()
    sys.exit(app.exec())


if __name__ == "__main__":
    main()
