"""Page 5: visualization of clustering results."""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
from matplotlib.axes import Axes
from PySide6.QtCore import QEvent, Qt, QTimer, Signal
from PySide6.QtGui import QKeyEvent
from PySide6.QtWidgets import (
    QComboBox,
    QDoubleSpinBox,
    QGridLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QPushButton,
    QSlider,
    QTableView,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

from fuzzy_app.gui.models import PandasModel
from fuzzy_app.gui.pages.base import BasePage, reload_combo
from fuzzy_app.gui.pages.clustering_page import SUMMARY_HEADERS
from fuzzy_app.gui.plot_widget import PlotWidget, cluster_colors
from fuzzy_app.service import FILTER_FIELDS, ClusteringView, FuzzyWorkspaceService, ObjectFilter

TAB_TITLES = ["μ объектов", "Медоиды", "α-срезы", "Диаграмма параметров", "Матрица расстояний", "Статистика"]
#: precision of each filter field: decimals of the threshold label and of the range limits
DECIMALS = {"width": 0, "power_norm": 3}
#: slider resolution: positions 0..SLIDER_STEPS across the data range of a field
SLIDER_STEPS = 1000
#: redraw delay after a filter or α change, ms (typing, spin arrows and the slider fire in bursts)
DEBOUNCE_MS = 250
def cut_text(lo: float, hi: float) -> str:
    """An α-cut written out as a set of integers, e.g. {6, 7, 8, 9}."""
    return "{" + ", ".join(f"{k:g}" for k in range(int(lo), int(hi) + 1)) + "}"


#: label every row of the α-cut chart up to this many objects
MAX_ROW_LABELS = 40


class FilterPanel(QGroupBox):
    """Two thresholds (sliders) on the μ-based characteristics of :data:`FILTER_FIELDS` plus an id substring.

    A slider sets the lower bound of its field: only objects with the value at or above the threshold stay.
    Off (collapsed) by default.
    """

    TITLE = "Фильтр величин"

    changed = Signal()

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(self.TITLE, parent)
        self.setCheckable(True)
        self.setChecked(False)
        self.sliders: dict[str, QSlider] = {}
        self.value_labels: dict[str, QLabel] = {}
        self._limits: dict[str, tuple[float, float]] = {}
        self.body = QWidget()
        self.body.setVisible(False)
        outer = QVBoxLayout(self)
        outer.setContentsMargins(6, 0, 6, 0)
        outer.addWidget(self.body)
        grid = QGridLayout(self.body)
        grid.setContentsMargins(0, 0, 0, 0)
        for row, (name, title) in enumerate(FILTER_FIELDS.items()):
            slider = QSlider(Qt.Orientation.Horizontal)
            slider.setRange(0, SLIDER_STEPS)
            slider.valueChanged.connect(lambda _pos, n=name: self._slider_moved(n))
            label = QLabel()
            label.setMinimumWidth(80)
            self.sliders[name] = slider
            self.value_labels[name] = label
            grid.addWidget(QLabel(f"{title}, порог ≥"), row, 0)
            grid.addWidget(slider, row, 1)
            grid.addWidget(label, row, 2)
        self.id_edit = QLineEdit()
        self.id_edit.setPlaceholderText("часть id")
        self.id_edit.setClearButtonEnabled(True)
        self.id_edit.textChanged.connect(self.changed)
        self.reset_button = QPushButton("Сбросить")
        self.reset_button.clicked.connect(self.reset)
        bottom = QHBoxLayout()
        bottom.addWidget(QLabel("id содержит:"))
        bottom.addWidget(self.id_edit, 1)
        bottom.addWidget(self.reset_button)
        grid.addLayout(bottom, len(FILTER_FIELDS), 0, 1, 3)
        self.toggled.connect(self.body.setVisible)
        self.toggled.connect(self.changed)

    # Keys a field inside leaves unhandled bubble up here, and a checkable QGroupBox (in event(), not
    # keyPressEvent) toggles on the platform's button-press keys — on GNOME/Wayland Enter as well, so
    # Enter in a spin box switched the filter off. Only the box's own check box may react to them.
    _TOGGLE_KEYS = (Qt.Key.Key_Return, Qt.Key.Key_Enter, Qt.Key.Key_Space, Qt.Key.Key_Select)

    def event(self, event: QEvent) -> bool:
        if (
            event.type() in (QEvent.Type.KeyPress, QEvent.Type.KeyRelease)
            and isinstance(event, QKeyEvent)
            and event.key() in self._TOGGLE_KEYS
            and not self.hasFocus()
        ):
            event.accept()
            return True
        return super().event(event)

    def set_count(self, shown: int | None, total: int = 0) -> None:
        """Show "shown of total" in the title (None clears it)."""
        self.setTitle(self.TITLE if shown is None else f"{self.TITLE} — показано {shown} из {total}")

    def threshold(self, name: str) -> float:
        """Lower bound of a field from its slider position, rounded to the field's precision."""
        a, b = self._limits.get(name, (0.0, 0.0))
        return round(a + (b - a) * self.sliders[name].value() / SLIDER_STEPS, DECIMALS[name])

    def _refresh_labels(self) -> None:
        for name, label in self.value_labels.items():
            label.setText(f"{self.threshold(name):.{DECIMALS[name]}f}")

    def _slider_moved(self, name: str) -> None:
        self._refresh_labels()
        self.changed.emit()

    def set_frame(self, df: pd.DataFrame) -> None:
        """Fit every slider to the data and reset the filter to "everything"."""
        self._limits = {}
        for name in FILTER_FIELDS:
            col = df[name].to_numpy(dtype=float) if name in df else np.array([])
            col = col[np.isfinite(col)]
            scale = 10.0 ** DECIMALS[name]
            # round outwards so that the extreme objects stay inside the range
            a = math.floor(col.min() * scale) / scale if col.size else 0.0
            b = math.ceil(col.max() * scale) / scale if col.size else 0.0
            self._limits[name] = (a, b)
        self.reset()

    def reset(self) -> None:
        """Thresholds back to "everything", id substring cleared."""
        for slider in self.sliders.values():
            slider.blockSignals(True)
            slider.setValue(0)
            slider.blockSignals(False)
        self._refresh_labels()
        self.id_edit.blockSignals(True)
        self.id_edit.clear()
        self.id_edit.blockSignals(False)
        self.changed.emit()

    def object_filter(self, clusters: list[int] | None) -> ObjectFilter:
        """The filter to pass to the service; sliders at zero are left out."""
        if not self.isChecked():
            return ObjectFilter(clusters=clusters)
        ranges = {}
        for name, slider in self.sliders.items():
            if slider.value() > 0:
                ranges[name] = (self.threshold(name), self._limits.get(name, (0.0, 0.0))[1])
        return ObjectFilter(ranges=ranges, clusters=clusters, id_contains=self.id_edit.text())


class VisualizationPage(BasePage):
    """Result selector, cluster/parameter filter, α level and six visualization tabs."""

    def __init__(self, service: FuzzyWorkspaceService, parent: QWidget | None = None) -> None:
        super().__init__(service, parent)
        self.result_combo = QComboBox()
        self.cluster_combo = QComboBox()
        self.alpha_spin = QDoubleSpinBox()
        self.alpha_spin.setRange(0.01, 1.0)
        self.alpha_spin.setSingleStep(0.05)
        self.alpha_spin.setDecimals(2)
        self.alpha_spin.setValue(0.5)
        self.alpha_slider = QSlider(Qt.Orientation.Horizontal)
        self.alpha_slider.setRange(1, 100)
        self.alpha_slider.setValue(50)
        self.alpha_slider.setMaximumWidth(220)
        self.alpha_slider.valueChanged.connect(lambda v: self.alpha_spin.setValue(v / 100))
        self.alpha_spin.valueChanged.connect(self._alpha_changed)
        self.result_combo.currentIndexChanged.connect(self._result_changed)
        self.cluster_combo.currentIndexChanged.connect(self._schedule_filter)
        top = QHBoxLayout()
        top.addWidget(QLabel("Результат:"))
        top.addWidget(self.result_combo, 1)
        top.addWidget(QLabel("Кластер:"))
        top.addWidget(self.cluster_combo)
        top.addWidget(QLabel("α:"))
        top.addWidget(self.alpha_spin)
        top.addWidget(self.alpha_slider)
        self.filter_panel = FilterPanel()
        self.filter_panel.changed.connect(self._schedule_filter)

        self.membership_plot = PlotWidget()
        self.medoids_plot = PlotWidget()
        self.alpha_plot = PlotWidget()
        self.alpha_label = QLabel("Щёлкните по строке, чтобы увидеть α-срез объекта")
        alpha_tab = QWidget()
        al = QVBoxLayout(alpha_tab)
        al.addWidget(self.alpha_plot, 1)
        al.addWidget(self.alpha_label)
        self.scatter_plot = PlotWidget()
        self.axes_combo = QComboBox()
        self.axes_combo.addItem("n – p", "np")
        self.axes_combo.addItem("центр np – ширина σ", "center")
        self.axes_combo.currentIndexChanged.connect(self._draw_scatter)
        scatter = QWidget()
        sl = QVBoxLayout(scatter)
        sa = QHBoxLayout()
        sa.addWidget(QLabel("Оси:"))
        sa.addWidget(self.axes_combo)
        sa.addStretch(1)
        sl.addLayout(sa)
        sl.addWidget(self.scatter_plot, 1)
        self.heatmap_plot = PlotWidget()
        self.heat_label = QLabel("Щёлкните по ячейке тепловой карты")
        heat = QWidget()
        hl = QVBoxLayout(heat)
        hl.addWidget(self.heatmap_plot, 1)
        hl.addWidget(self.heat_label)
        self.stats_view = QTableView()
        self.stats_model = PandasModel(headers=SUMMARY_HEADERS)
        self.stats_view.setModel(self.stats_model)
        self.stats_view.horizontalHeader().setStretchLastSection(True)

        self.tabs = QTabWidget()
        for w, title in zip(
            (self.membership_plot, self.medoids_plot, alpha_tab, scatter, heat, self.stats_view), TAB_TITLES
        ):
            self.tabs.addTab(w, title)
        self.heatmap_plot.canvas.mpl_connect("button_press_event", self._on_heat_click)
        self.alpha_plot.canvas.mpl_connect("button_press_event", self._on_alpha_click)

        self._filter_timer = QTimer(self)
        self._filter_timer.setSingleShot(True)
        self._filter_timer.setInterval(DEBOUNCE_MS)
        self._filter_timer.timeout.connect(self._apply_filter)
        self._alpha_timer = QTimer(self)
        self._alpha_timer.setSingleShot(True)
        self._alpha_timer.setInterval(DEBOUNCE_MS)
        self._alpha_timer.timeout.connect(self._draw_alpha_dependent)

        root = QVBoxLayout(self)
        root.addLayout(top)
        root.addWidget(self.filter_panel)
        root.addWidget(self.tabs, 1)
        self._view: ClusteringView | None = None
        self._mask = np.array([], dtype=bool)
        self._order = np.array([], dtype=int)
        self._alpha_rows = np.array([], dtype=int)
        self._cuts = pd.DataFrame()
        self.refresh()

    # ---- state ----
    def refresh(self) -> None:
        reload_combo(self.result_combo, [(k, k) for k in self.service.list_clusterings()])
        self._result_changed()

    @property
    def alpha(self) -> float:
        """Current α level."""
        return float(self.alpha_spin.value())

    def _result_changed(self) -> None:
        key = self.result_combo.currentData()
        r = self.service.get_clustering(key) if key is not None else None
        self._view = r.value if r is not None and r.ok else None
        k = 0 if self._view is None else len(self._view.result.medoid_indices)
        reload_combo(self.cluster_combo, [(-1, "все")] + [(j, f"кластер {j}") for j in range(k)])
        params = self.service.object_parameters(self._view.key).value if self._view is not None else None
        self.filter_panel.blockSignals(True)
        self.filter_panel.set_frame(params if params is not None else pd.DataFrame())
        self.filter_panel.blockSignals(False)
        self._apply_filter()

    def _selected_clusters(self) -> list[int] | None:
        sel = self.cluster_combo.currentData()
        return None if sel is None or sel < 0 else [int(sel)]

    def _schedule_filter(self) -> None:
        self._filter_timer.start()

    def _apply_filter(self) -> None:
        """Recompute the visible objects and redraw everything."""
        self._filter_timer.stop()
        v = self._view
        if v is None:
            self._mask = np.array([], dtype=bool)
            self.filter_panel.set_count(None)
        else:
            r = self.service.filter_objects(v.key, self.filter_panel.object_filter(self._selected_clusters()))
            self._mask = r.value if r.ok else np.ones(len(v.result.labels), dtype=bool)
            self.filter_panel.set_count(int(self._mask.sum()), len(self._mask))
        self._draw_all()

    def _alpha_changed(self, value: float) -> None:
        self.alpha_slider.blockSignals(True)
        self.alpha_slider.setValue(round(value * 100))
        self.alpha_slider.blockSignals(False)
        self._alpha_timer.start()

    def _shown_medoids(self) -> list[int]:
        """Clusters whose medoid is drawn: those passing the cluster selector."""
        if self._view is None:
            return []
        sel = self._selected_clusters()
        return [j for j in range(len(self._view.result.medoid_indices)) if sel is None or j in sel]

    # ---- drawing ----
    def _draw_all(self) -> None:
        self._draw_scatter()
        self._draw_heatmap()
        self._draw_alpha_dependent()
        if self._view is None:
            self.stats_model.set_frame(pd.DataFrame())
        else:
            self.stats_model.set_frame(self.service.clustering_summary(self._view.key).value)

    def _draw_alpha_dependent(self) -> None:
        self._alpha_timer.stop()
        v = self._view
        r = self.service.alpha_cuts(v.key, self.alpha) if v is not None else None
        self._cuts = r.value if r is not None and r.ok else pd.DataFrame()
        self._draw_membership()
        self._draw_medoids()
        self._draw_alpha_cuts()

    def _draw_alpha_level(self, ax: Axes, medoids: list[int]) -> None:
        """Dashed line at μ = α and, below the axis, the α-cut of every listed medoid as a bar."""
        v = self._view
        assert v is not None
        a = self.alpha
        colors = cluster_colors(len(v.result.medoid_indices))
        ax.axhline(a, color="black", linestyle="--", linewidth=1, label=f"α = {a:.2f}")
        step = 0.05
        for row, j in enumerate(medoids):
            m = int(v.result.medoid_indices[j])
            lo, hi = self._cuts.at[m, "lo"], self._cuts.at[m, "hi"]
            y = -step * (row + 1)
            ax.hlines(y, lo - 0.3, hi + 0.3, color=colors[j], linewidth=5, alpha=0.8)
            ax.vlines([lo, hi], y, a, color=colors[j], linestyle=":", linewidth=1)
        ax.set_ylim(-step * (len(medoids) + 1), 1.05)
        ax.set_yticks(np.linspace(0.0, 1.0, 6))

    def _draw_membership(self) -> None:
        v = self._view
        if v is None:
            self.membership_plot.empty("Нет результата кластеризации")
            return
        res, items = v.result, v.dataset.items
        colors = cluster_colors(len(res.medoid_indices))
        sel = self._selected_clusters()
        ax = self.membership_plot.reset()
        for i in np.flatnonzero(self._mask):
            xs, mus = items[i].distribution()
            ax.plot(xs, mus, color=colors[int(res.labels[i])], alpha=0.12, linewidth=1)
        medoids = self._shown_medoids()
        for j in medoids:
            m = int(res.medoid_indices[j])
            xs, mus = items[m].distribution()
            lo, hi = self._cuts.at[m, "lo"], self._cuts.at[m, "hi"]
            ax.plot(xs, mus, color=colors[j], linewidth=2.8,
                    label=f"медоид {j}: {res.ids[m]}, α-срез {cut_text(lo, hi)}")
        self._draw_alpha_level(ax, medoids)
        ax.set_xlabel("k")
        ax.set_ylabel("μ(k)")
        title = "Функции принадлежности" + ("" if sel is None else f" кластера {sel[0]}")
        ax.set_title(f"{title}: {int(self._mask.sum())} из {len(self._mask)}; полосы под осью — α-срезы медоидов")
        ax.legend(fontsize=8)
        ax.grid(alpha=0.3)
        self.membership_plot.draw()

    def _draw_medoids(self) -> None:
        v = self._view
        if v is None:
            self.medoids_plot.empty("Нет результата кластеризации")
            return
        res = v.result
        a = self.alpha
        colors = cluster_colors(len(res.medoid_indices))
        ax = self.medoids_plot.reset()
        medoids = list(range(len(res.medoid_indices)))
        for j in medoids:
            m = int(res.medoid_indices[j])
            f = v.dataset.items[m]
            xs, mus = f.distribution()
            inside = mus >= a
            lo, hi, size = self._cuts.at[m, "lo"], self._cuts.at[m, "hi"], self._cuts.at[m, "size"]
            ax.plot(xs, mus, "-", color=colors[j], linewidth=1.2,
                    label=f"{j}: {res.ids[m]} (n={f.n}, p={f.p:.2f}); α-срез {cut_text(lo, hi)} ({size} т.)")
            ax.plot(xs[inside], mus[inside], "o", markersize=5, color=colors[j])
            ax.plot(xs[~inside], mus[~inside], "o", markersize=4, color=colors[j], markerfacecolor="none")
        self._draw_alpha_level(ax, medoids)
        ax.set_xlabel("k")
        ax.set_ylabel("μ(k)")
        ax.set_title("Медоиды кластеров; закрашены точки α-среза, полосы под осью — сам α-срез")
        ax.legend(fontsize=8)
        ax.grid(alpha=0.3)
        self.medoids_plot.draw()

    def _draw_alpha_cuts(self) -> None:
        v = self._view
        if v is None:
            self._alpha_rows = np.array([], dtype=int)
            self.alpha_plot.empty("Нет результата кластеризации")
            return
        idx = np.flatnonzero(self._mask)
        if idx.size == 0:
            self._alpha_rows = idx
            self.alpha_plot.empty("Нет величин, удовлетворяющих фильтру")
            return
        res, cuts = v.result, self._cuts
        lo, hi = cuts["lo"].to_numpy(), cuts["hi"].to_numpy()
        self._alpha_rows = idx[np.lexsort((hi[idx], lo[idx], res.labels[idx]))]
        rows = self._alpha_rows
        y = np.arange(rows.size)
        colors = cluster_colors(len(res.medoid_indices))
        is_medoid = np.zeros(len(res.labels), dtype=bool)
        is_medoid[np.asarray(res.medoid_indices, dtype=int)] = True
        width = 3.0 if rows.size <= 60 else 1.5
        ax = self.alpha_plot.reset()
        for j in range(len(res.medoid_indices)):
            sel = res.labels[rows] == j
            if not sel.any():
                continue
            r = rows[sel]
            # ±0.3 so that a one-point cut is still visible
            ax.hlines(y[sel], lo[r] - 0.3, hi[r] + 0.3, color=colors[j], linewidth=width,
                      label=f"кластер {j} ({int(sel.sum())})")
        med = is_medoid[rows]
        if med.any():
            r = rows[med]
            ax.scatter((lo[r] + hi[r]) / 2, y[med], s=160, marker="*", color=[colors[int(res.labels[i])] for i in r],
                       edgecolors="black", linewidths=1.2, zorder=5, label="медоид")
        if rows.size <= MAX_ROW_LABELS:
            ax.set_yticks(y, [res.ids[i] for i in rows], fontsize=7)
        else:
            ax.set_yticks([])
        ax.set_ylim(rows.size - 0.5, -0.5)
        ax.set_xlabel("k")
        ax.set_ylabel("объект")
        ax.set_title(f"α-срезы {{k : μ(k) ≥ {self.alpha:.2f}}}: {rows.size} величин, по кластерам")
        ax.legend(fontsize=8, loc="lower right")
        ax.grid(alpha=0.3, axis="x")
        self.alpha_plot.draw()

    def _draw_scatter(self) -> None:
        v = self._view
        if v is None:
            self.scatter_plot.empty("Нет результата кластеризации")
            return
        res = v.result
        n = np.array([f.n for f in v.dataset.items])
        p = np.array([f.p for f in v.dataset.items])
        if self.axes_combo.currentData() == "center":
            # The shape of μ depends only on these two: objects on one hyperbola p = c/n coincide here.
            x, y, xlabel, ylabel = n * p, np.sqrt(n * p * (1 - p)), "центр np", "ширина σ = √(np(1−p))"
        else:
            x, y, xlabel, ylabel = n, p, "n", "p"
        colors = cluster_colors(len(res.medoid_indices))
        markers = "osv^<>Dp*hX"
        mask = self._mask
        ax = self.scatter_plot.reset()
        hidden = ~mask
        if hidden.any():
            ax.scatter(x[hidden], y[hidden], s=10, color="lightgrey", label=f"скрыто фильтром ({int(hidden.sum())})")
        for j in self._shown_medoids():
            m = int(res.medoid_indices[j])
            sel = (res.labels == j) & mask
            ax.scatter(x[sel], y[sel], s=22, color=colors[j], marker=markers[j % len(markers)], alpha=0.75,
                       label=f"кластер {j} ({int(sel.sum())})")
            ax.scatter([x[m]], [y[m]], s=260, marker="*", color=colors[j], edgecolors="black",
                       linewidths=1.6, zorder=5)
        ax.set_xlabel(xlabel)
        ax.set_ylabel(ylabel)
        ax.set_title("Параметры объектов; звёзды — медоиды")
        ax.legend(fontsize=8)
        ax.grid(alpha=0.3)
        self.scatter_plot.draw()

    def _draw_heatmap(self) -> None:
        v = self._view
        idx = np.flatnonzero(self._mask)
        if v is None or idx.size == 0:
            self.heatmap_plot.empty("Нет результата кластеризации" if v is None else "Нет величин, удовлетворяющих фильтру")
            self._order = np.array([], dtype=int)
            return
        res = v.result
        # Within a cluster: nearest to the medoid first, so objects that overlap no medoid
        # gather in a bright strip at the end of the block instead of interleaving.
        to_medoid = res.distance_matrix[np.arange(len(res.labels)), res.medoid_indices[res.labels]]
        self._order = idx[np.lexsort((to_medoid[idx], res.labels[idx]))]
        D = res.distance_matrix[np.ix_(self._order, self._order)]
        ax = self.heatmap_plot.reset()
        im = ax.imshow(D, cmap="viridis", interpolation="nearest", aspect="equal")
        self.heatmap_plot.figure.colorbar(im, ax=ax, label="расстояние")
        sizes = np.bincount(res.labels[self._order], minlength=len(res.medoid_indices))
        for b in np.unique(np.cumsum(sizes)[:-1]):
            if 0 < b < self._order.size:
                ax.axhline(b - 0.5, color="white", linewidth=0.8)
                ax.axvline(b - 0.5, color="white", linewidth=0.8)
        ax.set_title("Матрица расстояний (по кластерам, внутри — по удалённости от медоида)")
        ax.set_xlabel("объект")
        ax.set_ylabel("объект")
        self.heatmap_plot.draw()

    # ---- clicks ----
    def _on_heat_click(self, event) -> None:  # type: ignore[no-untyped-def]
        v = self._view
        if v is None or event.inaxes is None or event.xdata is None or event.ydata is None:
            return
        n = len(self._order)
        i, j = int(round(event.ydata)), int(round(event.xdata))
        if not (0 <= i < n and 0 <= j < n):
            return
        a, b = int(self._order[i]), int(self._order[j])
        ids, items = v.result.ids, v.dataset.items
        d = v.result.distance_matrix[a, b]
        self.heat_label.setText(
            f"{ids[a]} – {ids[b]}: d = {d:.4f}    "
            f"{ids[a]}: n={items[a].n}, p={items[a].p:.3f}, кластер {int(v.result.labels[a])};  "
            f"{ids[b]}: n={items[b].n}, p={items[b].p:.3f}, кластер {int(v.result.labels[b])}"
        )

    def _on_alpha_click(self, event) -> None:  # type: ignore[no-untyped-def]
        v = self._view
        if v is None or event.inaxes is None or event.ydata is None:
            return
        row = int(round(event.ydata))
        if not 0 <= row < len(self._alpha_rows):
            return
        i = int(self._alpha_rows[row])
        f, c = v.dataset.items[i], self._cuts.iloc[i]
        self.alpha_label.setText(
            f"{v.result.ids[i]}: n={f.n}, p={f.p:.3f}, кластер {int(v.result.labels[i])};  "
            f"α-срез при α = {self.alpha:.2f}: {cut_text(c['lo'], c['hi'])}, точек {int(c['size'])}"
        )
