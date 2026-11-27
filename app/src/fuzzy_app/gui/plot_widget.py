"""Reusable matplotlib widget: canvas plus navigation toolbar."""

from __future__ import annotations

from typing import Any

import numpy as np
from matplotlib.axes import Axes
from matplotlib.backends import backend_qt
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg, NavigationToolbar2QT
from matplotlib.figure import Figure
from PySide6.QtWidgets import QVBoxLayout, QWidget


def _keep_pixel_ratio(self: backend_qt.FigureCanvasQT) -> None:
    """Leave the canvas at device pixel ratio 1.

    matplotlib re-reads ``devicePixelRatioF()`` on show and on screen changes. On Wayland with
    fractional scaling (Ubuntu 26.04, PySide6 6.12, matplotlib 3.11) that path segfaults while the
    main window is shown. Canvases stay at ratio 1: plots are a little softer on HiDPI screens.
    """


# Workaround, remove when the matplotlib/PySide6 combination no longer crashes on show.
backend_qt.FigureCanvasQT._update_pixel_ratio = _keep_pixel_ratio


class PlotWidget(QWidget):
    """A Figure with a navigation toolbar."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.figure = Figure(figsize=(5, 3.5), layout="constrained")
        self.canvas = FigureCanvasQTAgg(self.figure)
        self.toolbar = NavigationToolbar2QT(self.canvas, self)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(self.toolbar)
        layout.addWidget(self.canvas)

    def reset(self) -> Axes:
        """Clear the figure and return a fresh single Axes."""
        self.figure.clear()
        return self.figure.add_subplot(111)

    def draw(self) -> None:
        """Redraw the canvas."""
        self.canvas.draw_idle()

    def empty(self, text: str = "Нет данных") -> None:
        """Show a placeholder message."""
        ax = self.reset()
        ax.text(0.5, 0.5, text, ha="center", va="center", transform=ax.transAxes)
        ax.set_axis_off()
        self.draw()


def points(fuzzy: Any) -> tuple[np.ndarray, np.ndarray]:
    """(xs, mus) of any fuzzy number returned by the service."""
    d = fuzzy.to_discrete()
    return d.xs, d.mus


def draw_membership(ax: Axes, fuzzy: Any, label: str, color: str, marker: str = "o", alpha: float = 1.0) -> None:
    """Draw a membership function as stems, markers and a thin line."""
    xs, mus = points(fuzzy)
    ax.vlines(xs, 0, mus, color=color, alpha=0.35 * alpha, linewidth=1)
    ax.plot(xs, mus, marker=marker, color=color, linewidth=1, markersize=5, label=label, alpha=alpha)


def cluster_colors(k: int) -> list[Any]:
    """k distinguishable colors."""
    from matplotlib import colormaps

    cmap = colormaps["tab10" if k <= 10 else "tab20"]
    return [cmap(i % cmap.N) for i in range(k)]
