"""QuantLLM desktop studio. All model work runs through the existing GUI jobs."""

from __future__ import annotations

import math
import queue
import sys
import threading
import time
from itertools import islice
from pathlib import Path

from PyQt5 import QtWidgets as W
from PyQt5.QtCore import QSignalBlocker, QSize, Qt, QTimer
from PyQt5.QtGui import QColor, QFontMetrics, QKeySequence, QPainter, QTextCursor

from .gui import (
    PRESET_QASMS,
    SAMPLING_MODES,
    SAMPLING_TIP,
    _StudioJobs,
    format_complex,
    format_duration,
    format_flex,
    format_phase_pi,
)
from .model import count_params
from .qasm import QASMExpansionError, circuit_from_qasm
from .studio_views import (
    BLUE,
    DIM,
    GOLD,
    INK,
    LILAC,
    MINT,
    RED,
    SUB,
    CircuitView,
    Combo,
    Editor,
    ReadoutChart,
    Switch,
    icon,
    short_bits,
    theme,
)
from .ui_text import LANGUAGES, ZH_CN, Message, UiLanguage, joined
from .utils import default_device, torch


def layout(parent=None, *, vertical=False, pad=(0, 0, 0, 0), gap=0):
    box = W.QVBoxLayout(parent) if vertical else W.QHBoxLayout(parent)
    box.setContentsMargins(*pad)
    box.setSpacing(gap)
    return box


def frame(name="card"):
    f = W.QFrame()
    f.setObjectName(name)
    return f


def line(vertical=False):
    f = frame("line")
    if vertical:
        f.setFixedWidth(1)
    else:
        f.setFixedHeight(1)
    return f


def label(text="", kind=""):
    item = W.QLabel(text)
    item.setTextFormat(Qt.PlainText)
    item.setObjectName(kind)
    return item


def glyph(name, color=MINT, size=18):
    item = label()
    item.setPixmap(icon(name, color, size).pixmap(QSize(size, size)))
    item.setFixedSize(size, size)
    return item


def button(text, name, action, tip="", kind="", color=SUB):
    btn = W.QPushButton(text)
    btn.setCursor(Qt.PointingHandCursor)
    btn.setObjectName(kind if text else "icon")
    if name:
        btn.setIcon(icon(name, color, 18))
        btn.setIconSize(QSize(16, 16) if text else QSize(18, 18))
    if not text:
        btn.setFixedSize(30, 30)
    if tip:
        btn.setToolTip(tip)
    btn.setAccessibleName(text or tip)
    btn.clicked.connect(action)
    btn.setAutoDefault(False)
    return btn


def heading(box, name, title):
    box.addWidget(glyph(name))
    box.addWidget(label(title, "heading"))
    box.addStretch()


def ellipsis(item, text):
    item.setToolTip(text)
    item.setText(item.fontMetrics().elidedText(text, Qt.ElideRight, max(10, item.width() - 6)))


class Metric(W.QLabel):
    """Keep the full precision visible when resizing a pane."""

    def paintEvent(self, event):
        painter = QPainter(self)
        face = self.font()
        for size in range(19, 10, -1):
            face.setPixelSize(size)
            if QFontMetrics(face).horizontalAdvance(self.text()) <= self.width():
                break
        painter.setFont(face)
        painter.setPen(QColor(MINT if self.property("primary") else INK))
        painter.drawText(self.rect(), Qt.AlignVCenter | Qt.AlignLeft, self.text())


class NumericItem(W.QTableWidgetItem):
    def __lt__(self, other):
        return self.data(Qt.UserRole) < other.data(Qt.UserRole)


class StateTable(W.QTableWidget):
    """Share extra room between numeric columns, retaining horizontal scroll on narrow panes."""

    widths = ()

    def fit_columns(self):
        available = self.viewport().width()
        extra = max(0, available - sum(self.widths))
        count = sum(bool(w) for w in self.widths)
        for i, width in enumerate(self.widths):
            if width:
                addition = extra // count
                self.setColumnWidth(i, width + addition)
                extra -= addition
                count -= 1

    def resizeEvent(self, event):
        super().resizeEvent(event)
        self.fit_columns()


COLUMNS = (
    ("bits", "Basis", 102),
    ("count", "Shots", 72),
    ("sampled_p", "Sampled", 82),
    ("llm_prob", "Model P", 85),
    ("exact_prob", "Exact P", 85),
    ("llm_mag", "Model |ψ|", 98),
    ("llm_phase", "Phase", 145),
    ("llm_amp", "Model amplitude", 190),
    ("exact_amp", "Exact amplitude", 190),
    ("exact_mag", "Exact |ψ|", 98),
    ("exact_phase", "Exact phase", 145),
)


class Studio(W.QMainWindow, _StudioJobs):
    def __init__(self, checkpoint=None, qasm_path=None):
        super().__init__()
        self.setWindowTitle("QuantLLM  ·  Quantum Studio")
        self.setWindowIcon(icon("logo", size=64))
        self.setMinimumSize(920, 640)
        screen = self.screen().availableGeometry()
        self.resize(min(1440, max(920, screen.width() - 72)), min(920, max(640, screen.height() - 95)))
        self.q = queue.Queue()
        self.sim = self.ck = self.last = None
        self.busy = ""
        self.model_path = ""
        self.pending_path = ""
        self.trained = False
        self.active_device = default_device()
        self.mode = 0
        self.revision = 0
        self.last_revision = -1
        self.model_revision = 0
        self.preview_running = False
        self.preview_requested = False
        self._skip_preview = False
        self.preview_timer = QTimer(self, singleShot=True, interval=330)
        self.preview_timer.timeout.connect(self._preview)
        self.ui = UiLanguage()
        self._build()
        self._translate_widgets(self, permanent=True)
        self._shortcuts()
        self.editor.setFocus()
        self._set_source(next(iter(PRESET_QASMS.values())), 0)
        if qasm_path:
            self._read(qasm_path)
        self.poll = QTimer(self, interval=45)
        self.poll.timeout.connect(self._poll)
        self.poll.start()
        if checkpoint and Path(checkpoint).is_file():
            self.load_model(str(checkpoint), self.active_device)
        else:
            self.new_model(self.active_device)
            if checkpoint:
                self._status("Checkpoint not found. Using an untrained model.", GOLD)

    def _build(self):
        base = frame("background")
        self.setCentralWidget(base)
        outer = layout(base, vertical=True)
        bar = frame("bar")
        top = layout(bar, pad=(22, 14, 22, 14), gap=10)
        top.addWidget(glyph("logo", size=37))
        top.addWidget(label("QuantLLM", "brand"))
        top.addSpacing(4)
        sep = line(True)
        sep.setFixedHeight(24)
        top.addWidget(sep)
        top.addSpacing(4)
        top.addWidget(label("Quantum Studio", "section"))
        top.addStretch()
        top.addWidget(label("Model", "key"))
        self.model_button = button(
            "Model", "chip", self.model_dialog, "Checkpoint and device  ·  Ctrl+M", color=MINT
        )
        self.model_button.setFixedHeight(37)
        top.addWidget(self.model_button)
        top.addWidget(button("", "help", self.help_dialog, "Studio guide  ·  F1"))
        top.addSpacing(4)
        self.run_button = button(
            " Run circuit", "run", self.run, "Run circuit  ·  Ctrl+Enter", "primary", "#0a372a"
        )
        self.run_button.setMinimumWidth(150)
        top.addWidget(self.run_button)
        outer.addWidget(bar)

        body = layout(pad=(18, 16, 18, 14))
        outer.addLayout(body, 1)
        panes = W.QSplitter(Qt.Horizontal)
        panes.setHandleWidth(14)
        panes.setChildrenCollapsible(False)
        body.addWidget(panes)
        left = W.QWidget()
        left.setMinimumWidth(313)
        left_box = layout(left, vertical=True, gap=14)
        left_box.addWidget(self._editor_panel(), 1)
        left_box.addWidget(self._settings_panel())
        panes.addWidget(left)
        self.workspace = W.QSplitter(Qt.Vertical)
        self.workspace.setChildrenCollapsible(False)
        self.workspace.setHandleWidth(14)
        self.workspace.setMinimumWidth(536)
        panes.addWidget(self.workspace)
        self.workspace.addWidget(self._circuit_panel())
        self.workspace.addWidget(self._results_panel())
        self.workspace.setSizes([220, 530])
        self.workspace.setStretchFactor(0, 0)
        self.workspace.setStretchFactor(1, 1)
        panes.setSizes([406, 932])
        self.panes = panes

        self.progress = W.QProgressBar()
        self.progress.setFixedHeight(3)
        self.progress.setTextVisible(False)
        self.progress.hide()
        outer.addWidget(self.progress)
        footer = frame("foot")
        bottom = layout(footer, pad=(20, 8, 20, 8), gap=10)
        self.dot = label("●")
        self.status = label("Ready", "key")
        self.status.setSizePolicy(W.QSizePolicy.Ignored, W.QSizePolicy.Preferred)
        self.status_text = "Ready"
        self.activity = label("", "hint")
        bottom.addWidget(self.dot)
        bottom.addWidget(self.status, 1)
        bottom.addWidget(self.activity)
        bottom.addWidget(label("Language", "key"))
        self.language = Combo(LANGUAGES)
        self.language.setSizePolicy(W.QSizePolicy.Fixed, W.QSizePolicy.Fixed)
        self.language.setFixedWidth(115)
        self.language.setAccessibleName("Language")
        self.language.setToolTip("Language / 语言")
        self.language.currentIndexChanged.connect(self._language_changed)
        bottom.addWidget(self.language)
        outer.addWidget(footer)

    def _translate_widgets(self, root, permanent=False):
        # Capture only UI labels, never editor contents, file paths or field values.
        def translate(setter, source):
            if source.lstrip() in ZH_CN:
                if permanent:
                    self.ui.bind(setter, source)
                else:
                    setter(self.ui(source))

        for widget in root.findChildren(W.QWidget):
            translate(widget.setToolTip, widget.toolTip())
            translate(widget.setAccessibleName, widget.accessibleName())
            if isinstance(widget, (W.QLabel, W.QAbstractButton)):
                translate(widget.setText, widget.text())
            elif isinstance(widget, W.QLineEdit):
                translate(widget.setPlaceholderText, widget.placeholderText())

    def _language_changed(self, index):
        self.ui.select(index)
        for combo, keys in ((self.preset, PRESET_QASMS), (self.sampling, SAMPLING_MODES)):
            with QSignalBlocker(combo):
                for i, key in enumerate(keys):
                    combo.setItemText(i, self.ui(key))
        self._source_title()
        if self.sim:
            self._render_model_info()
        self._table_text()
        ellipsis(self.status, self.ui(self.status_text))
        self.diagram.viewport().update()
        self.chart.viewport().update()

    def _editor_panel(self):
        card = frame()
        box = layout(card, vertical=True, pad=(1, 0, 1, 0))
        top = layout(pad=(16, 10, 9, 8), gap=5)
        heading(top, "editor", "Circuit editor")
        top.addWidget(button("", "search", self._show_find, "Find in circuit  ·  Ctrl+F"))
        self.open_button = button("", "open", self.open_qasm, "Open QASM  ·  Ctrl+O")
        top.addWidget(self.open_button)
        top.addWidget(button("", "save", self.save_qasm, "Save QASM as…  ·  Ctrl+S"))
        self.clear_button = button("", "clear", self.clear_source, "Clear editor  ·  Undo with Ctrl+Z")
        top.addWidget(self.clear_button)
        box.addLayout(top)
        choices = layout(pad=(14, 2, 14, 12), gap=9)
        self.preset = Combo(list(PRESET_QASMS))
        self.preset.setEditable(False)
        self.preset.setAccessibleName("Preset circuit")
        self.preset.activated[int].connect(self.choose_preset)
        choices.addWidget(self.preset, 1)
        self.validate_button = button(
            " Validate", "check", self.validate_qasm, "Validate QASM  ·  Ctrl+Shift+Enter", color=MINT
        )
        choices.addWidget(self.validate_button)
        box.addLayout(choices)
        self.search = W.QLineEdit()
        self.search.setPlaceholderText("Find in circuit   ·   Enter for next   ·   Esc to close")
        self.search.setClearButtonEnabled(True)
        self.search.hide()
        self.search.returnPressed.connect(self._find)
        box.addWidget(self.search)
        box.addWidget(line())
        self.editor = Editor()
        self.editor.setMinimumHeight(78)
        self.editor.textChanged.connect(self._edited)
        self.editor.cursorPositionChanged.connect(self._cursor_changed)
        self.editor.document().modificationChanged.connect(self._modified)
        box.addWidget(self.editor, 1)
        box.addWidget(line())
        foot = layout(pad=(15, 10, 15, 11), gap=10)
        self.syntax = label("OpenQASM 2 / 3", "key")
        self.syntax.setSizePolicy(W.QSizePolicy.Ignored, W.QSizePolicy.Preferred)
        self.cursor_info = label("Ln 1, Col 1", "hint")
        foot.addWidget(self.syntax, 1)
        foot.addWidget(self.cursor_info)
        box.addLayout(foot)
        return card

    def _settings_panel(self):
        card = frame()
        box = layout(card, vertical=True, pad=(17, 14, 17, 16), gap=11)
        top = layout(gap=8)
        heading(top, "sliders", "Run settings")
        box.addLayout(top)
        self.fields = []
        grid = W.QGridLayout()
        grid.setHorizontalSpacing(14)
        grid.setVerticalSpacing(11)
        for i, (title, value, tip) in enumerate(
            (
                ("Shots", "4096", "Number of measurement samples"),
                ("Top states", "16", "Maximum basis states shown and exported"),
                (
                    "Temperature",
                    "1.0",
                    "Sampling temperature. Lower values favor the most likely outcomes.",
                ),
                ("Seed", "42", "Random seed for shot sampling"),
            )
        ):
            col = layout(vertical=True, gap=4)
            caption = label(title, "key")
            field = W.QLineEdit(value)
            field.setProperty("sourceTitle", title)
            field.setAccessibleName(title)
            field.setToolTip(tip)
            field.textChanged.connect(self._mark_previous)
            field.setMinimumWidth(55)
            caption.setBuddy(field)
            col.addWidget(caption)
            col.addWidget(field)
            self.fields.append(field)
            grid.addLayout(col, i // 2, i % 2)
        box.addLayout(grid)
        sampling = layout(gap=10)
        caption = label("Sampling", "key")
        self.sampling = Combo(list(SAMPLING_MODES))
        self.sampling.setAccessibleName("Sampling")
        self.sampling.setToolTip(SAMPLING_TIP)
        caption.setBuddy(self.sampling)
        sampling.addWidget(caption)
        sampling.addWidget(self.sampling, 1)
        box.addLayout(sampling)
        box.addWidget(line())
        self.compare = Switch("Compare with exact simulator")
        self.compare.setChecked(True)
        self.compare.toggled.connect(self._mark_previous)
        bottom = layout(gap=6)
        bottom.addWidget(self.compare, 1)
        self.neural_amps = Switch("Neural amplitude estimates")
        self.neural_amps.setChecked(False)
        self.neural_amps.toggled.connect(self._mark_previous)
        self.neural_amps.hide()
        bottom.addWidget(self.neural_amps, 1)
        self.neural_amps.setToolTip(SAMPLING_TIP)
        self.wid_top = Switch("Top states only")
        self.wid_top.setChecked(True)
        self.wid_top.setToolTip(SAMPLING_TIP)
        self.wid_top.toggled.connect(lambda: self._sampling_changed(self.sampling.currentIndex()))
        self.wid_top.hide()
        bottom.addWidget(self.wid_top, 1)
        self.wid_estimates = Switch("Allow estimates")
        self.wid_estimates.setChecked(False)
        self.wid_estimates.setToolTip(SAMPLING_TIP)
        self.wid_estimates.toggled.connect(self._mark_previous)
        self.wid_estimates.hide()
        bottom.addWidget(self.wid_estimates, 1)
        self.wid_copy = button("Copy register", "copy", self._copy_wid)
        self.wid_copy.hide()
        bottom.addWidget(self.wid_copy)
        self.settings_info = glyph("info", DIM, 16)
        self.compare_tip = "Exact amplitudes up to 12 qubits. Exact probabilities up to 20. Larger runs skip comparison."
        self.settings_info.setToolTip(self.compare_tip)
        self.compare.setToolTip(self.compare_tip)
        bottom.addWidget(self.settings_info)
        box.addLayout(bottom)
        self.wid_jump_only = Switch("Jump only")
        self.wid_jump_only.setToolTip("Read a saved result or start the oracle and show amplitudes as soon as available.")
        self.wid_jump_only.toggled.connect(lambda: self._sampling_changed(self.sampling.currentIndex()))
        self.wid_jump_only.hide()
        query = layout(gap=10)
        query.addWidget(self.wid_jump_only)
        self.wid_bits = W.QLineEdit()
        self.wid_bits.setMaxLength(2**31 - 1)
        self.wid_bits.setAccessibleName("Amplitudes · q[0] first")
        self.wid_bits.setPlaceholderText("Amplitudes")
        self.wid_bits.setToolTip("Enter full bitstrings such as 0000, 1010 with q[0] first. Separate with commas or spaces. Leave blank for normal sampling.")
        self.wid_bits.setClearButtonEnabled(True)
        self.wid_bits.textChanged.connect(lambda: self._sampling_changed(self.sampling.currentIndex()))
        self.wid_bits.hide()
        query.addWidget(self.wid_bits, 1)
        box.addLayout(query)
        self.wid_early = button("Copy jump", "copy", self._copy_wid_jump)
        self.wid_early.hide()
        box.addWidget(self.wid_early)
        self.one_shot = Switch("One-pass projection")
        self.one_shot.setChecked(True)
        self.one_shot.setToolTip(SAMPLING_TIP)
        self.one_shot.hide()
        self.one_shot.toggled.connect(self._mark_previous)
        self.neural_amps.toggled.connect(self._projection_visibility)
        box.addWidget(self.one_shot)
        self.sampling.currentIndexChanged.connect(self._sampling_changed)
        return card

    def _projection_visibility(self):
        self.one_shot.setVisible(not self.neural_amps.isHidden() and self.neural_amps.isChecked())

    def _copy_wid_jump(self):
        if self._wid_early is not None:
            W.QApplication.clipboard().setText(self._wid_early)

    def _copy_wid(self):
        if self._wid_value is not None:
            W.QApplication.clipboard().setText(self._wid_hex())
            self._status("Copied Wid register as hexadecimal")

    def _sampling_changed(self, index):
        mode = tuple(SAMPLING_MODES.values())[index]
        triple = mode is not None
        wid = mode == "wid"
        self.compare.setVisible(not triple)
        self.neural_amps.setVisible(triple and not wid and mode != "exact")
        self.wid_copy.setVisible(wid)
        self.wid_early.setVisible(wid and self._wid_early is not None)
        self.wid_top.setVisible(wid)
        self.wid_estimates.setVisible(wid)
        self.wid_jump_only.setVisible(wid)
        self.wid_bits.setVisible(wid)
        if self._skip_preview != (wid and self.wid_jump_only.isChecked()):
            self._skip_preview = wid and self.wid_jump_only.isChecked()
            self.preview_timer.start()
        self._wid_controls(wid)
        self.wid_copy.setEnabled(self._wid_value is not None and not self.busy)
        if not self.busy:
            self.run_button.setEnabled(wid or self.sim is not None)
        temp = self.fields[2]
        if wid and not temp.isReadOnly():
            self._wid_temp = temp.text()
            temp.setReadOnly(True)
            temp.setText("1.0")
        elif not wid and temp.isReadOnly():
            temp.setReadOnly(False)
            temp.setText(self._wid_temp)
        self._projection_visibility()
        self.ui.bind(self.settings_info.setToolTip, SAMPLING_TIP if triple else self.compare_tip)
        self._mark_previous()

    def _wid_controls(self, wid):
        selected = wid and bool(self.wid_bits.text().strip())
        self.wid_bits.setEnabled(not self.busy)
        for field in (*self.fields, self.wid_top, self.wid_estimates):
            field.setEnabled(not self.busy and not selected)

    def _circuit_panel(self):
        self.preview_card = frame()
        box = layout(self.preview_card, vertical=True, pad=(1, 1, 1, 1))
        top = layout(pad=(16, 8, 10, 8), gap=5)
        top.addWidget(glyph("circuit"))
        top.addSpacing(4)
        top.addWidget(label("Circuit preview", "heading"))
        top.addSpacing(8)
        self.circuit_stats = label("", "muted")
        self.circuit_stats.setSizePolicy(W.QSizePolicy.Ignored, W.QSizePolicy.Preferred)
        top.addWidget(self.circuit_stats, 1)
        self.diagram = CircuitView(self.ui)
        self.percent = label("100%", "key")
        self.percent.setFixedWidth(40)
        self.percent.setAlignment(Qt.AlignCenter)
        top.addWidget(button("", "minus", lambda: self._zoom(-0.15), "Zoom out"))
        top.addWidget(self.percent)
        top.addWidget(button("", "plus", lambda: self._zoom(0.15), "Zoom in"))
        top.addWidget(button("", "fit", lambda: self._zoom(0), "Reset zoom and scroll"))
        self.collapse = button("", "up", self._toggle_preview, "Collapse or expand preview")
        top.addWidget(self.collapse)
        box.addLayout(top)
        self.view_area = W.QWidget()
        body = layout(self.view_area, vertical=True, pad=(11, 0, 11, 11))
        body.addWidget(self.diagram)
        box.addWidget(self.view_area)
        return self.preview_card

    def _results_panel(self):
        card = frame()
        box = layout(card, vertical=True, pad=(1, 1, 1, 6))
        tabs = layout(pad=(7, 0, 12, 0), gap=1)
        self.tabs = W.QButtonGroup(self)
        for i, (name, symbol) in enumerate(
            (("Amplitudes", "wave"), ("Probabilities", "bars"), ("Observables", "scope"))
        ):
            tab = button(" " + name, symbol, lambda _, m=i: self._view(m), kind="tab")
            tab.setCheckable(True)
            tab.setChecked(i == 0)
            self.tabs.addButton(tab, i)
            tabs.addWidget(tab)
        tabs.addStretch()
        self.run_label = label("", "key")
        self.run_label.setSizePolicy(W.QSizePolicy.Ignored, W.QSizePolicy.Preferred)
        self.run_label.setAlignment(Qt.AlignRight | Qt.AlignVCenter)
        tabs.addWidget(self.run_label, 1)
        box.addLayout(tabs)
        box.addWidget(line())
        self.warning = label("", "note")
        self.warning.setWordWrap(True)
        self.warning.hide()
        box.addWidget(self.warning)

        self.metrics = W.QWidget()
        metrics = layout(self.metrics, pad=(20, 11, 12, 4), gap=13)
        self.values = []
        for i, (name, hint) in enumerate(
            (
                ("State fidelity", "Squared overlap of the exact and predicted complex states"),
                ("Classical fidelity", "Squared sum of square roots of the paired probabilities"),
                ("TVD", "Total variation distance between model and exact probabilities"),
                ("Outcomes", "Distinct bitstrings observed in sampled shots"),
                ("Runtime", "Total wall time for the run, including readout and comparison"),
            )
        ):
            if i:
                metrics.addWidget(line(True))
            col = layout(vertical=True, gap=1)
            row = label(name, "key")
            row.setToolTip(hint)
            value = Metric("—")
            value.setObjectName("metric")
            value.setToolTip(hint)
            value.setSizePolicy(W.QSizePolicy.Ignored, W.QSizePolicy.Preferred)
            if i == 0:
                value.setProperty("primary", True)
            col.addWidget(row)
            col.addWidget(value)
            metrics.addLayout(col, 13 if i < 2 else 10)
            self.values.append(value)
        self.metrics.hide()
        box.addWidget(self.metrics)
        self.results = W.QSplitter(Qt.Vertical)
        self.results.setHandleWidth(6)
        self.results.setChildrenCollapsible(False)
        self.chart = ReadoutChart(self.ui)
        self.chart.selected.connect(self._select_bits)
        self.results.addWidget(self.chart)
        self.details = W.QWidget()
        table_box = layout(self.details, vertical=True)
        table_box.addWidget(line())
        linebox = layout(pad=(17, 7, 12, 7), gap=7)
        linebox.addWidget(glyph("grid"))
        linebox.addWidget(label("Basis states", "heading"))
        self.nrows = label("", "hint")
        linebox.addWidget(self.nrows)
        linebox.addStretch()
        self.filter = W.QLineEdit()
        self.filter.setPlaceholderText("Filter bits")
        self.filter.setAccessibleName("Filter basis states")
        self.filter.setClearButtonEnabled(True)
        self.filter.setMinimumWidth(88)
        self.filter.setMaximumWidth(164)
        self.filter.addAction(icon("search", DIM, 16), W.QLineEdit.LeadingPosition)
        self.filter.textChanged.connect(self._filter_rows)
        linebox.addWidget(self.filter)
        self.all_columns = button("", "columns", self._columns, "Show all amplitude and phase columns")
        self.all_columns.setCheckable(True)
        linebox.addWidget(self.all_columns)
        self.copy_button = button("", "copy", self._copy_bits, "Copy selected bitstring  ·  Ctrl+C")
        linebox.addWidget(self.copy_button)
        linebox.addWidget(
            button(
                " Export CSV", "export", self.save_csv, "Export all displayed states to CSV  ·  Ctrl+E"
            )
        )
        table_box.addLayout(linebox)
        self.table = StateTable(0, len(COLUMNS))
        self.table.setWordWrap(False)
        self.table.setAccessibleName("State amplitudes and measurement results")
        self.table.verticalHeader().hide()
        self.table.verticalHeader().setDefaultSectionSize(31)
        self.table.setHorizontalHeaderLabels([c[1] for c in COLUMNS])
        self.table.horizontalHeader().setFixedHeight(29)
        self.table.horizontalHeader().setMinimumSectionSize(60)
        self.table.setEditTriggers(W.QAbstractItemView.NoEditTriggers)
        self.table.setSelectionBehavior(W.QAbstractItemView.SelectRows)
        self.table.setSelectionMode(W.QAbstractItemView.SingleSelection)
        self.table.setHorizontalScrollMode(W.QAbstractItemView.ScrollPerPixel)
        self.table.setAlternatingRowColors(True)
        self.table.setShowGrid(False)
        self.table.setMinimumHeight(70)
        self.table.itemSelectionChanged.connect(self._row_changed)
        self.table.cellDoubleClicked.connect(self._inspect)
        W.QShortcut(QKeySequence.Copy, self.table, activated=self._copy_bits, context=Qt.WidgetShortcut)
        W.QShortcut(
            QKeySequence(Qt.Key_Return),
            self.table,
            activated=lambda: self._inspect(self.table.currentRow()),
            context=Qt.WidgetShortcut,
        )
        table_box.addWidget(self.table)
        self.results.addWidget(self.details)
        self.details.hide()
        box.addWidget(self.results, 1)
        self._view(0)
        return card

    def _shortcuts(self):
        for keys, action in (
            ("Ctrl+O", self.open_qasm),
            ("Ctrl+S", self.save_qasm),
            ("Ctrl+M", self.model_dialog),
            ("Ctrl+Return", self.run),
            ("Ctrl+Enter", self.run),
            ("Ctrl+Shift+Return", self.validate_qasm),
            ("Ctrl+E", self.save_csv),
            ("Ctrl+F", self._show_find),
            ("F1", self.help_dialog),
            ("Escape", self._close_find),
        ):
            W.QShortcut(QKeySequence(keys), self, activated=action)

    def _view(self, mode):
        self.mode = mode
        for i, symbol in enumerate(("wave", "bars", "scope")):
            self.tabs.button(i).setIcon(icon(symbol, MINT if i == mode else SUB))
        self.chart.display(self.last, mode)

    def _zoom(self, delta):
        self.diagram.zoom_by(delta)
        if not delta:
            self.diagram.horizontalScrollBar().setValue(0)
            self.diagram.verticalScrollBar().setValue(0)
        self.percent.setText(f"{self.diagram.zoom:.0%}")

    def _toggle_preview(self):
        expand = self.view_area.isHidden()
        if expand:
            self.preview_card.setMaximumHeight(16777215)
            self.view_area.show()
            self.workspace.setSizes(self.saved_sizes)
        else:
            self.saved_sizes = self.workspace.sizes()
            self.view_area.hide()
            self.preview_card.setMaximumHeight(50)
            self.workspace.setSizes([50, sum(self.saved_sizes) - 50])
        self.collapse.setIcon(icon("up" if expand else "down"))

    def _status(self, text, tint=MINT):
        self.status_text = text
        self.dot.setStyleSheet(f"color:{tint};")
        ellipsis(self.status, self.ui(text))

    def resizeEvent(self, event):
        super().resizeEvent(event)
        if hasattr(self, "status"):
            ellipsis(self.status, self.ui(self.status_text))

    def _cursor_changed(self):
        cursor = self.editor.textCursor()
        self.ui.bind(self.cursor_info.setText, Message("Ln {}, Col {}", cursor.blockNumber() + 1,
                                                       cursor.positionInBlock() + 1))

    def _show_find(self):
        self.search.show()
        self.search.setFocus()
        self.search.selectAll()

    def _close_find(self):
        if self.search.isVisible():
            self.search.hide()
            self.editor.setFocus()

    def _find(self):
        term = self.search.text()
        if term and not self.editor.find(term):
            self.editor.moveCursor(QTextCursor.Start)
            if not self.editor.find(term):
                self._status("No match in this circuit.", GOLD)

    def _modified(self, dirty):
        self.setWindowModified(dirty)

    def _set_source(self, text, index=-1, path=None):
        self.file = path
        self.source_index = index
        self.preset.setCurrentIndex(index)
        self._source_title()
        self.editor.setPlainText(text)
        self.editor.document().setModified(False)
        self._modified(False)
        self._cursor_changed()
        self._edited()

    def _source_title(self):
        name = Path(self.file).name if self.file else self.preset.itemText(self.source_index)
        self.preset.setPlaceholderText(name or self.ui("Custom circuit"))
        self.preset.setToolTip(self.file or name)
        self.setWindowTitle(f"{name}[*]  ·  QuantLLM Studio")

    def _edited(self):
        self.revision += 1
        self._mark_previous()
        self.ui.bind(self.syntax.setText, "Checking OpenQASM…")
        self.syntax.setStyleSheet(f"color:{SUB}")
        self.preview_timer.start()

    def clear_source(self):
        if self.busy:
            return
        cursor = self.editor.textCursor()
        cursor.select(QTextCursor.Document)
        cursor.removeSelectedText()
        self.editor.setFocus()

    def choose_preset(self, index):
        if self.busy or not self._can_replace():
            self.preset.setCurrentIndex(self.source_index)
            return
        name = tuple(PRESET_QASMS)[index]
        self._set_source(PRESET_QASMS[name], index)
        self._status(Message("Loaded {}", Message(name)))

    def _can_replace(self):
        if not self.editor.document().isModified():
            return True
        msg = W.QMessageBox
        prompt = msg(
            msg.Question,
            self.ui("Unsaved circuit"),
            self.ui("Save your edits before continuing?"),
            msg.Save | msg.Discard | msg.Cancel,
            self,
        )
        prompt.setDefaultButton(msg.Save)
        for action, title in ((msg.Save, "Save"), (msg.Discard, "Discard"), (msg.Cancel, "Cancel")):
            prompt.button(action).setText(self.ui(title))
        answer = prompt.exec_()
        prompt.deleteLater()
        return answer == msg.Discard or (answer == msg.Save and self.save_qasm())

    def closeEvent(self, event):
        if not self._can_replace():
            event.ignore()
        else:
            event.accept()

    def open_qasm(self):
        if self.busy or not self._can_replace():
            return
        path, _ = W.QFileDialog.getOpenFileName(
            self, self.ui("Open circuit"), "", self.ui("OpenQASM (*.qasm *.qasm3);;All files (*)")
        )
        if path:
            self._read(path)

    def _read(self, path):
        try:
            self._set_source(Path(path).read_text(encoding="utf-8"), path=str(path))
            self._status(Message("Opened {}", path))
        except (OSError, UnicodeError) as exc:
            W.QMessageBox.warning(self, self.ui("Cannot open circuit"), str(exc))

    def save_qasm(self):
        path, _ = W.QFileDialog.getSaveFileName(
            self, self.ui("Save circuit as"), self.file or "circuit.qasm", self.ui("OpenQASM (*.qasm *.qasm3);;All files (*)")
        )
        if not path:
            return False
        try:
            Path(path).write_text(self.editor.toPlainText(), encoding="utf-8")
        except OSError as exc:
            W.QMessageBox.warning(self, self.ui("Cannot save circuit"), str(exc))
            return False
        self.file = path
        self.source_index = -1
        self.preset.setCurrentIndex(-1)
        self._source_title()
        self.editor.document().setModified(False)
        self._status(Message("Saved {}", path))
        return True

    def validate_qasm(self):
        if not self.busy:
            self.preview_requested = True
            self.preview_timer.stop()
            self._preview()

    def _preview(self):
        if self.preview_running:
            return
        text = self.editor.toPlainText()
        saved = text.lstrip().startswith(("0x", "0X"))
        if saved or (self._skip_preview and not self.preview_requested):
            self.preview_requested = False
            hint = ("Read this integer with Wid Step." if saved else
                    "Read a saved result or start the oracle and show amplitudes as soon as available.")
            self.ui.bind(self.syntax.setText, "Wid register · Hexadecimal" if saved else "Jump only")
            self.ui.bind(self.syntax.setToolTip, hint)
            self.ui.bind(self.circuit_stats.setText, "")
            self.ui.bind(self.circuit_stats.setToolTip, "")
            self.diagram.display(0, [], hint)
            return
        self.preview_running = True
        revision = self.revision
        events = self.q

        def parse():
            try:
                qc, n = circuit_from_qasm(text)
                ops = list(islice(qc.instructions, 256))
                data = (qc.qasm_version, n, qc.primitive_count, len(qc.gate_definitions), ops)
                events.put(("preview", (revision, data, None)))
            except QASMExpansionError as exc:
                events.put(("preview", (revision, None, QASMExpansionError(str(exc)))))
            # Always release the pending preview, even if lazy expansion fails.
            except Exception as exc:  # noqa: BLE001
                events.put(("preview", (revision, None, str(exc))))

        threading.Thread(target=parse, daemon=True).start()

    def _preview_ready(self, revision, data, error):
        self.preview_running = False
        if revision != self.revision or (self._skip_preview and not self.preview_requested):
            if not self.preview_timer.isActive():
                self._preview()
            return
        requested = self.preview_requested
        self.preview_requested = False
        if isinstance(error, QASMExpansionError):
            self.ui.bind(self.syntax.setText, "Preview exceeds workspace")
            self.ui.bind(self.syntax.setToolTip, str(error))
            self.syntax.setStyleSheet(f"color:{GOLD}")
            self.circuit_stats.clear()
            self.diagram.display(0, [], "Preview exceeds workspace")
            if requested:
                W.QMessageBox.warning(self, self.ui("OpenQASM validation"), str(error))
            return
        if error is not None:
            empty = not self.editor.toPlainText().strip()
            self.ui.bind(self.syntax.setText, "OpenQASM 2 / 3" if empty else "Check circuit syntax")
            self.syntax.setStyleSheet(f"color:{SUB if empty else RED}")
            self.ui.bind(self.syntax.setToolTip, error)
            self.ui.bind(self.circuit_stats.setText, "")
            self.ui.bind(self.circuit_stats.setToolTip, "")
            self.diagram.display(
                0,
                [],
                "Enter OpenQASM to preview a circuit."
                if empty
                else "Check the editor and validate your circuit.",
            )
            if requested:
                W.QMessageBox.warning(self, self.ui("OpenQASM validation"), error)
            if not self.busy:
                self._status("Empty circuit" if empty else error, GOLD)
            return
        version, n, gates, macros, ops = data
        self.diagram.display(n, ops)
        summary = Message("{:,} qubit{}   ·   {:,} gate{}", n, "s" if n != 1 else "",
                          gates, "s" if gates != 1 else "")
        if gates > len(ops):
            summary = Message("{:,}q  ·  {} of {:,} gates", n, len(ops), gates)
        self.ui.bind(self.circuit_stats.setText, summary)
        self.ui.bind(self.circuit_stats.setToolTip, summary)
        self.ui.bind(self.syntax.setText, f"✓  OpenQASM {version}")
        self.syntax.setStyleSheet(f"color:{MINT}")
        valid = Message("Valid OpenQASM {}   ·   {:,} qubits   ·   {:,} primitive gates   ·   {:,} macros",
                        version, n, gates, macros)
        self.ui.bind(self.syntax.setToolTip, valid)
        if not self.busy:
            if requested:
                self._status(valid)
            elif self.last and self.last_revision == self._snapshot():
                return
            elif not self.model_path and not self.trained:
                self._status("Untrained model ready. Load a checkpoint or use Quick train.", GOLD)
            else:
                self._status("Ready to run")

    def _model_info(self):
        self.active_device = self.sim.device
        self.model_size = count_params(self.sim.model)
        self._render_model_info()
        self.model_revision += 1
        self._mark_previous()
        self.ui.bind(self.activity.setText, Message("{:,} parameters   ·   {}",
                                                    self.model_size, self.active_device.upper()))
        self.run_button.setEnabled(True)

    def _render_model_info(self):
        name = Path(self.model_path).name if self.model_path else self.ui("Untrained model")
        if self.trained:
            name = self.ui("Quick-trained model")
        short = self.fontMetrics().elidedText(name, Qt.ElideMiddle, 150)
        self.model_button.setText(f"  {short}   ·   {self.active_device.upper()}   ⌄")
        cfg = self.sim.model.cfg
        self.model_summary = self.ui(Message(
            "{:,} parameters   ·   {} layers   ·   {} heads   ·   {} branches",
            self.model_size, cfg.n_layers, cfg.n_heads, cfg.n_branches,
        ))
        ta = self.ck.get("train_args", {}) if self.ck else {}
        steps = (self.ck or {}).get("progress", {}).get("global_step", 0)
        training = "In-memory model"
        if self.trained:
            training = Message("Quick training completed in memory   ·   {:,} steps", steps)
        elif self.model_path:
            training = Message("{:,} steps   ·   {}–{} qubits   ·   Up to {} gates", steps,
                               ta.get("min_qubits", "?"), ta.get("max_qubits", "?"), ta.get("max_gates", "?"))
        self.model_training = self.ui(training)
        self.model_button.setToolTip(
            f"{self.ui('Manage model  ·  Ctrl+M')}\n{self.model_path or name}\n{self.model_summary}\n{self.model_training}"
        )

    def model_dialog(self):
        if self.busy:
            return
        dialog = W.QDialog(self)
        dialog.setWindowTitle(self.ui("Model and device"))
        dialog.setMinimumWidth(510)
        box = layout(dialog, vertical=True, pad=(22, 20, 22, 20), gap=13)
        box.addWidget(label("Active model", "heading"))
        box.addWidget(label(self.model_summary if self.sim else "No model loaded", "muted"))
        if self.sim:
            box.addWidget(label(self.model_training, "key"))
        box.addWidget(line())
        box.addWidget(label("Checkpoint", "key"))
        path = W.QLineEdit(self.model_path)
        path.setPlaceholderText("Select a trusted .pt file")
        path.setAccessibleName("Checkpoint file")

        def browse():
            filename, _ = W.QFileDialog.getOpenFileName(
                dialog, self.ui("Choose checkpoint"), path.text(), self.ui("PyTorch (*.pt);;All files (*)")
            )
            if filename:
                path.setText(filename)

        row = layout(gap=10)
        row.addWidget(path, 1)
        row.addWidget(button(" Browse", "open", browse))
        box.addLayout(row)
        row = layout(gap=10)
        row.addWidget(label("Device", "muted"))
        device = Combo(["CPU", "CUDA"])
        device.setAccessibleName("Device")
        device.setCurrentText(str(self.active_device).upper())
        if not torch.cuda.is_available():
            device.model().item(1).setEnabled(False)
            device.setToolTip("CUDA is unavailable on this machine.")
        row.addWidget(device, 1)

        def load():
            target = path.text().strip()
            if not Path(target).is_file():
                W.QMessageBox.warning(dialog, self.ui("Checkpoint"), self.ui("Choose an existing checkpoint file."))
                return
            dialog.accept()
            self.load_model(target, device.currentText().lower())

        load_btn = button("Load checkpoint", "", load, kind="primary")
        load_btn.setDefault(True)
        row.addWidget(load_btn)
        box.addLayout(row)
        box.addWidget(line())
        box.addWidget(label("In-memory actions", "heading"))
        box.addWidget(
            label("Quick train updates the active model for 16 epochs, then runs the circuit.", "key")
        )
        row = layout(gap=10)

        def fresh():
            dialog.accept()
            self.new_model(device.currentText().lower())

        def train():
            dialog.accept()
            self._busy("training", "Preparing teacher circuits…")
            self._start_training(self.sim)

        row.addWidget(
            button("New model", "", fresh, "Initialize a new untrained model on the selected device")
        )
        quick = button(
            "Quick train", "", train, "Train the active model in memory on its current device"
        )
        quick.setEnabled(self.sim is not None)
        row.addWidget(quick)
        row.addStretch()
        row.addWidget(button("Close", "", dialog.reject))
        box.addLayout(row)
        self._translate_widgets(dialog)
        dialog.exec_()

    def help_dialog(self):
        dialog = W.QDialog(self)
        dialog.setWindowTitle(self.ui("Studio guide"))
        box = layout(dialog, vertical=True, pad=(22, 20, 22, 20), gap=12)
        box.addWidget(label("Quantum Studio", "heading"))
        for paragraph in (
            "Select a preset or open a QASM file. Use the model control in the header to load a checkpoint, create a fresh model or start quick training.",
            "The preview shows up to 256 primitive gates. Hover over a gate to see its operands. Drag the panel dividers to resize the workspace.",
            SAMPLING_TIP,
            "Select a bar to locate its basis state. Double-click a row for full values. Model P is the squared amplitude magnitude. Sampled frequencies come from shot counts and can differ from neural predictions.",
            "Standard mode shows full amplitudes through 12 qubits and exact probabilities through 20. Above 12 qubits it normalizes amplitudes over a sampled subset. Triple approximate modes keep the original scale for each available amplitude.",
        ):
            body = label(paragraph, "muted")
            body.setWordWrap(True)
            body.setFixedWidth(450)
            box.addWidget(body)
        box.addWidget(line())
        box.addWidget(label("Keyboard shortcuts", "heading"))
        for title, keys in (
            ("Run circuit", "Ctrl+Enter"),
            ("Validate", "Ctrl+Shift+Enter"),
            ("Open / Save as / Find", "Ctrl+O   /   Ctrl+S   /   Ctrl+F"),
            ("Model and device", "Ctrl+M"),
            ("Export CSV", "Ctrl+E"),
        ):
            row = layout()
            row.addWidget(label(title, "muted"))
            row.addStretch()
            row.addWidget(label(keys))
            box.addLayout(row)
        box.addWidget(button("Close", "", dialog.accept))
        self._translate_widgets(dialog)
        dialog.exec_()

    def new_model(self, device):
        self._new_model(device)
        self.model_path = ""
        self.trained = False
        self._model_info()
        self._status("Untrained model ready. Load a checkpoint or use Quick train.", GOLD)

    def load_model(self, path, device):
        self.pending_path = path
        self._busy("loading", Message("Loading {}…", Path(path).name))
        self._start_load(path, device)

    def _snapshot(self):
        return (
            self.revision,
            self.model_revision,
            self.sampling.currentIndex(),
            self.compare.isChecked(),
            self.neural_amps.isChecked(),
            self.one_shot.isChecked(),
            self.wid_top.isChecked(),
            self.wid_estimates.isChecked(),
            self.wid_jump_only.isChecked(),
            self.wid_bits.text().strip(),
            *(x.text() for x in self.fields),
        )

    def _mark_previous(self):
        if self.last:
            changed = self._snapshot() != self.last_revision
            label = (Message("{:,} ranked states", len(self.last["exact_amp_map"]))
                     if self.last.get("top_only") else Message("{:,} shots", self.last["shots"]))
            if self.last.get("wid_overlap"):
                label = "Overlap"
            elif self.last.get("wid_requested"):
                label = Message("{:,} requested amplitudes", len(self.last["exact_amp_map"]))
            self.ui.bind(self.run_label.setText, "Previous run" if changed else label)
            self.run_label.setStyleSheet(f"color:{GOLD if changed else SUB}")
            self.ui.bind(self.run_label.setToolTip,
                "The circuit, settings or model changed. Run again to refresh results."
                if changed
                else "Showing the current run"
            )

    def _busy(self, kind, msg):
        self.busy = kind
        self.started = time.perf_counter()
        self.progress.setRange(0, 0)
        self.progress.setVisible(bool(kind))
        for widget in (
            self.model_button,
            self.clear_button,
            self.open_button,
            self.validate_button,
            self.preset,
            self.sampling,
            self.compare,
            self.neural_amps,
            self.one_shot,
            self.wid_jump_only,
        ):
            widget.setEnabled(not kind)
        self.editor.setReadOnly(bool(kind))
        mode = tuple(SAMPLING_MODES.values())[self.sampling.currentIndex()]
        self._wid_controls(mode == "wid")
        self.run_button.setEnabled(not kind and (self.sim is not None or mode == "wid"))
        self.wid_copy.setEnabled(not kind and self._wid_value is not None)
        self.ui.bind(self.run_button.setText,
            {"running": " Running…", "training": " Training…", "loading": " Loading…"}.get(
                kind, " Run circuit"
            )
        )
        self.chart.busy = kind == "running"
        self.chart.viewport().update()
        self._status(msg, BLUE if kind else MINT)
        self.ui.bind(self.activity.setText, "")

    def run(self):
        if self.busy == "summing":
            self._stop_amplitudes.set()
            self.run_button.setEnabled(False)
            self._status("Stopping complex sum…", BLUE)
            return
        order = tuple(SAMPLING_MODES.values())[self.sampling.currentIndex()]
        wid = order == "wid"
        if self.busy or (self.sim is None and not wid):
            return
        if wid:
            self._wid_early = None
            self.wid_early.hide()
        text = self.editor.toPlainText()
        words = self.wid_bits.text().strip() if wid else ""
        if wid and (words or text.lstrip().startswith(("0x", "0X"))):
            self.running_revision = self._snapshot()
            self._busy("running", "Reading Wid register…")
            self._start_execution(text, None, None, None, None, None, None, False, triple_moments=order,
                                  wid_jump_only=self.wid_jump_only.isChecked(), wid_bitstrings=words or None)
            return
        values = []
        for field, cast in zip(self.fields, (int, int, float, int)):
            try:
                value = cast(field.text())
                if cast is float and not math.isfinite(value):
                    raise ValueError
                if not values and value < 1:
                    raise ValueError
                values.append(value)
            except ValueError:
                self._status(
                    "Shots must be at least one."
                    if not values
                    else Message("Check the value for {}.", Message(field.property("sourceTitle"))),
                    RED,
                )
                field.setFocus()
                field.selectAll()
                return
        shots, top, temp, seed = values
        self.running_revision = self._snapshot()
        self._busy("running", "Reading Wid register…" if order == "wid" else "Preparing circuit…")
        self._start_execution(
            text,
            self.sim,
            self.ck,
            shots,
            temp,
            seed,
            max(1, top),
            self.compare.isChecked() and order is None,
            triple_moments=order,
            neural_amplitudes=not wid and self.neural_amps.isChecked(),
            one_shot=not wid and self.one_shot.isChecked(),
            wid_top_only=wid and self.wid_top.isChecked(),
            wid_estimates=wid and self.wid_estimates.isChecked(),
            wid_jump_only=wid and self.wid_jump_only.isChecked(),
        )

    def _progress(self, payload, sampling=False):
        done, total = payload[:2]
        total = max(1, total)
        start = payload[3] if len(payload) == 4 else self.started
        elapsed = max(0.001, time.perf_counter() - start)
        speed = done / elapsed
        eta = format_duration((total - done) / speed) if speed else "—"
        self.progress.setRange(0, 10000)
        self.progress.setValue(round(done * 10000 / total))
        if len(payload) == 3:
            msg = payload[2]
        elif sampling:
            msg = Message("Sampling   ·   {:,} / {:,} shots", done, total)
        else:
            gate = payload[2] if len(payload) > 2 else ""
            msg = Message("Evolving   ·   {:,} / {:,} gates   ·   {:,.0f} gates/s   {}", done, total, speed, gate)
        self._status(msg, BLUE)
        self.ui.bind(self.activity.setText,
            Message("{:.0%}   ·   {} elapsed   ·   ETA {}", done / total, format_duration(elapsed), eta)
        )

    def _poll(self):
        while not self.q.empty():
            kind, value = self._next_message()
            if kind == "preview":
                self._preview_ready(*value)
            elif kind == "loaded":
                self.sim, self.ck, _ = value
                self.model_path = self.pending_path
                self.trained = False
                self._busy("", Message("Loaded {}", Path(self.model_path).name))
                self._model_info()
            elif kind == "quick_trained":
                self.trained = True
                self._busy("", "Quick training complete")
                self._model_info()
                self.run()
            elif kind in ("error", "qasm_error"):
                self._busy("", "")
                self._status("Check the circuit" if kind == "qasm_error" else "Task failed", RED)
                self.ui.bind(self.activity.setText, "")
                msg = W.QMessageBox(self)
                msg.setWindowTitle(self.ui("OpenQASM error" if kind == "qasm_error" else "Studio error"))
                value = self.ui(value)
                msg.setIcon(W.QMessageBox.Warning)
                msg.setTextFormat(Qt.PlainText)
                msg.setText(
                    value[-1500:] if kind == "qasm_error" else value.strip().splitlines()[-1][:500]
                )
                if kind == "error":
                    msg.setDetailedText(value)
                msg.exec_()
            elif kind == "status":
                self._status(value, BLUE)
            elif kind in ("progress", "sample_progress"):
                self._progress(value, kind == "sample_progress")
            elif kind == "exact_progress":
                if not self._stop_amplitudes.is_set():
                    self.busy = "summing"
                    self.ui.bind(self.run_button.setText, "Stop sampling")
                    self.run_button.setEnabled(True)
                    self._status(value, BLUE)
            elif kind == "exact_stopped":
                self._busy("", "Sampling stopped")
            elif kind == "amplitude_preview":
                self.busy = "summing"
                self.progress.setRange(0, 0)
                self.ui.bind(self.run_button.setText, "Stop amplitude sum")
                self.run_button.setEnabled(True)
                self._show_result(value)
            elif kind == "sign_progress":
                if not self._stop_amplitudes.is_set():
                    self._status(value, BLUE)
                    self.ui.bind(self.activity.setText,
                                 Message("{} elapsed", format_duration(time.perf_counter() - self.started)))
            elif kind == "wid_jump":
                self._wid_early, caption = value
                self.ui.bind(self.wid_early.setText, caption)
                self.wid_early.show()
            elif kind == "wid_position":
                self._wid_value, self._wid_width, summary, note = value
                self._busy("", summary)
                self.last = None
                self._rows = {}
                self.table.setRowCount(0)
                self.details.hide()
                self.metrics.hide()
                self.chart.display(None, self.mode)
                self.ui.bind(self.run_label.setText, summary)
                self.ui.bind(self.run_label.setToolTip, "Copy register")
                self.run_label.setStyleSheet(f"color:{SUB}")
                self.ui.bind(self.warning.setText, note)
                self.warning.show()
            elif kind == "result":
                if "wid_register" in value:
                    self._wid_value = value["wid_register"]
                    self._wid_width = (self._wid_value.bit_length() + 7) & ~7
                self._busy("", "Run complete")
                self._show_result(value)

    def _show_result(self, res):
        self.last = res
        self.last_revision = self.running_revision
        rows = self._collect_display_rows(res)
        res["display_rows"] = rows
        self._rows = {r["bits"]: r for r in rows}
        self._mark_previous()
        warnings = []
        if res.get("triple_moments") is not None:
            warnings.append(res["sampling_note"])
        elif res["n"] > 12:
            warnings.append("Model amplitudes are normalized over a sampled subset.")
        if res.get("compare_note"):
            warnings.append(res["compare_note"])
        if res.get("warn"):
            warnings.append(res["warn"])
        self.ui.bind(self.warning.setText, joined("   ·   ", warnings))
        self.warning.setVisible(bool(warnings))
        ms = res["elapsed_ms"]
        summary = [f"{res[k]:.4%}" if res[k] is not None else "—" for k in ("amp_fidelity", "fidelity")]
        summary.extend(
            [
                f"{res['tvd']:.5g}" if res["tvd"] is not None else "—",
                f"{len(rows) if res.get('top_only') else len(res['counts']):,}",
                f"{ms:.1f} ms" if ms < 1000 else format_duration(ms / 1000),
            ]
        )
        for item, value in zip(self.values, summary):
            item.setText(value)
        self.metrics.show()
        self.chart.active = ""
        for i, key in ((0, "llm_amp_map"), (2, "obs")):
            tab = self.tabs.button(i)
            enabled = res[key] is not None or (i == 0 and bool(res.get("magnitude_estimates") or res.get("exact_amp_map")))
            tab.setEnabled(enabled)
            self.ui.bind(tab.setToolTip, "" if enabled else "Use Standard sampling for this view.")
        self.all_columns.setVisible(res["llm_amp_map"] is not None and res.get("triple_moments") is None)
        if not self.tabs.button(self.mode).isEnabled():
            self.tabs.button(1).setChecked(True)
            self.mode = 1
        self._view(self.mode)
        first = self.details.isHidden()
        self.details.show()
        if first:
            self.results.setSizes([230, 215])
        self.filter.clear()
        table = self.table
        table.setUpdatesEnabled(False)
        table.setSortingEnabled(False)
        table.clearSelection()
        table.setRowCount(len(rows))
        for i, r in enumerate(rows):
            for j, (key, title, _) in enumerate(COLUMNS):
                val = r[key]
                if val is None:
                    item = NumericItem("—")
                    sort = -1.0
                elif key == "bits":
                    item = NumericItem(f"|{short_bits(val)}⟩")
                    sort = val
                    item.setData(Qt.UserRole + 1, val)
                    item.setForeground(QColor(MINT))
                elif key == "count":
                    item = NumericItem(f"{val:,}")
                    sort = val
                elif key.endswith("_amp"):
                    item = NumericItem(format_complex(val))
                    sort = abs(val)
                elif key.endswith("_phase"):
                    item = NumericItem(format_phase_pi(r[key.replace("_phase", "_amp")]))
                    sort = val
                else:
                    item = NumericItem(format_flex(val))
                    sort = val
                item.setData(Qt.UserRole, sort)
                item.setTextAlignment(Qt.AlignCenter)
                if key.startswith("exact"):
                    item.setForeground(QColor(LILAC))
                elif key == "sampled_p":
                    item.setForeground(QColor(BLUE))
                if val is not None:
                    detail = short_bits(val, 60) if key == "bits" else str(val)
                    if key.endswith("_phase"):
                        detail += " rad"
                    item.setData(Qt.UserRole + 2, detail)
                table.setItem(i, j, item)
        self._table_text()
        self._columns()
        table.horizontalHeader().setSortIndicator(-1, Qt.AscendingOrder)
        table.setSortingEnabled(True)
        table.setUpdatesEnabled(True)
        table.scrollToTop()
        self._filter_rows()
        if self.busy == "summing":
            self._status("Complex sum in progress", BLUE)
        elif res.get("amplitude_stopped"):
            self._status("Complex sum stopped", GOLD)
        elif res.get("wid_requested"):
            self._status(Message("{:,} qubits · {:,} requested amplitudes · {:.1f} ms", res["n"], len(rows), ms))
        elif res.get("wid_overlap"):
            self._status(Message("{:,} qubits · One overlap · {:.1f} ms", res["n"], ms))
        elif res.get("top_only"):
            self._status(Message("{:,} qubits · {:,} ranked states · {:.1f} ms", res["n"], len(rows), ms))
        elif res.get("triple_moments") == "wid":
            self._status(Message("{:,} qubits · {:,} stored shots · {:.1f} ms", res["n"], res["shots"], ms))
        else:
            self._status(Message("Run complete   ·   {:,} qubits   ·   {:,} gates   ·   {:,} shots",
                                 res["n"], res["gates"], res["shots"]))
        device = "CPU" if res.get("triple_moments") in ("exact", "wid") else self.sim.device.upper()
        self.ui.bind(self.activity.setText, f"{ms:.1f} ms   ·   {device}")

    def _table_text(self):
        neural = self.last and self.last.get("neural_amplitudes", False)
        labels = {"llm_amp": "Neural ψ (estimate)"} if neural else {}
        if self.last and self.last.get("magnitude_estimates"):
            labels.update(llm_mag="Est. |ψ|", llm_prob="Est. P")
        if self.last and self.last.get("wid_projected"):
            labels.update(self._projected_titles)
        if self.last and self.last.get("wid_overlap"):
            labels.update(self._overlap_titles)
        titles = [self.ui(labels.get(key, title)) for key, title, _ in COLUMNS]
        self.table.setHorizontalHeaderLabels(titles)
        hint = self.ui("Double-click for state details")
        for i in range(self.table.rowCount()):
            for j, title in enumerate(titles):
                item = self.table.item(i, j)
                detail = item.data(Qt.UserRole + 2)
                if detail is not None:
                    item.setToolTip(f"{title}   {detail}\n{hint}")

    def _columns(self):
        if not self.last:
            return
        full = self.all_columns.isChecked() or self.last.get("triple_moments") is not None
        widths = []
        for i, (key, _, width) in enumerate(COLUMNS):
            hide = i >= 7 and not full
            if self.last.get("top_only") and key in ("count", "sampled_p"):
                hide = True
            if key.startswith("llm_") and self.last["llm_amp_map"] is None:
                hide = not (self.last.get("magnitude_estimates") and key in ("llm_prob", "llm_mag"))
            if key.startswith("exact"):
                values = self.last["exact_probs" if key == "exact_prob" else "exact_amps"]
                hide = hide or (values is None and self.last.get("exact_amp_map") is None)
            self.table.setColumnHidden(i, hide)
            if i == 0:
                width = min(152, max(69, 36 + self.last["n"] * 8))
            widths.append(0 if hide else width)
        self.table.widths = widths
        self.table.fit_columns()
        self.ui.bind(self.all_columns.setToolTip,
            "Return to compact columns" if full else "Show all amplitude and phase columns"
        )

    def _filter_rows(self):
        count = 0
        term = self.filter.text().strip()
        for i in range(self.table.rowCount()):
            show = term in self.table.item(i, 0).data(Qt.UserRole + 1)
            self.table.setRowHidden(i, not show)
            count += int(show)
        self.nrows.setText(f"{count:,}")
        self._row_changed()

    def _selected_bits(self):
        items = self.table.selectedItems()
        return self.table.item(items[0].row(), 0).data(Qt.UserRole + 1) if items else ""

    def _row_changed(self):
        bits = self._selected_bits()
        self.copy_button.setEnabled(bool(bits))
        self.chart.highlight(bits)

    def _select_bits(self, bits):
        self.filter.clear()
        for i in range(self.table.rowCount()):
            item = self.table.item(i, 0)
            if item.data(Qt.UserRole + 1) == bits:
                self.table.selectRow(i)
                self.table.scrollToItem(item)
                break

    def _copy_bits(self):
        bits = self._selected_bits()
        if bits:
            W.QApplication.clipboard().setText(bits)
            self._status("Copied the full bitstring")

    def _inspect(self, index, *_):
        if index < 0:
            return
        bits = self.table.item(index, 0).data(Qt.UserRole + 1)
        r = self._rows[bits]
        dialog = W.QDialog(self)
        title = "Product state" if self.last.get("wid_overlap") else "Basis state"
        dialog.setWindowTitle(self.ui(title))
        dialog.setMinimumWidth(455)
        box = layout(dialog, vertical=True, pad=(20, 18, 20, 18), gap=10)
        box.addWidget(label(title, "heading"))
        value = W.QLineEdit(bits)
        value.setReadOnly(True)
        value.setCursorPosition(0)
        box.addWidget(value)
        for key, name, _ in COLUMNS[1:]:
            if self.last.get("wid_projected"):
                name = self._projected_titles.get(key, name)
            if self.last.get("wid_overlap"):
                name = self._overlap_titles.get(key, name)
            v = r[key]
            if v is None:
                continue
            row = layout()
            row.addWidget(label(name, "muted"))
            row.addStretch()
            if key.endswith("_amp") and not isinstance(v, complex):
                text = format_complex(v)
            else:
                text = f"{v:,}" if key == "count" else f"{v:.10g}"
            if key.endswith("_phase"):
                text += f" rad   ({math.degrees(v):+.3f}°)"
            item = label(text)
            item.setTextInteractionFlags(Qt.TextSelectableByMouse)
            row.addWidget(item)
            box.addLayout(row)
        box.addWidget(button("Close", "", dialog.accept))
        self._translate_widgets(dialog)
        dialog.exec_()

    def save_csv(self):
        if not self.last:
            return
        path, _ = W.QFileDialog.getSaveFileName(
            self, self.ui("Export basis states"), "states.csv", "CSV (*.csv)"
        )
        if path:
            try:
                self._write_csv(path)
                self._status(Message("Exported {} states to {}", len(self.last["display_rows"]), path))
            except OSError as exc:
                W.QMessageBox.warning(self, self.ui("Export failed"), str(exc))


def launch_studio(checkpoint=None, qasm=None):
    app = W.QApplication.instance()
    standalone = app is None
    if standalone:
        W.QApplication.setAttribute(Qt.AA_EnableHighDpiScaling)
        W.QApplication.setAttribute(Qt.AA_UseHighDpiPixmaps)
        app = W.QApplication([sys.argv[0]])
        app.setStyle("Fusion")
        app.setApplicationName("QuantLLM Studio")
    style = theme()
    window = Studio(checkpoint, qasm)
    window.setStyleSheet(style)
    window.show()
    if standalone:
        app.exec_()
    else:
        app.quantum_studio = window
