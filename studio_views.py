"""Painted controls for Quantum Studio. No simulation or model state lives here."""

from __future__ import annotations

import math
import re
from decimal import Decimal

from PyQt5 import QtWidgets as W
from PyQt5.QtCore import QPointF, QRectF, Qt, pyqtSignal
from PyQt5.QtGui import (
    QColor,
    QConicalGradient,
    QFont,
    QFontDatabase,
    QIcon,
    QLinearGradient,
    QPainter,
    QPainterPath,
    QPen,
    QPixmap,
    QRadialGradient,
    QSyntaxHighlighter,
    QTextCharFormat,
    QTextFormat,
)

from .gates import GATE_SPECS
from .gui import _bar_fraction, format_flex, format_phase_pi, phase_to_hex
from .ui_text import Message, UiLanguage
from .utils import format_gate_step

BG = "#0c1019"
PANEL = "#141b29"
SURFACE = "#101623"
LINE = "#2a3549"
INK = "#ecf1fa"
SUB = "#a0aec5"
DIM = "#8191ac"
MINT = "#55e6bf"
BLUE = "#6eb7ff"
LILAC = "#af9aff"
GOLD = "#ffbd77"
RED = "#ff899c"
SANS = "Sans Serif"
MONO = "Monospace"


def font(size=13, bold=False, mono=False):
    f = QFont(MONO if mono else SANS)
    f.setPixelSize(size)
    f.setWeight(QFont.DemiBold if bold else QFont.Normal)
    return f


def theme():
    global SANS, MONO
    available = set(QFontDatabase().families())
    SANS = next(
        (name for name in ("Inter", "Segoe UI", "Adwaita Sans", "Noto Sans") if name in available),
        "Sans Serif",
    )
    MONO = next(
        (
            name
            for name in ("JetBrains Mono", "Cascadia Mono", "Menlo", "DejaVu Sans Mono")
            if name in available
        ),
        "Monospace",
    )
    return f"""
    QWidget {{color:{INK}; font-family:'{SANS}'; font-size:13px;
              selection-background-color:#265265; selection-color:white;}}
    QMainWindow, QDialog, QMessageBox, #background {{background:{BG};}}
    #bar, #foot {{background:#101622;}}
    #bar {{border-bottom:1px solid {LINE};}}
    #foot {{border-top:1px solid {LINE};}}
    #card {{background:{PANEL}; border:1px solid {LINE}; border-radius:13px;}}
    #line {{background:{LINE};}}
    #heading {{font-size:15px; font-weight:600;}}
    #brand {{font-size:21px; font-weight:600; letter-spacing:-0.45px;}}
    #section {{font-size:15px; color:{SUB};}}
    #key {{font-size:12px; font-weight:500; color:{SUB};}}
    #hint {{font-size:12px; color:{DIM};}}
    #muted {{color:{SUB};}}
    #metric {{font-size:19px; font-weight:550;}}
    #note {{color:{GOLD}; padding:4px 12px; background:#30272a;}}
    QLineEdit, QComboBox {{background:{SURFACE}; border:1px solid #33415a;
        border-radius:7px; padding:0px 10px; min-height:32px;}}
    QLineEdit:hover, QComboBox:hover {{border-color:#50637f;}}
    QLineEdit:focus, QComboBox:focus {{border-color:{MINT};}}
    QComboBox {{padding-right:24px;}}
    QComboBox::drop-down {{border:none; width:0px;}}
    QComboBox QAbstractItemView, QMenu {{background:#192335; color:{INK};
        border:1px solid #35445e; padding:5px; outline:none;}}
    QComboBox QAbstractItemView::item, QMenu::item {{min-height:26px; padding:4px 12px;}}
    QComboBox QAbstractItemView::item:selected, QMenu::item:selected {{background:#28405b;}}
    QPushButton {{background:#1e293b; border:1px solid #35435b; border-radius:7px;
        font-weight:500; padding:0px 12px; color:#dce6f5; min-height:32px;}}
    QPushButton:hover, QPushButton:checked {{background:#2a3850; border-color:#47607e;}}
    QPushButton:pressed {{background:#27374d;}}
    QPushButton:focus, QPushButton#icon:focus {{border-color:{MINT};}}
    QPushButton#icon {{background:transparent; padding:0; border:1px solid transparent; min-height:0;}}
    QPushButton#icon:hover, QPushButton#icon:checked {{background:#26354b;}}
    QPushButton#primary {{color:#08271f; background:{MINT}; font-weight:600; min-height:36px;
        padding:0 17px; border:1px solid #66f0ca; border-radius:8px;}}
    QPushButton#primary:hover {{background:#78f5d0;}}
    QPushButton#primary:pressed {{background:#31cfa7;}}
    QPushButton#primary:focus {{border-color:white;}}
    QPushButton#tab {{background:transparent; border:0; border-bottom:2px solid transparent;
        min-height:42px; padding:0 12px; color:{SUB}; border-radius:0;}}
    QPushButton#tab:hover {{color:{INK}; background:#1b2535;}}
    QPushButton#tab:checked {{color:{MINT}; border-bottom-color:{MINT};}}
    QPushButton#tab:focus {{background:#202c40;}}
    QPushButton:disabled, QPushButton#primary:disabled, QLineEdit:disabled, QComboBox:disabled
        {{color:#77869f; background:#182232; border-color:{LINE};}}
    QCheckBox {{color:#c7d4e7; spacing:8px;}}
    QPlainTextEdit {{background:#0f1521; color:#d8e5fa; font-family:'{MONO}'; font-size:14px;
        border:none; padding:6px 4px;}}
    QTableWidget {{background:{PANEL}; alternate-background-color:#161f2f;
        border:none; gridline-color:{LINE}; font-family:'{MONO}'; font-size:12px;
        selection-background-color:#193d40; selection-color:#a2ffe2; outline:none;}}
    QHeaderView {{background:#101724; border:0;}}
    QHeaderView::section {{background:#101724; padding:0 6px;
        color:{SUB}; font-size:12px; font-weight:500; border:0; border-bottom:1px solid {LINE};}}
    QHeaderView::section:hover {{background:#202c40;}}
    QSplitter::handle {{background:transparent;}}
    QSplitter::handle:hover {{background:#2a4653;}}
    QScrollBar {{background:#101622; border:none;}}
    QScrollBar:vertical {{width:9px;}}
    QScrollBar:horizontal {{height:9px;}}
    QScrollBar::handle {{background:#394963; border:2px solid #101622; border-radius:4px;
        min-width:25px; min-height:25px;}}
    QScrollBar::handle:hover {{background:#516781;}}
    QScrollBar::add-line, QScrollBar::sub-line {{width:0;height:0;}}
    QScrollBar::add-page, QScrollBar::sub-page {{background:transparent;}}
    QProgressBar {{background:{LINE}; border:none; border-radius:2px;}}
    QProgressBar::chunk {{background:{MINT}; border-radius:2px;}}
    QToolTip {{background:#202c40; color:{INK}; padding:6px; border:1px solid #3c4c67;}}
    """


# Small, scalable line icons. Using painter primitives avoids font and SVG plug-in dependencies.
_STROKES = {
    "editor": [[8, 6, 2, 12, 8, 18], [16, 6, 22, 12, 16, 18], [14, 3, 10, 21]],
    "open": [[2, 19, 2, 5, 9, 5, 11, 8, 20, 8, 20, 11], [2, 19, 6, 11, 23, 11, 19, 19, 2, 19]],
    "save": [
        [4, 3, 16, 3, 21, 8, 21, 21, 4, 21, 4, 3],
        [8, 3, 8, 9, 16, 9, 16, 3],
        [8, 21, 8, 14, 17, 14, 17, 21],
    ],
    "clear": [
        [3, 6, 21, 6],
        [6, 7, 7, 21, 17, 21, 18, 7],
        [9, 6, 9, 3, 15, 3, 15, 6],
        [10, 10, 10, 17],
        [14, 10, 14, 17],
    ],
    "export": [[12, 3, 12, 15], [7, 10, 12, 15, 17, 10], [4, 15, 4, 20, 20, 20, 20, 15]],
    "check": [[4, 12, 10, 18, 21, 6]],
    "plus": [[5, 12, 19, 12], [12, 5, 12, 19]],
    "minus": [[5, 12, 19, 12]],
    "fit": [[4, 9, 4, 4, 9, 4], [15, 4, 20, 4, 20, 9], [20, 15, 20, 20, 15, 20], [9, 20, 4, 20, 4, 15]],
    "up": [[6, 15, 12, 9, 18, 15]],
    "down": [[6, 9, 12, 15, 18, 9]],
    "copy": [[9, 8, 20, 8, 20, 21, 9, 21, 9, 8], [5, 16, 4, 16, 4, 3, 15, 3, 15, 4]],
    "bars": [[5, 20, 5, 13], [12, 20, 12, 4], [19, 20, 19, 9]],
    "wave": [[1, 12, 6, 12, 10, 3, 14, 21, 18, 12, 23, 12]],
    "chip": [[5, 5, 19, 5, 19, 19, 5, 19, 5, 5], [9, 9, 15, 9, 15, 15, 9, 15, 9, 9]],
    "sliders": [
        [3, 6, 8, 6],
        [12, 6, 21, 6],
        [3, 12, 14, 12],
        [18, 12, 21, 12],
        [3, 18, 6, 18],
        [10, 18, 21, 18],
    ],
    "circuit": [[2, 7, 6, 7], [10, 7, 22, 7], [2, 17, 14, 17], [18, 17, 22, 17], [16, 7, 16, 15]],
    "search": [[15, 15, 21, 21]],
    "grid": [[3, 4, 21, 4, 21, 20, 3, 20, 3, 4], [3, 10, 21, 10], [10, 10, 10, 20], [3, 15, 21, 15]],
    "columns": [[3, 5, 21, 5, 21, 19, 3, 19, 3, 5], [9, 5, 9, 19], [15, 5, 15, 19]],
    "help": [[9, 9, 9, 8, 11, 6.5, 14, 7, 15, 9, 14, 11, 12, 12, 12, 13.5], [12, 17, 12, 17.1]],
    "info": [[12, 11, 12, 17], [12, 7, 12, 7.1]],
}
_CIRCLES = {
    "sliders": [(10, 6, 2), (16, 12, 2), (8, 18, 2)],
    "circuit": [(8, 7, 2), (16, 17, 2)],
    "search": [(10, 10, 7)],
    "scope": [(12, 12, 9), (12, 12, 4)],
    "help": [(12, 12, 9.6)],
    "info": [(12, 12, 9.6)],
}


def icon(name, color=SUB, size=18):
    pix = QPixmap(2 * size, 2 * size)
    pix.fill(Qt.transparent)
    p = QPainter(pix)
    p.setRenderHint(QPainter.Antialiasing)
    p.scale(2 * size / 24, 2 * size / 24)
    p.setPen(QPen(QColor(color), 1.8, Qt.SolidLine, Qt.RoundCap, Qt.RoundJoin))
    for stroke in _STROKES.get(name, []):
        path = QPainterPath(QPointF(*stroke[:2]))
        for i in range(2, len(stroke), 2):
            path.lineTo(*stroke[i : i + 2])
        p.drawPath(path)
    for x, y, r in _CIRCLES.get(name, []):
        p.drawEllipse(QPointF(x, y), r, r)
    if name == "chip":
        for i in (8, 12, 16):
            for lo, hi in ((2, 5), (19, 22)):
                p.drawLine(i, lo, i, hi)
                p.drawLine(lo, i, hi, i)
    if name == "run":
        path = QPainterPath(QPointF(6, 4))
        path.lineTo(20, 12)
        path.lineTo(6, 20)
        path.closeSubpath()
        p.fillPath(path, QColor(color))
    if name == "logo":
        p.translate(12, 12)
        p.rotate(-34)
        for tint in (MINT, BLUE):
            p.setPen(QPen(QColor(tint), 1.55))
            p.drawEllipse(QRectF(-11, -5.6, 22, 11.2))
            p.rotate(90)
        p.setPen(Qt.NoPen)
        p.setBrush(QColor(MINT))
        p.drawEllipse(QPointF(0, 0), 2.5, 2.5)
    p.end()
    pix.setDevicePixelRatio(2)
    return QIcon(pix)


class Combo(W.QComboBox):
    def __init__(self, choices):
        super().__init__()
        self.setView(W.QListView())
        self.addItems(choices)
        self.setSizePolicy(W.QSizePolicy.Ignored, W.QSizePolicy.Fixed)
        self.setMinimumWidth(90)
        self.setCursor(Qt.PointingHandCursor)

    def paintEvent(self, event):
        super().paintEvent(event)
        p = QPainter(self)
        icon("down", SUB, 15).paint(p, self.width() - 24, (self.height() - 15) // 2, 15, 15)


class Switch(W.QCheckBox):
    """Native checkbox behavior with a high-contrast track and thumb."""

    def __init__(self, text):
        super().__init__(text)
        self.setStyleSheet("QCheckBox::indicator { width:34px; height:20px; image:none; }")
        self.setCursor(Qt.PointingHandCursor)

    def paintEvent(self, event):
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        p.setPen(QPen(QColor(INK), 1) if self.hasFocus() else Qt.NoPen)
        p.setBrush(QColor(MINT if self.isChecked() else "#475674"))
        p.drawRoundedRect(QRectF(1, self.height() / 2 - 9, 32, 18), 9, 9)
        p.setPen(Qt.NoPen)
        p.setBrush(QColor("#10352e" if self.isChecked() else INK))
        p.drawEllipse(QPointF(24 if self.isChecked() else 10, self.height() / 2), 6.5, 6.5)
        p.setPen(QColor(INK if self.isEnabled() else DIM))
        p.drawText(self.rect().adjusted(43, 0, 0, 0), Qt.AlignVCenter, self.text())


class QasmSyntax(QSyntaxHighlighter):
    _tokens = re.compile(r'//.*|/\*.*?\*/|"[^"]*"|\b[\w.]+\b|->|[@=]')
    _keywords = frozenset(
        {
            "openqasm",
            "include",
            "qreg",
            "creg",
            "qubit", "bit", "const", "let", "for", "in", "output",
            "uint", "int", "float", "angle", "sizeof",
            "ctrl", "negctrl", "inv", "pow", "gphase",
            "if",
            "measure",
            "gate",
            "barrier",
            "reset",
            "opaque",
        }
    )
    _gates = frozenset({k.lower() for k in GATE_SPECS} | {"u1", "u2", "u3", "i", "cnot"})

    def highlightBlock(self, line):
        if len(line) > 10000:
            return
        for m in self._tokens.finditer(line):
            token = m[0].lower()
            if token.startswith("/"):
                tint = DIM
            elif token.startswith('"'):
                tint = "#a6d79b"
            elif token[0].isdigit() or token == "pi":
                tint = GOLD
            elif token in self._keywords:
                tint = LILAC
            elif token in self._gates:
                tint = MINT
            elif token in ("->", "=", "@"):
                tint = BLUE
            else:
                continue
            fmt = QTextCharFormat()
            fmt.setForeground(QColor(tint))
            self.setFormat(m.start(), len(token), fmt)


class Gutter(W.QWidget):
    def paintEvent(self, event):
        e = self.parent()
        p = QPainter(self)
        p.setFont(font(12, mono=True))
        b = e.firstVisibleBlock()
        while b.isValid():
            y = e.blockBoundingGeometry(b).translated(e.contentOffset()).top()
            if y > self.height():
                break
            p.setPen(QColor(MINT if b == e.textCursor().block() else "#667893"))
            p.drawText(
                QRectF(0, y, self.width() - 12, e.blockBoundingRect(b).height()),
                Qt.AlignRight | Qt.AlignVCenter,
                str(b.blockNumber() + 1),
            )
            b = b.next()


class Editor(W.QPlainTextEdit):
    def __init__(self):
        super().__init__()
        self.setLineWrapMode(self.NoWrap)
        self.setTabStopDistance(34)
        self.setAccessibleName("OpenQASM source")
        self.highlighter = QasmSyntax(self.document())
        self.gutter = Gutter(self)
        self.blockCountChanged.connect(self._align)
        self.updateRequest.connect(lambda *_: self.gutter.update())
        self.cursorPositionChanged.connect(self._highlight)
        self._align()
        self._highlight()

    def _align(self):
        w = 26 + 8 * max(2, len(str(self.blockCount())))
        self.setViewportMargins(w, 0, 0, 0)
        self.gutter.setGeometry(0, self.viewport().y(), w, self.viewport().height())

    def resizeEvent(self, event):
        super().resizeEvent(event)
        self._align()

    def _highlight(self):
        line = W.QTextEdit.ExtraSelection()
        line.format.setBackground(QColor("#192537"))
        line.format.setProperty(QTextFormat.FullWidthSelection, True)
        line.cursor = self.textCursor()
        line.cursor.clearSelection()
        self.setExtraSelections([line])
        self.gutter.update()


def write(p, rect, text, tint=INK, size=12, bold=False, mono=False, align=Qt.AlignCenter):
    p.setPen(QColor(tint))
    p.setFont(font(size, bold, mono))
    p.drawText(QRectF(*rect), align, text)


class CircuitView(W.QAbstractScrollArea):
    """A bounded preview of the parser's primitive gate stream."""

    def __init__(self, ui=None):
        super().__init__()
        self.ui = ui or UiLanguage()
        self.setFrameShape(W.QFrame.NoFrame)
        self.setMouseTracking(True)
        self.setAccessibleName("Circuit diagram")
        self.zoom = 1.0
        self.n = 0
        self.ops = []
        self.hits = []
        self.message = "Reading circuit…"
        self.setMinimumHeight(68)

    def display(self, n, ops, message=""):
        self.n, self.ops, self.message = n, ops, message
        self.horizontalScrollBar().setValue(0)
        self.verticalScrollBar().setValue(0)
        self._layout()
        self.viewport().update()

    def zoom_by(self, delta):
        self.zoom = max(0.65, min(2.0, self.zoom + delta)) if delta else 1.0
        self._layout()
        self.viewport().update()

    def resizeEvent(self, event):
        super().resizeEvent(event)
        self._layout()

    def _layout(self):
        # Qubit wires and gate columns stay legible even on dense circuits.
        canvas = self.viewport()
        self.dx = min(185.0, max(54.0, (canvas.width() - 183) / max(1, len(self.ops)))) * self.zoom
        self.dy = min(64.0, max(37.0, (canvas.height() - 19) / max(1, self.n))) * self.zoom
        self.content_w = max(canvas.width(), int(182 + self.dx * len(self.ops)))
        for scroll, length, view in (
            (self.horizontalScrollBar(), self.content_w, canvas.width()),
            (self.verticalScrollBar(), min(2**31 - 1, int(self.n * self.dy + 18)), canvas.height()),
        ):
            scroll.setPageStep(view)
            scroll.setRange(0, max(0, length - view))

    def mouseMoveEvent(self, event):
        for rect, tip in self.hits:
            if rect.contains(QPointF(event.pos())):
                W.QToolTip.showText(event.globalPos(), tip, self.viewport())
                return
        W.QToolTip.hideText()

    def paintEvent(self, event):
        canvas = self.viewport()
        p = QPainter(canvas)
        p.setRenderHint(QPainter.Antialiasing)
        w, h = canvas.width(), canvas.height()
        p.fillRect(canvas.rect(), QColor(SURFACE))
        sx, sy = self.horizontalScrollBar().value(), self.verticalScrollBar().value()
        p.setPen(QPen(QColor("#243045"), 1.4, Qt.SolidLine, Qt.RoundCap))
        for i in range(8 - sx % 18, w, 18):
            for j in range(8 - sy % 18, h, 18):
                p.drawPoint(i, j)
        self.hits = []
        if not self.n:
            write(p, (10, 0, w - 20, h), self.ui(self.message), SUB, 13)
            return
        first = max(0, int(sy / self.dy) - 1)
        last = min(self.n, first + int(h / self.dy) + 4)

        def y(q):
            return max(9.0, (h - self.n * self.dy) / 2) + (q + 0.5) * self.dy - sy

        end = self.content_w - 56 - sx
        for q in range(first, last):
            cy = y(q)
            p.setPen(QPen(QColor("#49617e"), 1.4))
            p.drawLine(QPointF(82, cy), QPointF(end, cy))
            write(p, (5, cy - 12, 47, 24), f"q{q}", BLUE, 13, True, True)
            write(p, (51, cy - 12, 31, 24), "|0⟩", SUB, 13)
            # The output symbol denotes the neural readout for every wire.
            p.setPen(QPen(QColor("#7d8fac"), 1.5))
            p.setBrush(QColor("#1c293b"))
            p.drawRoundedRect(QRectF(end, cy - 12, 29, 24), 5, 5)
            p.drawArc(QRectF(end + 6, cy - 4, 17, 15), 0, 180 * 16)
            p.drawLine(QPointF(end + 14, cy + 4), QPointF(end + 20, cy - 6))
            self.hits.append((QRectF(end, cy - 12, 29, 24), self.ui(Message("Readout · q{}", q))))
        # Keep wire numbers in place while the gate stream scrolls.
        p.setClipRect(QRectF(82, 0, max(0, w - 82), h))
        side = min(38.0, 32 * self.zoom)
        for i, op in enumerate(self.ops):
            x = (82 + end - sx) / 2 + (i - (len(self.ops) - 1) / 2) * self.dx
            if x < 82 - side / 2 or x > w + 30:
                continue
            name = op.name.upper()
            qs = op.qubits
            color = LILAC if len(qs) > 1 else (GOLD if op.params else MINT)
            tip = self.ui(Message("Gate {}   {}", i + 1, format_gate_step(name, qs, op.params)))
            if len(qs) > 1:
                p.setPen(QPen(QColor(color), 2))
                if y(min(qs)) <= h and y(max(qs)) >= 0:
                    p.drawLine(QPointF(x, max(-15, y(min(qs)))), QPointF(x, min(h + 15, y(max(qs)))))
            for j, q in enumerate(qs):
                cy = y(q)
                if cy < -30 or cy > h + 30:
                    continue
                box = QRectF(x - side / 2, cy - side / 2, side, side)
                self.hits.append((box, tip))
                p.setPen(QPen(QColor(color), 1.7))
                p.setBrush(QColor("#282344"))
                if name in ("SWAP", "CSWAP") and j >= len(qs) - 2:
                    for sign in (-1, 1):
                        p.drawLine(QPointF(x - 7, cy - sign * 7), QPointF(x + 7, cy + sign * 7))
                elif j < len(qs) - 1 and name.startswith("C"):
                    p.setBrush(QColor(color))
                    p.drawEllipse(QPointF(x, cy), 5.5, 5.5)
                elif name in ("CNOT", "CX", "CCX"):
                    p.drawEllipse(box)
                    p.drawLine(QPointF(x - 9, cy), QPointF(x + 9, cy))
                    p.drawLine(QPointF(x, cy - 9), QPointF(x, cy + 9))
                else:
                    tag = name[1:] if name.startswith("C") and len(qs) > 1 else name
                    p.setBrush(
                        QColor(
                            "#133833" if color == MINT else "#3b3027" if color == GOLD else "#282344"
                        )
                    )
                    p.drawRoundedRect(box, 7, 7)
                    write(
                        p,
                        (box.x(), box.y(), side, side),
                        tag,
                        color,
                        min(15, int(side * 1.38 / len(tag))),
                        True,
                    )


def short_bits(bits, limit=14):
    if len(bits) <= limit:
        return bits
    m = (limit - 1) // 2
    return bits[:m] + "…" + bits[-m:]


class ReadoutChart(W.QAbstractScrollArea):
    """Paint only visible outcomes. Hover shows values and click selects a table row."""

    selected = pyqtSignal(str)

    def __init__(self, ui=None):
        super().__init__()
        self.ui = ui or UiLanguage()
        self.setFrameShape(W.QFrame.NoFrame)
        self.setMinimumHeight(132)
        self.setMouseTracking(True)
        self.setVerticalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        self.result = None
        self.mode = 0
        self.active = ""
        self.hover = -1
        self.busy = False

    def display(self, res, mode):
        self.result = res
        self.mode = mode
        self.hover = -1
        self.items = [] if res is None else (res["obs"] if mode == 2 else res["display_rows"])
        if res and mode != 2:
            keys = ("llm_mag", "exact_mag") if mode == 0 else ("llm_prob", "exact_prob", "sampled_p")
            peak = max((r[k] or 0 for r in self.items for k in keys), default=0.0)
            if peak <= 0:
                peak = 1.0
            scale = (Decimal(1).scaleb(peak.adjusted()) if isinstance(peak, Decimal)
                     else 10 ** max(-323, math.floor(math.log10(peak))))
            self.limit = next(
                x * scale for x in (1, 2, 3, 4, 5, 6, 8, 10, 12) if x * scale >= peak - peak / 10**10
            )
        self.horizontalScrollBar().setValue(0)
        self._layout()
        self.viewport().update()

    def _layout(self):
        w = self.viewport().width()
        self.left = 67
        phase = self.result and (self.result.get("llm_amp_map") is not None
                                 or self.result.get("exact_amp_map") is not None)
        self.right = 109 if self.mode == 0 and phase and w >= 570 and self.viewport().height() >= 164 else 18
        space = max(1, w - self.left - self.right)
        count = len(getattr(self, "items", ()))
        n = self.result["n"] if self.result else 0
        self.slot = max(58 if self.mode == 2 else max(54, min(n, 11) * 7 + 28), space / max(1, count))
        scroll = self.horizontalScrollBar()
        scroll.setPageStep(space)
        scroll.setSingleStep(int(self.slot))
        scroll.setRange(0, max(0, round(count * self.slot) - space))

    def resizeEvent(self, event):
        super().resizeEvent(event)
        self._layout()

    def highlight(self, bits):
        self.active = bits
        if self.mode != 2 and bits:
            i = next((i for i, r in enumerate(self.items) if r["bits"] == bits), None)
            if i is not None:
                bar = self.horizontalScrollBar()
                lo, hi = i * self.slot, (i + 1) * self.slot
                if lo < bar.value() or hi > bar.value() + bar.pageStep() + 0.5:
                    bar.setValue(round((lo + hi - bar.pageStep()) / 2))
        self.viewport().update()

    def _index(self, pos):
        if (
            self.result is None
            or pos.y() < 30
            or not self.left <= pos.x() <= self.viewport().width() - self.right
        ):
            return -1
        index = int((pos.x() - self.left + self.horizontalScrollBar().value()) / self.slot)
        return index if 0 <= index < len(self.items) else -1

    def mouseMoveEvent(self, event):
        i = self._index(event.pos())
        if i != self.hover:
            self.hover = i
            self.viewport().update()
        self.viewport().setCursor(
            Qt.PointingHandCursor if i >= 0 and self.mode != 2 else Qt.ArrowCursor
        )
        if i < 0:
            W.QToolTip.hideText()
            return
        row = self.items[i]
        if self.mode == 2:
            lines = [self.ui(Message("Qubit {}", i))] + [
                f"{k}    {v:+.5f}" for k, v in zip(("X", "Y", "Z", "ZZ"), row[:4])
            ]
        else:
            lines = [f"|{short_bits(row['bits'], 40)}⟩"]
            amp_label = "Estimated amplitude" if self.result.get("wid_projected") else "Exact"
            if row["count"] is not None:
                lines[0] += "    ·    " + self.ui(Message("{:,} shots", row["count"]))
            if self.mode == 0:
                if row["llm_amp"] is None and row["llm_mag"] is not None:
                    lines.append(f"{self.ui('Est. |ψ|')}    {format_flex(row['llm_mag'])}")
                elif row["llm_amp"] is not None:
                    lines.append(
                        f"{self.ui('Model')}    {format_flex(row['llm_mag'])}    {format_phase_pi(row['llm_amp'])}"
                    )
                if row["exact_amp"] is not None:
                    lines.append(
                        f"{self.ui(amp_label)}    {format_flex(row['exact_mag'])}    {format_phase_pi(row['exact_amp'])}"
                    )
            else:
                for label, key in (
                    ("Model", "llm_prob"),
                    ("Sampled", "sampled_p"),
                    ("Est. P" if self.result.get("wid_projected") else "Exact", "exact_prob"),
                ):
                    if row[key] is not None:
                        v = row[key]
                        value = format_flex(v) if 0 < v < 1e-8 else f"{v:.6%}"
                        lines.append(f"{self.ui(label)}    {value}")
        W.QToolTip.showText(event.globalPos(), "\n".join(lines), self.viewport())

    def leaveEvent(self, event):
        self.hover = -1
        self.viewport().update()
        super().leaveEvent(event)

    def mousePressEvent(self, event):
        i = self._index(event.pos())
        if i >= 0 and self.mode != 2:
            self.selected.emit(self.items[i]["bits"])
        super().mousePressEvent(event)

    def _empty(self, p, w, h):
        cy = h * 0.43
        spread = min(w * 0.45, 415)
        height = min(h * 0.185, 85)
        glow = QRadialGradient(w / 2, cy, spread)
        glow.setColorAt(0, QColor(49, 115, 137, 48))
        glow.setColorAt(1, QColor(49, 115, 137, 0))
        p.fillRect(self.viewport().rect(), glow)
        # A deterministic interference pattern, independent of the simulator.
        for i in range(28):
            t = i / 27
            wave = QPainterPath()
            for j in range(321):
                x = (j - 160) / 160
                envelope = (1 - x * x) ** 3
                y = (math.sin(8 * x + 3.6 * t) * 0.74 + math.sin(16 * x - 4 * t) * 0.35) * envelope
                xx, yy = w / 2 + spread * x, cy + height * y
                if j == 0:
                    wave.moveTo(xx, yy)
                else:
                    wave.lineTo(xx, yy)
            col = QColor.fromRgbF(
                0.27 + 0.39 * t, 0.91 - 0.31 * t, 0.77 + 0.22 * t, 0.32 + 0.42 * abs(2 * t - 1)
            )
            p.setPen(QPen(col, 1.05))
            p.drawPath(wave)
        write(
            p,
            (0, cy + height + 14, w, 28),
            self.ui("Running circuit…" if self.busy else "Ready to simulate"),
            INK,
            19,
            True,
        )
        write(
            p,
            (0, cy + height + 45, w, 22),
            self.ui("Results will appear here." if self.busy
                    else "Run a circuit to explore its quantum states."),
            SUB,
            13,
        )

    def _wheel(self, p, x, y, r):
        grad = QConicalGradient(x, y, 0)
        for i in range(25):
            grad.setColorAt(i / 24, QColor(phase_to_hex(math.pi * i / 12)))
        p.setPen(Qt.NoPen)
        p.setBrush(grad)
        p.drawEllipse(QPointF(x, y), r, r)
        p.setBrush(QColor(PANEL))
        p.drawEllipse(QPointF(x, y), r - 7, r - 7)
        write(p, (x - 16, y - 12, 32, 24), "φ", INK, 16)
        for dx, dy, label in (
            (0, -r - 12, "+π/2"),
            (0, r + 12, "−π/2"),
            (-r - 12, 0, "π"),
            (r + 12, 0, "0"),
        ):
            write(p, (x + dx - 20, y + dy - 9, 40, 18), label, SUB, 11)
        write(p, (x - 40, y + r + 22, 80, 18), self.ui("Phase"), DIM, 11)

    def paintEvent(self, event):
        canvas = self.viewport()
        p = QPainter(canvas)
        p.setRenderHint(QPainter.Antialiasing)
        w, h = canvas.width(), canvas.height()
        p.fillRect(canvas.rect(), QColor(PANEL))
        if not self.result:
            self._empty(p, w, h)
            return
        mode = self.mode
        exact_only = self.result.get("exact_amp_map") is not None
        has_exact = self.result["exact_amps" if mode == 0 else "exact_probs"] is not None
        if mode == 2:
            legend = [("⟨X⟩", MINT), ("⟨Y⟩", BLUE), ("⟨Z⟩", LILAC), ("⟨ZZ⟩", GOLD)]
        elif self.result.get("magnitude_estimates"):
            legend = [("Est. |ψ|", MINT)] if mode == 0 else [("Est. P", MINT), ("Sampled", BLUE)]
        elif self.result.get("wid_overlap"):
            legend = [("|Overlap|", MINT)] if mode == 0 else [("|Overlap|²", LILAC)]
        elif exact_only:
            projected = self.result.get("wid_projected")
            legend = [("Est. |ψ|" if projected else "Exact |ψ|", MINT)] if mode == 0 else [
                ("Est. P" if projected else "Exact", LILAC)]
            if mode == 1 and not self.result.get("top_only"):
                legend.insert(0, ("Sampled", BLUE))
        elif self.result.get("llm_amp_map") is None:
            legend = [("Sampled", BLUE)]
        else:
            legend = [("Model |ψ|  ·  phase color" if mode == 0 else "Model", MINT)]
            if mode == 1:
                legend.append(("Sampled", BLUE))
            if has_exact:
                legend.append(("Exact", LILAC))
        x = 20
        for label, col in legend:
            label = self.ui(label)
            p.setPen(Qt.NoPen)
            if mode == 0 and col == MINT and (exact_only or self.result.get("llm_amp_map") is not None):
                spectrum = QLinearGradient(x, 14, x + 10, 24)
                for k, tint in enumerate((MINT, BLUE, LILAC)):
                    spectrum.setColorAt(k / 2, QColor(tint))
                p.setBrush(spectrum)
            else:
                p.setBrush(QColor(col))
            p.drawRoundedRect(QRectF(x, 15, 9, 9), 2, 2)
            write(p, (x + 15, 7, 180, 24), label, SUB, 12, align=Qt.AlignLeft | Qt.AlignVCenter)
            x += 29 + p.fontMetrics().horizontalAdvance(label)
        if self.right > 20:
            self._wheel(p, w - 54, h / 2 - 6, 24)
        top, bottom = 47, h - 32
        height = max(1, bottom - top)
        width = w - self.left - self.right
        if width < 10 or height < 10:
            return
        ticks = 4 if height > 86 else 2
        for j in range(ticks + 1):
            y = top + j * height / ticks
            if mode == 2:
                txt = f"{1 - 2 * j / ticks:g}"
            else:
                v = self.limit * (ticks - j) / ticks
                txt = (
                    (f"{v:.4g}" if mode == 0 else f"{v:.1%}")
                    if v >= 0.001
                    else ("0" if not v else f"{v:.1e}")
                )
            write(
                p,
                (0, y - 10, self.left - 10, 20),
                txt,
                DIM,
                11,
                mono=True,
                align=Qt.AlignRight | Qt.AlignVCenter,
            )
            p.setPen(
                QPen(
                    QColor("#344159" if j == ticks or (mode == 2 and j == ticks // 2) else "#263248"), 1
                )
            )
            p.drawLine(QPointF(self.left, y), QPointF(self.left + width, y))
        p.setClipRect(QRectF(self.left, 28, width, h - 28))
        offset = self.horizontalScrollBar().value()
        start = int(offset / self.slot)
        for i in range(start, min(len(self.items), start + int(width / self.slot) + 2)):
            row = self.items[i]
            cx = self.left + (i + 0.5) * self.slot - offset
            selected = mode != 2 and self.active == row["bits"]
            if i == self.hover or selected:
                p.setPen(Qt.NoPen)
                p.setBrush(QColor(82, 213, 187, 21 if selected else 11))
                p.drawRoundedRect(
                    QRectF(cx - self.slot / 2 + 3, top - 13, self.slot - 6, height + 38), 6, 6
                )
            if mode == 2:
                values = row[:4]
                label = f"q{i}"
                origin = top + height / 2
            else:
                label = f"|{short_bits(row['bits'], 11)}⟩"
                keys = (
                    ("llm_mag", "exact_mag") if mode == 0 else ("llm_prob", "sampled_p", "exact_prob")
                )
                values = [row[k] for k in keys if row[k] is not None]
                origin = bottom
            count = len(values)
            step = min(49, self.slot * 0.72 / count)
            bw = max(3, step * 0.82)
            for j, v in enumerate(values):
                x = cx + (j - (count - 1) / 2) * step
                bar_height = v * height / 2 if mode == 2 else _bar_fraction(v, self.limit) * height
                y = origin - bar_height
                color = legend[j][1]
                if mode == 0 and (exact_only or row["llm_phase"] is not None):
                    angle = row["llm_phase" if j == 0 and not exact_only else "exact_phase"]
                    if j == 0:
                        color = phase_to_hex(angle, 72, 63)
                    if v > (0 if self.result.get("triple_moments") is not None else 1e-6) and bw > 11:
                        p.setPen(QPen(QColor(color), 1.3))
                        p.setBrush(QColor(PANEL))
                        p.drawEllipse(QPointF(x, y - 9), 5.5, 5.5)
                        p.drawLine(
                            QPointF(x, y - 9),
                            QPointF(x + 5 * math.cos(angle), y - 9 - 5 * math.sin(angle)),
                        )
                grad = QLinearGradient(x, y, x, origin)
                grad.setColorAt(0, QColor(color))
                shade = QColor(color)
                shade.setAlpha(90 if color == LILAC else 125)
                grad.setColorAt(1, shade)
                p.setPen(Qt.NoPen)
                p.setBrush(grad)
                if abs(bar_height) > 0.3:
                    p.drawRoundedRect(QRectF(x - bw / 2, min(y, origin), bw, abs(bar_height)), 3, 3)
            write(
                p,
                (cx - self.slot / 2, bottom + 5, self.slot, 21),
                label,
                MINT if selected else SUB,
                12,
                True,
                True,
            )
