"""
simulator_app.py
================
HELIX-OS — DNA 헤어핀 접힘 실시간 시뮬레이터 (네이티브 데스크톱 GUI).

기존 파이썬 엔진(sequence/chain/energy/simulation/analysis)을 그대로 구동한다.
LangevinSimulator 를 한 스텝씩 진행시키며 비드 좌표를 읽어 홀로그램으로 렌더링하고,
접힘 정도 Q·에너지·형성 염기쌍 수를 실시간 HUD 로 표시한다.

실행:
    pip install PySide6 pyqtgraph numpy scipy
    python simulator_app.py

조작:
    - 홀로그램 영역 드래그: 3D 회전 / 휠: 줌
    - 온도 슬라이더: 왼쪽(FOLD) ~ 오른쪽(MELT)
    - FOLD / MELT 버튼, PLAY·PAUSE, RESET, 서열 A/B/C 전환
"""

from __future__ import annotations
import os
import sys
from collections import deque

import numpy as np

# 같은 폴더의 엔진 모듈을 import 할 수 있도록 경로 추가
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from sequence import benchmark_sequences            # noqa: E402
from chain import BeadChain                          # noqa: E402
from energy import EnergyFunction                    # noqa: E402
from simulation import LangevinSimulator             # noqa: E402
from analysis import calc_q_score                    # noqa: E402

from PySide6 import QtCore, QtGui, QtWidgets         # noqa: E402
import pyqtgraph as pg                               # noqa: E402

# ----------------------------------------------------------------------
# 색상 / 테마
# ----------------------------------------------------------------------
BG      = (5, 8, 15)
CYAN    = (56, 232, 255)
AMBER   = (255, 178, 77)
RED     = (255, 90, 77)
GREEN   = (118, 255, 176)
WHITE   = (255, 255, 255)
DIM     = "#5d8ea0"
TXT     = "#bfeefc"

pg.setConfigOptions(antialias=True, background=BG, foreground=TXT)

# 로고 이미지 경로 — 이 파일과 같은 폴더에 'logo.png' 를 두면 자동으로 사용된다.
# 다른 파일명/경로를 쓰려면 아래 값을 바꾸면 된다 (절대경로도 가능).
LOGO_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "logo.png")

QSS = f"""
QWidget {{ background:#05080f; color:{TXT};
  font-family:'Chakra Petch','Menlo','Consolas',monospace; font-size:12px; }}
#title {{ font-size:22px; font-weight:700; letter-spacing:3px; color:#eafcff; }}
#subtitle {{ font-size:12px; color:#38e8ff; }}
#tag {{ font-size:10px; color:{DIM}; letter-spacing:4px; }}
#state {{ font-size:28px; font-weight:700; letter-spacing:2px; color:#ffb24d; }}
#statline {{ font-size:11px; color:{DIM}; letter-spacing:2px; }}
.panel {{ background:rgba(10,18,30,0.55); border:1px solid rgba(56,232,255,0.28); }}
QLabel#lab {{ font-size:10px; color:{DIM}; letter-spacing:3px; }}
QPushButton {{ font-weight:600; letter-spacing:1px; color:{TXT};
  background:rgba(56,232,255,0.07); border:1px solid rgba(56,232,255,0.28);
  padding:7px 12px; }}
QPushButton:hover {{ background:rgba(56,232,255,0.18); color:#eafcff; }}
QPushButton:checked {{ background:#38e8ff; color:#04222b; border-color:#38e8ff; }}
QPushButton#melt:hover {{ background:rgba(255,90,77,0.22); border-color:rgba(255,90,77,0.6); }}
QSlider::groove:horizontal {{ height:4px; background:#0e3340; border-radius:2px; }}
QSlider::sub-page:horizontal {{ height:4px; background:#38e8ff; border-radius:2px; }}
QSlider::handle:horizontal {{ width:14px; height:14px; margin:-6px 0; border-radius:7px;
  background:#eafcff; border:2px solid #38e8ff; }}
"""


# ----------------------------------------------------------------------
# 방사형 Q 게이지 (QPainter 로 직접 그림)
# ----------------------------------------------------------------------
class LogoBadge(QtWidgets.QWidget):
    """외부 이미지 없이 그리는 DNA 이중나선 엠블럼 (HUD 테마에 맞춘 벡터 로고).

    자신만의 로고 이미지를 쓰려면 LogoBadge 대신 아래처럼 QLabel + QPixmap 을 쓰면 된다::

        logo = QtWidgets.QLabel()
        pix = QtGui.QPixmap("logo.png").scaled(46, 46,
                QtCore.Qt.KeepAspectRatio, QtCore.Qt.SmoothTransformation)
        logo.setPixmap(pix)
    """

    def __init__(self, size=48, parent=None):
        super().__init__(parent)
        self.setFixedSize(size, size)

    def paintEvent(self, _):
        import math
        p = QtGui.QPainter(self)
        p.setRenderHint(QtGui.QPainter.Antialiasing)
        w = self.width()
        cx, cy = w / 2, w / 2
        r = w / 2 - 3
        # 외곽 링
        p.setPen(QtGui.QPen(QtGui.QColor(*CYAN, 110), 1.5))
        p.setBrush(QtGui.QColor(56, 232, 255, 18))
        p.drawEllipse(QtCore.QPointF(cx, cy), r, r)
        # 이중나선 두 가닥 + 가로대
        amp = r * 0.42
        top, bot = cy - r * 0.72, cy + r * 0.72
        n = 26
        path1, path2 = QtGui.QPainterPath(), QtGui.QPainterPath()
        pts1, pts2 = [], []
        for k in range(n + 1):
            t = k / n
            y = top + (bot - top) * t
            ph = t * math.pi * 2.0
            x1 = cx + amp * math.sin(ph)
            x2 = cx + amp * math.sin(ph + math.pi)
            pts1.append((x1, y)); pts2.append((x2, y))
            (path1.moveTo if k == 0 else path1.lineTo)(x1, y)
            (path2.moveTo if k == 0 else path2.lineTo)(x2, y)
        # 가로대 (염기쌍)
        for k in range(2, n - 1, 4):
            x1, y1 = pts1[k]; x2, y2 = pts2[k]
            col = AMBER if (k // 4) % 2 else GREEN
            p.setPen(QtGui.QPen(QtGui.QColor(*col, 200), 1.4))
            p.drawLine(QtCore.QPointF(x1, y1), QtCore.QPointF(x2, y2))
        # 가닥
        p.setPen(QtGui.QPen(QtGui.QColor(*CYAN, 235), 2.0))
        p.drawPath(path1)
        p.setPen(QtGui.QPen(QtGui.QColor(255, 255, 255, 220), 2.0))
        p.drawPath(path2)


# ----------------------------------------------------------------------
# 방사형 Q 게이지 (QPainter 로 직접 그림)
# ----------------------------------------------------------------------
class QGauge(QtWidgets.QWidget):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setFixedSize(108, 108)
        self._q = 0.0

    def setValue(self, q: float):
        self._q = max(0.0, min(1.0, q))
        self.update()

    def paintEvent(self, _):
        p = QtGui.QPainter(self)
        p.setRenderHint(QtGui.QPainter.Antialiasing)
        rect = QtCore.QRectF(12, 12, 84, 84)
        start = 225 * 16
        span = -270 * 16
        # 배경 호
        pen = QtGui.QPen(QtGui.QColor(56, 232, 255, 40), 7)
        pen.setCapStyle(QtCore.Qt.RoundCap)
        p.setPen(pen)
        p.drawArc(rect, start, span)
        # 값 호 (그라디언트)
        grad = QtGui.QConicalGradient(54, 54, 225)
        grad.setColorAt(0.0, QtGui.QColor(*CYAN))
        grad.setColorAt(0.75, QtGui.QColor(*AMBER))
        pen2 = QtGui.QPen(QtGui.QBrush(grad), 7)
        pen2.setCapStyle(QtCore.Qt.RoundCap)
        p.setPen(pen2)
        p.drawArc(rect, start, int(span * max(0.001, self._q)))
        # 중앙 텍스트
        p.setPen(QtGui.QColor(*CYAN))
        f = QtGui.QFont("Chakra Petch", 14, QtGui.QFont.Bold)
        p.setFont(f)
        p.drawText(self.rect(), QtCore.Qt.AlignCenter, f"{int(self._q*100)}%")


# ----------------------------------------------------------------------
# 3D 홀로그램 뷰 (numpy 로 회전·투영, 순수 2D pyqtgraph 렌더 → OpenGL 불필요)
# ----------------------------------------------------------------------
class Hologram(pg.PlotWidget):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.hideAxis("bottom"); self.hideAxis("left")
        self.setMouseEnabled(False, False)
        self.setMenuEnabled(False)
        self.setAspectLocked(True)
        self.getViewBox().setBackgroundColor(BG)

        self.az = 0.6      # 방위각
        self.el = 0.35     # 고도각
        self.zoom = 1.0
        self._last = None
        self._auto = True
        self._idle = 0

        # 렌더 아이템 (뒤 → 앞 순서)
        self.glow = pg.ScatterPlotItem(pxMode=True, pen=None)
        self.glow.setZValue(-3)
        self.backbone = pg.PlotCurveItem(pen=pg.mkPen((111, 233, 255, 150), width=2))
        self.backbone.setZValue(-2)
        self.links = pg.PlotCurveItem(pen=pg.mkPen((255, 255, 255, 220), width=2), connect="pairs")
        self.links.setZValue(-1)
        self.core = pg.ScatterPlotItem(pxMode=True, pen=None)
        self.core.setZValue(1)
        for it in (self.glow, self.backbone, self.links, self.core):
            self.addItem(it)

    # ---- 마우스 회전 / 줌 ----
    def mousePressEvent(self, ev):
        self._last = ev.position() if hasattr(ev, "position") else ev.localPos()
        self._auto = False; self._idle = 0

    def mouseMoveEvent(self, ev):
        if self._last is None:
            return
        pos = ev.position() if hasattr(ev, "position") else ev.localPos()
        self.az -= (pos.x() - self._last.x()) * 0.01
        self.el += (pos.y() - self._last.y()) * 0.01
        self.el = max(-1.45, min(1.45, self.el))
        self._last = pos

    def mouseReleaseEvent(self, _):
        self._last = None

    def wheelEvent(self, ev):
        d = ev.angleDelta().y()
        self.zoom *= 0.9 if d > 0 else 1.1
        self.zoom = max(0.4, min(3.0, self.zoom))

    # ---- 프레임 업데이트 ----
    def update_frame(self, pos, colors, native, formed_mask, pulse):
        if not self._last:
            self._idle += 1
            if self._idle > 120:
                self._auto = True
        if self._auto:
            self.az += 0.004

        c = pos.mean(axis=0)
        q = pos - c
        ca, sa = np.cos(self.az), np.sin(self.az)
        ce, se = np.cos(self.el), np.sin(self.el)
        Ry = np.array([[ca, 0, sa], [0, 1, 0], [-sa, 0, ca]])
        Rx = np.array([[1, 0, 0], [0, ce, -se], [0, se, ce]])
        r = q @ (Rx @ Ry).T
        X, Y, Z = r[:, 0], r[:, 1], r[:, 2]

        # 깊이 큐: 뒤쪽은 작고 어둡게
        if np.ptp(Z) > 1e-6:
            zn = (Z - Z.min()) / np.ptp(Z)
        else:
            zn = np.ones_like(Z)
        order = np.argsort(Z)        # 먼 것부터 그리기

        core_spots, glow_spots = [], []
        for i in order:
            base = 15 + 10 * zn[i]
            cr, cg, cb = colors[i]
            a = int(150 + 105 * zn[i])
            core_spots.append({"pos": (X[i], Y[i]), "size": base,
                               "brush": pg.mkBrush(cr, cg, cb, a)})
            glow_spots.append({"pos": (X[i], Y[i]), "size": base * 2.6,
                               "brush": pg.mkBrush(cr, cg, cb, int(34 + 26 * zn[i]))})
        self.core.setData(core_spots)
        self.glow.setData(glow_spots)
        self.backbone.setData(X, Y)

        # 형성된 염기쌍 링크만 표시 (pulse 로 밝기 진동)
        lx, ly = [], []
        for k, (i, j) in enumerate(native):
            if formed_mask[k]:
                lx += [X[i], X[j]]; ly += [Y[i], Y[j]]
        self.links.setData(np.array(lx), np.array(ly))
        self.links.setPen(pg.mkPen(255, 255, 255, int(120 + 120 * pulse), width=2))

        # 범위 고정 (줌)
        R = (np.abs(np.concatenate([X, Y])).max() + 1.5) * self.zoom
        self.setRange(xRange=(-R, R), yRange=(-R, R), padding=0)


# ----------------------------------------------------------------------
# 메인 윈도우
# ----------------------------------------------------------------------
class HelixWindow(QtWidgets.QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("GSHS DNA Hairpin Folding Engine")
        self.resize(1180, 760)
        self.setStyleSheet(QSS)

        self.kT = 0.90
        self.substeps = 12
        self.running = True
        self.seq_key = "A"
        self.ehist = deque(maxlen=160)
        self._pulse = 0.0

        self._build_engine(self.seq_key)
        self._build_ui()

        self.timer = QtCore.QTimer(self)
        self.timer.timeout.connect(self._tick)
        self.timer.start(16)

    # ---- 엔진 ----
    def _build_engine(self, key):
        self.dna = benchmark_sequences()[key]
        self.native = self.dna.find_native_pairs()
        five, three = self.dna.stem_indices
        loop = set(self.dna.loop_indices)
        five, three = set(five), set(three)
        self.colors = []
        for i in range(self.dna.length):
            if i in five:
                self.colors.append(CYAN)
            elif i in three:
                self.colors.append(AMBER)
            else:
                self.colors.append(GREEN)
        rng = np.random.default_rng()
        self.chain = BeadChain(self.dna, rng=rng)
        self.chain.create_initial_chain(mode="random", jitter=0.6)
        self.energy = EnergyFunction(self.dna)
        self.sim = LangevinSimulator(self.chain, self.energy,
                                     temperature=self.kT, dt=0.003, rng=rng)
        self.sim.minimize(n_steps=200)
        self.step_count = 0
        self.ehist.clear()

    # ---- UI ----
    def _build_ui(self):
        central = QtWidgets.QWidget()
        self.setCentralWidget(central)
        root = QtWidgets.QVBoxLayout(central)
        root.setContentsMargins(18, 14, 18, 14)
        root.setSpacing(12)

        # 상단 바: 로고 + 타이틀 + 상태
        top = QtWidgets.QHBoxLayout()
        self.logo = self._make_logo(70)
        top.addWidget(self.logo, 0, QtCore.Qt.AlignVCenter)
        top.addSpacing(12)
        tl = QtWidgets.QVBoxLayout()
        t1 = QtWidgets.QLabel("GSHS DNA Hairpin Folding Engine"); t1.setObjectName("title")
        t2 = QtWidgets.QLabel("GYEONGGI SCIENCE HIGH SCHOOL FOR THE GIFTED"); t2.setObjectName("subtitle")
        t3 = QtWidgets.QLabel("◇ COARSE-GRAINED LANGEVIN DYNAMICS · LIVE"); t3.setObjectName("tag")
        for w in (t1, t2, t3):
            tl.addWidget(w)
        top.addLayout(tl); top.addStretch(1)

        sr = QtWidgets.QVBoxLayout(); sr.setAlignment(QtCore.Qt.AlignRight)
        self.lbState = QtWidgets.QLabel("INIT"); self.lbState.setObjectName("state")
        self.lbState.setAlignment(QtCore.Qt.AlignRight)
        self.lbStat = QtWidgets.QLabel(""); self.lbStat.setObjectName("statline")
        self.lbStat.setAlignment(QtCore.Qt.AlignRight)
        sr.addWidget(self.lbState); sr.addWidget(self.lbStat)
        top.addLayout(sr)
        root.addLayout(top)

        # 중앙: 좌측 메트릭 + 홀로그램
        mid = QtWidgets.QHBoxLayout(); mid.setSpacing(12)

        left = QtWidgets.QVBoxLayout(); left.setSpacing(12)
        # Q 게이지 카드
        gcard = self._card()
        gl = QtWidgets.QVBoxLayout(gcard)
        gl.addWidget(self._lab("FOLDING ORDER  Q"))
        grow = QtWidgets.QHBoxLayout()
        self.gauge = QGauge()
        grow.addWidget(self.gauge)
        gright = QtWidgets.QVBoxLayout()
        self.lbPairs = QtWidgets.QLabel("0")
        self.lbPairs.setStyleSheet("font-size:26px;font-weight:700;color:#76ffb0;")
        self.lbPairsD = QtWidgets.QLabel("/ 0 base pairs"); self.lbPairsD.setStyleSheet(f"color:{DIM};")
        gright.addStretch(1); gright.addWidget(self.lbPairs); gright.addWidget(self.lbPairsD); gright.addStretch(1)
        grow.addLayout(gright); grow.addStretch(1)
        gl.addLayout(grow)
        left.addWidget(gcard)

        # 에너지 카드
        ecard = self._card()
        el = QtWidgets.QVBoxLayout(ecard)
        el.addWidget(self._lab("TOTAL ENERGY  (kT)"))
        self.lbE = QtWidgets.QLabel("0.0")
        self.lbE.setStyleSheet("font-size:18px;font-weight:600;color:#ffb24d;")
        el.addWidget(self.lbE)
        self.spark = pg.PlotWidget()
        self.spark.setFixedHeight(70); self.spark.setMouseEnabled(False, False)
        self.spark.hideAxis("bottom"); self.spark.hideAxis("left"); self.spark.setMenuEnabled(False)
        self.sparkCurve = self.spark.plot(pen=pg.mkPen(AMBER, width=2))
        el.addWidget(self.spark)
        left.addWidget(ecard)

        # 범례 카드
        lcard = self._card()
        ll = QtWidgets.QVBoxLayout(lcard)
        ll.addWidget(self._lab("STRAND MAP"))
        for txt, col in [("5′ STEM", CYAN), ("3′ STEM", AMBER), ("LOOP", GREEN), ("FORMED PAIR", WHITE)]:
            row = QtWidgets.QLabel(f"●  {txt}")
            row.setStyleSheet(f"color:rgb{col};")
            ll.addWidget(row)
        left.addWidget(lcard)
        left.addStretch(1)

        leftw = QtWidgets.QWidget(); leftw.setLayout(left); leftw.setFixedWidth(238)
        mid.addWidget(leftw)

        self.holo = Hologram()
        self.holo.setStyleSheet("border:1px solid rgba(56,232,255,0.28);")
        mid.addWidget(self.holo, 1)
        root.addLayout(mid, 1)

        # 하단 컨트롤 바
        dock = self._card()
        dl = QtWidgets.QHBoxLayout(dock); dl.setSpacing(18)

        # 서열
        seqcol = QtWidgets.QVBoxLayout()
        seqcol.addWidget(self._lab("SEQUENCE"))
        seqrow = QtWidgets.QHBoxLayout()
        self.seqBtns = {}
        for k, t in [("A", "A·4bp"), ("B", "B·6bp"), ("C", "C·8bp")]:
            b = QtWidgets.QPushButton(t); b.setCheckable(True)
            b.setChecked(k == "A")
            b.clicked.connect(lambda _=False, kk=k: self._set_seq(kk))
            self.seqBtns[k] = b; seqrow.addWidget(b)
        seqcol.addLayout(seqrow); dl.addLayout(seqcol)

        # 온도
        tcol = QtWidgets.QVBoxLayout()
        thead = QtWidgets.QHBoxLayout()
        thead.addWidget(self._lab("TEMPERATURE")); thead.addStretch(1)
        self.lbT = QtWidgets.QLabel("0.90 kT"); self.lbT.setStyleSheet("color:#38e8ff;")
        thead.addWidget(self.lbT)
        tcol.addLayout(thead)
        self.tempSld = QtWidgets.QSlider(QtCore.Qt.Horizontal)
        self.tempSld.setMinimum(20); self.tempSld.setMaximum(250); self.tempSld.setValue(90)
        self.tempSld.setFixedWidth(200)
        self.tempSld.valueChanged.connect(self._set_temp)
        tcol.addWidget(self.tempSld)
        hint = QtWidgets.QLabel("FOLD ◄                 ► MELT")
        hint.setStyleSheet(f"color:{DIM};font-size:10px;")
        tcol.addWidget(hint)
        dl.addLayout(tcol)

        # 구동
        dcol = QtWidgets.QVBoxLayout()
        dcol.addWidget(self._lab("DRIVE"))
        drow = QtWidgets.QHBoxLayout()
        self.btnPlay = QtWidgets.QPushButton("❚❚ PAUSE"); self.btnPlay.setCheckable(True); self.btnPlay.setChecked(True)
        self.btnPlay.clicked.connect(self._toggle_play)
        b_reset = QtWidgets.QPushButton("⟲ RESET"); b_reset.clicked.connect(self._reset)
        b_fold = QtWidgets.QPushButton("❄ FOLD"); b_fold.clicked.connect(lambda: self._preset(85))
        b_melt = QtWidgets.QPushButton("🔥 MELT"); b_melt.setObjectName("melt"); b_melt.clicked.connect(lambda: self._preset(185))
        for b in (self.btnPlay, b_reset, b_fold, b_melt):
            drow.addWidget(b)
        dcol.addLayout(drow); dl.addLayout(dcol)

        # 속도
        scol = QtWidgets.QVBoxLayout()
        shead = QtWidgets.QHBoxLayout()
        shead.addWidget(self._lab("SIM SPEED")); shead.addStretch(1)
        self.lbSpeed = QtWidgets.QLabel("×12"); self.lbSpeed.setStyleSheet("color:#38e8ff;")
        shead.addWidget(self.lbSpeed)
        scol.addLayout(shead)
        self.speedSld = QtWidgets.QSlider(QtCore.Qt.Horizontal)
        self.speedSld.setMinimum(1); self.speedSld.setMaximum(40); self.speedSld.setValue(12)
        self.speedSld.setFixedWidth(130)
        self.speedSld.valueChanged.connect(self._set_speed)
        scol.addWidget(self.speedSld)
        scol.addWidget(QtWidgets.QLabel(""))
        dl.addLayout(scol)
        dl.addStretch(1)

        root.addWidget(dock)

    def _make_logo(self, size):
        """logo.png 가 있으면 그 이미지를, 없으면 벡터 엠블럼을 로고로 사용한다.

        고해상도(레티나) 화면에서 흐려지지 않도록 디스플레이 배율(devicePixelRatio)
        만큼 큰 비트맵으로 그린 뒤 배율을 지정한다.
        """
        if os.path.exists(LOGO_PATH):
            pix = QtGui.QPixmap(LOGO_PATH)
            if not pix.isNull():
                screen = QtWidgets.QApplication.primaryScreen()
                dpr = screen.devicePixelRatio() if screen else 1.0
                target = max(1, int(round(size * dpr)))
                scaled = pix.scaled(
                    target, target,
                    QtCore.Qt.KeepAspectRatio,
                    QtCore.Qt.SmoothTransformation)
                scaled.setDevicePixelRatio(dpr)   # 논리 크기는 size 로 유지, 픽셀은 size*dpr
                lbl = QtWidgets.QLabel()
                lbl.setFixedSize(size, size)
                lbl.setAlignment(QtCore.Qt.AlignCenter)
                lbl.setScaledContents(False)
                lbl.setPixmap(scaled)
                return lbl
        return LogoBadge(size)

    def _card(self):
        w = QtWidgets.QFrame(); w.setProperty("class", "panel")
        w.setStyleSheet("background:rgba(10,18,30,0.55);border:1px solid rgba(56,232,255,0.28);")
        return w

    def _lab(self, text):
        l = QtWidgets.QLabel(text); l.setObjectName("lab"); return l

    # ---- 컨트롤 콜백 ----
    def _set_seq(self, key):
        self.seq_key = key
        for k, b in self.seqBtns.items():
            b.setChecked(k == key)
        self._build_engine(key)

    def _set_temp(self, v):
        self.kT = v / 100.0
        self.lbT.setText(f"{self.kT:.2f} kT")
        self.sim.kT = self.kT

    def _set_speed(self, v):
        self.substeps = v
        self.lbSpeed.setText(f"×{v}")

    def _toggle_play(self):
        self.running = self.btnPlay.isChecked()
        self.btnPlay.setText("❚❚ PAUSE" if self.running else "▶ PLAY")

    def _reset(self):
        self._build_engine(self.seq_key)

    def _preset(self, v):
        self.tempSld.setValue(v)
        if not self.running:
            self.btnPlay.setChecked(True); self._toggle_play()

    # ---- 메인 루프 ----
    def _tick(self):
        if self.running:
            for _ in range(self.substeps):
                self.sim.step()
                self.step_count += 1

        pos = self.sim.chain.positions
        # 형성된 염기쌍
        formed_mask = []
        f = 0
        for (i, j) in self.native:
            d = np.linalg.norm(pos[i] - pos[j])
            formed = d < 1.5
            formed_mask.append(formed)
            f += int(formed)
        tot = len(self.native)
        q = f / tot if tot else 0.0
        E = self.energy.calc_total_energy(pos)

        self._pulse = 0.5 + 0.5 * np.sin(self.step_count * 0.15)
        self.holo.update_frame(pos, self.colors, self.native, formed_mask, self._pulse)

        # HUD
        self.gauge.setValue(q)
        self.lbPairs.setText(str(f))
        self.lbPairsD.setText(f"/ {tot} base pairs")
        self.lbE.setText(f"{E:.1f}")
        self.ehist.append(E)
        self.sparkCurve.setData(list(self.ehist))
        self.lbStat.setText(f"SEQUENCE {self.seq_key} · N={self.dna.length}   "
                            f"kT {self.kT:.2f} · STEP {self.step_count:,}")

        if q >= 0.99:
            st, col = "FOLDED", "#76ffb0"
        elif q >= 0.5:
            st, col = "FOLDING", "#38e8ff"
        else:
            st, col = "UNFOLDED", "#ffb24d"
        if self.kT > 1.55 and q < 0.5:
            st, col = "MELTED", "#ff5a4d"
        self.lbState.setText(st)
        self.lbState.setStyleSheet(f"font-size:28px;font-weight:700;letter-spacing:2px;color:{col};")


def main():
    app = QtWidgets.QApplication(sys.argv)
    win = HelixWindow()
    win.show()

    # 헤드리스 자체 점검 (HELIX_SELFTEST=1): 몇 프레임 돌리고 종료
    if os.environ.get("HELIX_SELFTEST") == "1":
        frames = {"n": 0}

        def selftest():
            frames["n"] += 1
            if frames["n"] == 40:
                win._set_temp(85)          # FOLD
            if frames["n"] == 120:
                win._set_seq("C")          # 서열 전환
            if frames["n"] == 160:
                win._set_temp(185)         # MELT
            if frames["n"] >= 220:
                print("SELFTEST OK: frames=%d, last step=%d, seq=%s"
                      % (frames["n"], win.step_count, win.seq_key))
                app.quit()

        t = QtCore.QTimer(); t.timeout.connect(selftest); t.start(5)

    sys.exit(app.exec())


if __name__ == "__main__":
    main()