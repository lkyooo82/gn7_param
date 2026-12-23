"""PyQt6 main window for FT260 I2C EEPROM camera intrinsic parameter reader & converter."""

from __future__ import annotations

from datetime import datetime
from pathlib import Path
from typing import Any, Optional, Union

from PyQt6.QtCore import Qt, QThread, pyqtSignal
from PyQt6.QtGui import QColor, QFont
from PyQt6.QtWidgets import (
    QAbstractItemView,
    QApplication,
    QComboBox,
    QFileDialog,
    QFrame,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QLineEdit,
    QMainWindow,
    QMessageBox,
    QPlainTextEdit,
    QProgressBar,
    QPushButton,
    QSplitter,
    QTableWidget,
    QTableWidgetItem,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

from ft260_i2c import (
    FT260DeviceInfo,
    FT260Error,
    FT260I2CDriver,
    list_ft260_devices,
)
from ft4222_i2c import (
    FT4222DeviceInfo,
    FT4222Error,
    FT4222I2CDriver,
    list_ft4222_devices,
)
from intrinsic_parser import (
    MODEL_FORMULAS,
    CameraIntrinsicData,
    build_sample_eeprom_256,
    field_for_address,
    load_bytes_from_file,
    parse_eeprom_bytes,
    to_csv,
    to_json,
    to_opencv_yaml,
    to_text_report,
)


REGION_COLORS: dict[str, str] = {
    "header": "#DBEAFE",
    "intrinsic": "#FEF3C7",
    "distortion": "#DCFCE7",
    "axis": "#F3E8FF",
    "reserved": "#E2E8F0",
    "mfg": "#FFE4E6",
    "checksum": "#CCFBF1",
    "unused": "#F8FAFC",
}

REGION_LABELS: dict[str, str] = {
    "header": "헤더/모델",
    "intrinsic": "Intrinsic (fx,fy,cx,cy)",
    "distortion": "Distortion (k1~k4,p1,p2)",
    "axis": "광축/보임축",
    "reserved": "Reserved",
    "mfg": "제조 정보",
    "checksum": "Checksum (CRC16)",
}

TEXT_PRIMARY = "#0F172A"
TEXT_SECONDARY = "#334155"
TEXT_MUTED = "#64748B"
TEXT_OK = "#15803D"
TEXT_FAIL = "#B91C1C"


def _mono_font(size: int = 9, bold: bool = False) -> QFont:
    font = QFont("Consolas")
    font.setStyleHint(QFont.StyleHint.Monospace)
    font.setPointSize(size)
    font.setBold(bold)
    return font


def _parse_hex_addr(text: str) -> int:
    cleaned = text.strip()
    if not cleaned:
        raise ValueError("I2C 주소를 입력하세요.")
    val = int(cleaned, 16)
    if not (0x00 <= val <= 0xFF):
        raise ValueError(f"8-bit I2C 주소 범위(0x00~0xFF)를 벗어났습니다: 0x{val:X}")
    return val


def _make_card(object_name: str = "card") -> QFrame:
    card = QFrame()
    card.setObjectName(object_name)
    return card


def _make_vdivider() -> QFrame:
    line = QFrame()
    line.setFrameShape(QFrame.Shape.VLine)
    line.setObjectName("vdivider")
    line.setFixedWidth(1)
    line.setMinimumHeight(24)
    return line


def _make_field_label(text: str) -> QLabel:
    lbl = QLabel(text)
    lbl.setObjectName("fieldLabel")
    return lbl


class ReadWorker(QThread):
    """Background worker for sequential EEPROM read over FT260 I2C."""

    progress = pyqtSignal(int, int)
    finished_ok = pyqtSignal(bytes, int)  # raw_bytes, base_addr
    failed = pyqtSignal(str)

    def __init__(
        self,
        driver: Any,
        slave_8bit: int,
        base_addr: int,
        length: int,
        addr_bytes: int,
        chunk_size: int,
        repeated_start: bool,
    ) -> None:
        super().__init__()
        self._driver = driver
        self._slave_8bit = slave_8bit
        self._base_addr = base_addr
        self._length = length
        self._addr_bytes = addr_bytes
        self._chunk_size = chunk_size
        self._repeated_start = repeated_start

    def run(self) -> None:
        try:
            data = self._driver.read_memory(
                slave_8bit=self._slave_8bit,
                mem_addr=self._base_addr,
                length=self._length,
                addr_bytes=self._addr_bytes,
                chunk_size=self._chunk_size,
                repeated_start=self._repeated_start,
                progress_cb=lambda done, total: self.progress.emit(done, total),
            )
            self.finished_ok.emit(data, self._base_addr)
        except Exception as exc:
            self.failed.emit(str(exc))


class ScanWorker(QThread):
    """Background worker for probing 7-bit I2C addresses."""

    progress = pyqtSignal(int, int)
    finished_ok = pyqtSignal(list)
    failed = pyqtSignal(str)

    def __init__(self, driver: Any) -> None:
        super().__init__()
        self._driver = driver

    def run(self) -> None:
        try:
            devices = self._driver.scan_bus(
                progress_cb=lambda done, total: self.progress.emit(done, total)
            )
            self.finished_ok.emit(devices)
        except Exception as exc:
            self.failed.emit(str(exc))


class StatusPill(QLabel):
    """Rounded color-coded status badge for the validation banner."""

    def __init__(self, title: str, value: str = "-", tone: str = "neutral") -> None:
        super().__init__()
        self._title = title
        self.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.setMinimumHeight(30)
        self.setValue(value, tone)

    def setValue(self, value: str, tone: str = "neutral") -> None:
        palettes = {
            "neutral": ("#FFFFFF", "#CBD5E1", "#1E293B"),
            "ok": ("#DCFCE7", "#4ADE80", "#14532D"),
            "fail": ("#FEE2E2", "#F87171", "#7F1D1D"),
            "info": ("#DBEAFE", "#60A5FA", "#1E3A8A"),
            "warn": ("#FEF3C7", "#FBBF24", "#78350F"),
        }
        bg, border, fg = palettes.get(tone, palettes["neutral"])
        self.setText(f"<b>{self._title}</b>&nbsp;&nbsp;{value}")
        self.setStyleSheet(
            f"QLabel {{"
            f"  background-color: {bg};"
            f"  border: 1px solid {border};"
            f"  color: {fg};"
            f"  border-radius: 6px;"
            f"  padding: 4px 12px;"
            f"  font-size: 12px;"
            f"}}"
        )


class MainWindow(QMainWindow):
    """Main desktop UI window for reading and converting camera intrinsic parameters."""

    def __init__(self) -> None:
        super().__init__()
        self.setWindowTitle("GN7 Camera Intrinsic Parameter Reader & Converter (FT260 / FT4222 I2C)")
        self.resize(1300, 880)
        self.setMinimumSize(1080, 720)

        self._driver: Union[FT260I2CDriver, FT4222I2CDriver] = FT260I2CDriver()
        self._backend_name: str = ""
        self._devices: list[tuple[str, Union[FT260DeviceInfo, FT4222DeviceInfo]]] = []
        self._current_data: Optional[CameraIntrinsicData] = None
        self._current_raw: Optional[bytes] = None
        self._current_base_addr: int = 0x00
        self._worker: Optional[QThread] = None

        self._build_ui()
        self._apply_styles()
        self._refresh_devices(log_empty=False)
        self._update_7bit_preview()
        self._update_connection_ui()

    # ------------------------------------------------------------------
    # UI Construction
    # ------------------------------------------------------------------

    def _build_ui(self) -> None:
        central = QWidget()
        central.setObjectName("centralRoot")
        self.setCentralWidget(central)

        root_layout = QVBoxLayout(central)
        root_layout.setContentsMargins(12, 12, 12, 8)
        root_layout.setSpacing(8)

        root_layout.addWidget(self._build_toolbar_card())
        root_layout.addWidget(self._build_validation_banner())

        splitter = QSplitter(Qt.Orientation.Vertical)
        splitter.setHandleWidth(6)
        splitter.addWidget(self._build_tabs())
        splitter.addWidget(self._build_log_card())
        splitter.setStretchFactor(0, 6)
        splitter.setStretchFactor(1, 1)
        splitter.setSizes([610, 125])
        root_layout.addWidget(splitter, stretch=1)

        # Status bar with progress indicator
        self._progress_bar = QProgressBar()
        self._progress_bar.setFixedWidth(190)
        self._progress_bar.setFixedHeight(14)
        self._progress_bar.setTextVisible(False)
        self._progress_bar.setVisible(False)
        self.statusBar().addPermanentWidget(self._progress_bar)
        self.statusBar().showMessage("준비 완료 — FT260 / FT4222 장치를 연결하거나 파일/샘플 데이터로 테스트하세요.")

    def _build_toolbar_card(self) -> QFrame:
        card = _make_card("card")
        outer = QVBoxLayout(card)
        outer.setContentsMargins(12, 10, 12, 10)
        outer.setSpacing(8)

        # Row 1: Connection & Primary Actions
        row1 = QHBoxLayout()
        row1.setSpacing(8)

        row1.addWidget(_make_field_label("I2C 장치"))
        self._device_combo = QComboBox()
        self._device_combo.setMinimumWidth(280)
        self._device_combo.setMinimumHeight(32)
        row1.addWidget(self._device_combo, stretch=1)

        self._btn_refresh = QPushButton("새로고침")
        self._btn_refresh.setMinimumHeight(32)
        self._btn_refresh.clicked.connect(lambda: self._refresh_devices(log_empty=True))
        row1.addWidget(self._btn_refresh)

        self._btn_connect = QPushButton("연결")
        self._btn_connect.setMinimumHeight(32)
        self._btn_connect.setMinimumWidth(88)
        self._btn_connect.clicked.connect(self._toggle_connection)
        row1.addWidget(self._btn_connect)

        self._conn_badge = QLabel("● 미연결")
        self._conn_badge.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self._conn_badge.setMinimumWidth(84)
        self._conn_badge.setMinimumHeight(32)
        row1.addWidget(self._conn_badge)

        row1.addSpacing(2)
        row1.addWidget(_make_vdivider())
        row1.addSpacing(2)

        self._btn_scan = QPushButton("I2C Bus Scan")
        self._btn_scan.setMinimumHeight(34)
        self._btn_scan.setMinimumWidth(112)
        self._btn_scan.clicked.connect(self._start_bus_scan)
        row1.addWidget(self._btn_scan)

        # Escape '&' as '&&' so Qt renders a literal ampersand instead of an underscore mnemonic
        self._btn_read = QPushButton("EEPROM Read && 변환")
        self._btn_read.setObjectName("primaryButton")
        self._btn_read.setMinimumHeight(34)
        self._btn_read.setMinimumWidth(168)
        self._btn_read.clicked.connect(self._start_eeprom_read)
        row1.addWidget(self._btn_read)

        outer.addLayout(row1)

        # Subtle horizontal separator inside card
        sep = QFrame()
        sep.setFrameShape(QFrame.Shape.HLine)
        sep.setObjectName("hdivider")
        sep.setFixedHeight(1)
        outer.addWidget(sep)

        # Row 2: I2C Options & File Tools
        row2 = QHBoxLayout()
        row2.setSpacing(8)

        row2.addWidget(_make_field_label("Clock"))
        self._clock_combo = QComboBox()
        self._clock_combo.addItem("100 kHz", 100)
        self._clock_combo.addItem("200 kHz", 200)
        self._clock_combo.addItem("400 kHz", 400)
        self._clock_combo.setMinimumWidth(88)
        self._clock_combo.currentIndexChanged.connect(self._on_clock_changed)
        row2.addWidget(self._clock_combo)

        row2.addSpacing(4)
        row2.addWidget(_make_field_label("EEPROM (8b)"))
        self._addr_edit = QLineEdit("0xA0")
        self._addr_edit.setFixedWidth(58)
        self._addr_edit.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self._addr_edit.setFont(_mono_font(9, bold=True))
        self._addr_edit.textChanged.connect(self._update_7bit_preview)
        row2.addWidget(self._addr_edit)

        self._addr_7bit_lbl = QLabel("(7b: 0x50)")
        self._addr_7bit_lbl.setMinimumWidth(68)
        row2.addWidget(self._addr_7bit_lbl)

        row2.addSpacing(4)
        row2.addWidget(_make_field_label("Addr"))
        self._addr_width_combo = QComboBox()
        self._addr_width_combo.addItem("16-bit (2B)", 2)
        self._addr_width_combo.addItem("8-bit (1B)", 1)
        self._addr_width_combo.setMinimumWidth(98)
        row2.addWidget(self._addr_width_combo)

        row2.addSpacing(4)
        row2.addWidget(_make_field_label("Mode"))
        self._mode_combo = QComboBox()
        self._mode_combo.addItem("Repeated Start", True)
        self._mode_combo.addItem("Stop + Start", False)
        self._mode_combo.setMinimumWidth(122)
        row2.addWidget(self._mode_combo)

        row2.addSpacing(4)
        row2.addWidget(_make_field_label("범위"))
        self._range_combo = QComboBox()
        self._range_combo.addItem("0x00~0xFF (256B)", (0x00, 256))
        self._range_combo.addItem("0x20~0x9F (128B)", (0x20, 128))
        self._range_combo.setMinimumWidth(134)
        row2.addWidget(self._range_combo)

        row2.addSpacing(4)
        row2.addWidget(_make_field_label("Chunk"))
        self._chunk_combo = QComboBox()
        self._chunk_combo.addItem("16B", 16)
        self._chunk_combo.addItem("32B", 32)
        self._chunk_combo.addItem("60B", 60)
        self._chunk_combo.setCurrentIndex(1)  # default 32
        self._chunk_combo.setMinimumWidth(62)
        row2.addWidget(self._chunk_combo)

        row2.addStretch(1)

        self._btn_open_file = QPushButton("BIN/HEX 열기")
        self._btn_open_file.setMinimumHeight(30)
        self._btn_open_file.clicked.connect(self._open_file)
        row2.addWidget(self._btn_open_file)

        self._btn_sample = QPushButton("샘플 테스트")
        self._btn_sample.setMinimumHeight(30)
        self._btn_sample.clicked.connect(self._load_sample_data)
        row2.addWidget(self._btn_sample)

        outer.addLayout(row2)
        return card

    def _build_validation_banner(self) -> QWidget:
        wrap = QWidget()
        layout = QHBoxLayout(wrap)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(6)

        self._pill_sig = StatusPill("Signature", "-")
        self._pill_crc = StatusPill("CRC16-XMODEM", "-")
        self._pill_model = StatusPill("Model", "-")
        self._pill_ver = StatusPill("Ver", "-")
        self._pill_mfg = StatusPill("제조정보", "-")

        for pill in (self._pill_sig, self._pill_crc, self._pill_model, self._pill_ver):
            layout.addWidget(pill)
        layout.addWidget(self._pill_mfg, stretch=1)
        return wrap

    def _build_tabs(self) -> QTabWidget:
        self._tabs = QTabWidget()
        self._tabs.addTab(self._build_params_tab(), "파라미터 변환 결과")
        self._tabs.addTab(self._build_memmap_tab(), "메모리 맵 (16-Byte Grid)")
        self._tabs.addTab(self._build_export_tab(), "변환 출력 및 저장")
        return self._tabs

    def _build_params_tab(self) -> QWidget:
        tab = QWidget()
        tab.setObjectName("tabPage")
        layout = QVBoxLayout(tab)
        layout.setContentsMargins(10, 10, 10, 10)
        layout.setSpacing(10)

        self._param_table = QTableWidget(0, 7)
        self._param_table.setHorizontalHeaderLabels(
            ["Address", "Size", "Name", "Type / Endian", "Raw Hex", "Converted Value", "Description"]
        )
        self._param_table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self._param_table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self._param_table.setAlternatingRowColors(True)
        self._param_table.setShowGrid(True)
        self._param_table.verticalHeader().setVisible(False)
        self._param_table.verticalHeader().setDefaultSectionSize(28)

        hdr = self._param_table.horizontalHeader()
        hdr.setMinimumHeight(30)
        hdr.setSectionResizeMode(0, QHeaderView.ResizeMode.ResizeToContents)
        hdr.setSectionResizeMode(1, QHeaderView.ResizeMode.ResizeToContents)
        hdr.setSectionResizeMode(2, QHeaderView.ResizeMode.ResizeToContents)
        hdr.setSectionResizeMode(3, QHeaderView.ResizeMode.ResizeToContents)
        hdr.setSectionResizeMode(4, QHeaderView.ResizeMode.Interactive)
        hdr.setSectionResizeMode(5, QHeaderView.ResizeMode.Interactive)
        hdr.setSectionResizeMode(6, QHeaderView.ResizeMode.Stretch)
        self._param_table.setColumnWidth(4, 220)
        self._param_table.setColumnWidth(5, 220)
        layout.addWidget(self._param_table, stretch=1)

        # Clean summary card with 3 rounded sub-tiles (no QGroupBox title clipping!)
        summary_card = _make_card("summaryCard")
        summary_card.setMinimumHeight(112)
        sc_outer = QVBoxLayout(summary_card)
        sc_outer.setContentsMargins(12, 8, 12, 10)
        sc_outer.setSpacing(6)

        sc_header = QHBoxLayout()
        sc_title = QLabel("변환 요약  —  Camera Matrix K · Distortion D · 광축 오프셋")
        sc_title.setObjectName("sectionTitle")
        sc_header.addWidget(sc_title)
        sc_header.addStretch()

        self._btn_quick_copy = QPushButton("K/D 복사")
        self._btn_quick_copy.setMinimumHeight(28)
        self._btn_quick_copy.setMinimumWidth(90)
        self._btn_quick_copy.clicked.connect(self._copy_summary_kd)
        sc_header.addWidget(self._btn_quick_copy)
        sc_outer.addLayout(sc_header)

        tiles_row = QHBoxLayout()
        tiles_row.setSpacing(10)

        # Tile 1: Camera Matrix K
        tile_k = _make_card("subCard")
        tk_lay = QVBoxLayout(tile_k)
        tk_lay.setContentsMargins(12, 8, 12, 8)
        tk_lay.setSpacing(3)
        tk_hdr = QLabel("Camera Matrix K (3×3)")
        tk_hdr.setObjectName("tileTitle")
        tk_lay.addWidget(tk_hdr)
        self._summary_k_lbl = QLabel("(데이터 없음)")
        self._summary_k_lbl.setFont(_mono_font(9))
        self._summary_k_lbl.setObjectName("tileValue")
        self._summary_k_lbl.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        tk_lay.addWidget(self._summary_k_lbl)
        tiles_row.addWidget(tile_k, stretch=3)

        # Tile 2: Distortion D
        tile_d = _make_card("subCard")
        td_lay = QVBoxLayout(tile_d)
        td_lay.setContentsMargins(12, 8, 12, 8)
        td_lay.setSpacing(3)
        td_hdr = QLabel("Distortion Coefficients D")
        td_hdr.setObjectName("tileTitle")
        td_lay.addWidget(td_hdr)
        self._summary_d_lbl = QLabel("(데이터 없음)")
        self._summary_d_lbl.setFont(_mono_font(9))
        self._summary_d_lbl.setObjectName("tileValue")
        self._summary_d_lbl.setWordWrap(True)
        self._summary_d_lbl.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        td_lay.addWidget(self._summary_d_lbl)
        tiles_row.addWidget(tile_d, stretch=5)

        # Tile 3: Axis & CRC
        tile_a = _make_card("subCard")
        ta_lay = QVBoxLayout(tile_a)
        ta_lay.setContentsMargins(12, 8, 12, 8)
        ta_lay.setSpacing(3)
        ta_hdr = QLabel("광축 / 보임축 / 검증")
        ta_hdr.setObjectName("tileTitle")
        ta_lay.addWidget(ta_hdr)
        self._summary_axis_lbl = QLabel("Optical Axis : -\nView Axis    : -\nCRC16        : -")
        self._summary_axis_lbl.setFont(_mono_font(9))
        self._summary_axis_lbl.setObjectName("tileValue")
        self._summary_axis_lbl.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        ta_lay.addWidget(self._summary_axis_lbl)
        tiles_row.addWidget(tile_a, stretch=2)

        sc_outer.addLayout(tiles_row)
        layout.addWidget(summary_card)
        return tab

    def _build_memmap_tab(self) -> QWidget:
        tab = QWidget()
        tab.setObjectName("tabPage")
        layout = QVBoxLayout(tab)
        layout.setContentsMargins(10, 10, 10, 10)
        layout.setSpacing(8)

        # Color Legend
        legend = QHBoxLayout()
        legend.setSpacing(6)
        for region, label in REGION_LABELS.items():
            swatch = QLabel(label)
            swatch.setStyleSheet(
                f"background-color: {REGION_COLORS[region]};"
                f"color: {TEXT_PRIMARY};"
                f"border: 1px solid #CBD5E1;"
                f"border-radius: 4px;"
                f"font-size: 11px;"
                f"font-weight: 600;"
                f"padding: 3px 8px;"
            )
            legend.addWidget(swatch)
        legend.addStretch()
        layout.addLayout(legend)

        self._mem_table = QTableWidget(16, 17)
        headers = [f"{i:X}" for i in range(16)] + ["ASCII"]
        self._mem_table.setHorizontalHeaderLabels(headers)
        self._mem_table.setVerticalHeaderLabels([f"0x{r * 16:02X}" for r in range(16)])
        self._mem_table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self._mem_table.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
        self._mem_table.setFont(_mono_font(9))
        self._mem_table.setShowGrid(True)
        self._mem_table.verticalHeader().setDefaultSectionSize(26)
        self._mem_table.verticalHeader().setMinimumWidth(56)
        self._mem_table.verticalHeader().setDefaultAlignment(Qt.AlignmentFlag.AlignCenter)

        mhdr = self._mem_table.horizontalHeader()
        mhdr.setMinimumHeight(28)
        for col in range(16):
            mhdr.setSectionResizeMode(col, QHeaderView.ResizeMode.Fixed)
            self._mem_table.setColumnWidth(col, 46)
        mhdr.setSectionResizeMode(16, QHeaderView.ResizeMode.Stretch)

        layout.addWidget(self._mem_table, stretch=1)
        return tab

    def _build_export_tab(self) -> QWidget:
        tab = QWidget()
        tab.setObjectName("tabPage")
        layout = QVBoxLayout(tab)
        layout.setContentsMargins(10, 10, 10, 10)
        layout.setSpacing(8)

        top = QHBoxLayout()
        top.setSpacing(8)
        top.addWidget(_make_field_label("출력 포맷"))
        self._export_format_combo = QComboBox()
        self._export_format_combo.addItem("OpenCV YAML (%YAML:1.0)", "yaml")
        self._export_format_combo.addItem("JSON", "json")
        self._export_format_combo.addItem("CSV", "csv")
        self._export_format_combo.addItem("Text Report", "txt")
        self._export_format_combo.setMinimumWidth(200)
        self._export_format_combo.setMinimumHeight(30)
        self._export_format_combo.currentIndexChanged.connect(self._update_export_preview)
        top.addWidget(self._export_format_combo)

        top.addSpacing(8)
        self._btn_copy_export = QPushButton("클립보드 복사")
        self._btn_copy_export.setMinimumHeight(30)
        self._btn_copy_export.clicked.connect(self._copy_export_text)
        top.addWidget(self._btn_copy_export)

        self._btn_save_export = QPushButton("변환 파일 저장")
        self._btn_save_export.setMinimumHeight(30)
        self._btn_save_export.clicked.connect(self._save_export_file)
        top.addWidget(self._btn_save_export)

        self._btn_save_bin = QPushButton("RAW BIN 저장")
        self._btn_save_bin.setMinimumHeight(30)
        self._btn_save_bin.clicked.connect(self._save_raw_bin)
        top.addWidget(self._btn_save_bin)

        top.addStretch()
        layout.addLayout(top)

        self._export_preview = QPlainTextEdit()
        self._export_preview.setReadOnly(True)
        self._export_preview.setFont(_mono_font(9))
        self._export_preview.setPlaceholderText(
            "EEPROM을 읽거나 파일/샘플 데이터를 로드하면 변환 결과가 여기에 표시됩니다."
        )
        layout.addWidget(self._export_preview, stretch=1)
        return tab

    def _build_log_card(self) -> QFrame:
        card = _make_card("card")
        layout = QVBoxLayout(card)
        layout.setContentsMargins(10, 6, 10, 8)
        layout.setSpacing(4)

        hdr = QHBoxLayout()
        title = QLabel("동작 로그")
        title.setObjectName("sectionTitle")
        hdr.addWidget(title)
        hdr.addStretch()

        btn_clear = QPushButton("로그 지우기")
        btn_clear.setFixedWidth(96)
        btn_clear.setMinimumHeight(24)
        btn_clear.clicked.connect(self._log_edit_clear)
        hdr.addWidget(btn_clear)
        layout.addLayout(hdr)

        self._log_edit = QPlainTextEdit()
        self._log_edit.setObjectName("logView")
        self._log_edit.setReadOnly(True)
        self._log_edit.setFont(_mono_font(9))
        self._log_edit.setMaximumBlockCount(500)
        layout.addWidget(self._log_edit, stretch=1)
        return card

    def _log_edit_clear(self) -> None:
        self._log_edit.clear()

    def _apply_styles(self) -> None:
        self.setStyleSheet(
            """
            QMainWindow, QWidget#centralRoot {
                background-color: #F1F5F9;
                color: #0F172A;
            }
            QWidget#tabPage {
                background-color: #FFFFFF;
                color: #0F172A;
            }
            QLabel {
                color: #0F172A;
                background-color: transparent;
            }
            QLabel#fieldLabel {
                color: #334155;
                font-size: 12px;
                font-weight: bold;
            }
            QLabel#sectionTitle {
                color: #0F172A;
                font-size: 12px;
                font-weight: bold;
            }
            QLabel#tileTitle {
                color: #475569;
                font-size: 11px;
                font-weight: bold;
            }
            QLabel#tileValue {
                color: #0F172A;
                font-size: 12px;
            }
            QFrame#card {
                background-color: #FFFFFF;
                border: 1px solid #CBD5E1;
                border-radius: 8px;
            }
            QFrame#summaryCard {
                background-color: #FFFFFF;
                border: 1px solid #E2E8F0;
                border-radius: 8px;
            }
            QFrame#subCard {
                background-color: #F8FAFC;
                border: 1px solid #E2E8F0;
                border-radius: 6px;
            }
            QFrame#vdivider, QFrame#hdivider {
                background-color: #E2E8F0;
                border: none;
            }
            QComboBox, QLineEdit {
                background-color: #FFFFFF;
                color: #0F172A;
                border: 1px solid #CBD5E1;
                border-radius: 5px;
                padding: 3px 8px;
                min-height: 24px;
            }
            QComboBox:hover, QLineEdit:hover {
                border-color: #94A3B8;
            }
            QComboBox:focus, QLineEdit:focus {
                border-color: #2563EB;
            }
            QComboBox:disabled, QLineEdit:disabled {
                background-color: #F1F5F9;
                color: #94A3B8;
            }
            QComboBox QAbstractItemView {
                background-color: #FFFFFF;
                color: #0F172A;
                border: 1px solid #CBD5E1;
                selection-background-color: #DBEAFE;
                selection-color: #0F172A;
                outline: 0;
            }
            QPushButton {
                background-color: #FFFFFF;
                color: #0F172A;
                border: 1px solid #CBD5E1;
                border-radius: 6px;
                padding: 4px 12px;
                font-size: 12px;
                font-weight: 600;
            }
            QPushButton:hover {
                background-color: #F1F5F9;
                border-color: #94A3B8;
            }
            QPushButton:pressed {
                background-color: #E2E8F0;
            }
            QPushButton:disabled {
                background-color: #F1F5F9;
                color: #94A3B8;
                border-color: #E2E8F0;
            }
            QPushButton#primaryButton {
                background-color: #2563EB;
                border-color: #1D4ED8;
                color: #FFFFFF;
                font-weight: bold;
            }
            QPushButton#primaryButton:hover {
                background-color: #1D4ED8;
                border-color: #1E40AF;
            }
            QPushButton#primaryButton:pressed {
                background-color: #1E40AF;
            }
            QPushButton#primaryButton:disabled {
                background-color: #93C5FD;
                border-color: #93C5FD;
                color: #FFFFFF;
            }
            QTabWidget::pane {
                border: 1px solid #CBD5E1;
                background-color: #FFFFFF;
                border-radius: 8px;
                top: -1px;
            }
            QTabBar::tab {
                background-color: #E2E8F0;
                color: #334155;
                border: 1px solid #CBD5E1;
                border-bottom: none;
                border-top-left-radius: 6px;
                border-top-right-radius: 6px;
                padding: 7px 16px;
                margin-right: 4px;
                font-size: 12px;
                font-weight: 600;
            }
            QTabBar::tab:selected {
                background-color: #FFFFFF;
                color: #0F172A;
                border-bottom: 2px solid #2563EB;
            }
            QTabBar::tab:hover:!selected {
                background-color: #F1F5F9;
                color: #0F172A;
            }
            QTableWidget {
                background-color: #FFFFFF;
                alternate-background-color: #F8FAFC;
                color: #0F172A;
                gridline-color: #E2E8F0;
                border: 1px solid #CBD5E1;
                border-radius: 6px;
                selection-background-color: #DBEAFE;
                selection-color: #0F172A;
            }
            QTableWidget::item {
                padding: 2px 6px;
            }
            QTableWidget::item:selected {
                background-color: #DBEAFE;
                color: #0F172A;
            }
            QHeaderView::section {
                background-color: #F1F5F9;
                color: #1E293B;
                border: 1px solid #E2E8F0;
                padding: 5px 6px;
                font-size: 12px;
                font-weight: bold;
            }
            QTableCornerButton::section {
                background-color: #F1F5F9;
                border: 1px solid #E2E8F0;
            }
            QPlainTextEdit {
                background-color: #FFFFFF;
                color: #0F172A;
                border: 1px solid #CBD5E1;
                border-radius: 6px;
                padding: 6px;
                selection-background-color: #DBEAFE;
                selection-color: #0F172A;
            }
            QPlainTextEdit#logView {
                background-color: #F8FAFC;
                color: #1E293B;
                border: 1px solid #E2E8F0;
                border-radius: 6px;
                padding: 5px 8px;
            }
            QSplitter::handle {
                background-color: transparent;
            }
            QStatusBar {
                background-color: #FFFFFF;
                color: #334155;
                border-top: 1px solid #CBD5E1;
                font-size: 12px;
                padding: 2px 8px;
            }
            QProgressBar {
                background-color: #E2E8F0;
                border: none;
                border-radius: 4px;
            }
            QProgressBar::chunk {
                background-color: #2563EB;
                border-radius: 4px;
            }
            QScrollBar:vertical {
                background-color: #F1F5F9;
                width: 10px;
                border-radius: 5px;
            }
            QScrollBar::handle:vertical {
                background-color: #CBD5E1;
                min-height: 28px;
                border-radius: 5px;
            }
            QScrollBar::handle:vertical:hover {
                background-color: #94A3B8;
            }
            QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical {
                height: 0px;
            }
            QScrollBar:horizontal {
                background-color: #F1F5F9;
                height: 10px;
                border-radius: 5px;
            }
            QScrollBar::handle:horizontal {
                background-color: #CBD5E1;
                min-width: 28px;
                border-radius: 5px;
            }
            QScrollBar::handle:horizontal:hover {
                background-color: #94A3B8;
            }
            QScrollBar::add-line:horizontal, QScrollBar::sub-line:horizontal {
                width: 0px;
            }
            QToolTip {
                background-color: #0F172A;
                color: #FFFFFF;
                border: 1px solid #334155;
                border-radius: 4px;
                padding: 4px 8px;
                font-size: 12px;
            }
            """
        )

    # ------------------------------------------------------------------
    # Logging & Helpers
    # ------------------------------------------------------------------

    def _log(self, msg: str) -> None:
        ts = datetime.now().strftime("%H:%M:%S")
        self._log_edit.appendPlainText(f"[{ts}] {msg}")

    def _set_busy(self, busy: bool, status_text: str = "") -> None:
        self._btn_read.setEnabled(not busy and self._driver.is_open)
        self._btn_scan.setEnabled(not busy and self._driver.is_open)
        self._btn_connect.setEnabled(not busy)
        self._btn_refresh.setEnabled(not busy)
        self._btn_open_file.setEnabled(not busy)
        self._btn_sample.setEnabled(not busy)
        self._progress_bar.setVisible(busy)
        if busy:
            self._progress_bar.setValue(0)
        if status_text:
            self.statusBar().showMessage(status_text)

    def _update_7bit_preview(self) -> None:
        try:
            addr8 = _parse_hex_addr(self._addr_edit.text())
            self._addr_7bit_lbl.setText(f"(7b: 0x{addr8 >> 1:02X})")
            self._addr_7bit_lbl.setStyleSheet(
                f"color: {TEXT_MUTED}; font-size: 11px; font-weight: 600;"
            )
        except ValueError:
            self._addr_7bit_lbl.setText("(invalid)")
            self._addr_7bit_lbl.setStyleSheet(
                f"color: {TEXT_FAIL}; font-size: 11px; font-weight: bold;"
            )

    def _update_connection_ui(self) -> None:
        connected = self._driver.is_open
        if connected:
            self._btn_connect.setText("연결 해제")
            self._conn_badge.setText("● 연결됨")
            self._conn_badge.setStyleSheet(
                "background-color: #DCFCE7; color: #14532D; border: 1px solid #86EFAC;"
                "border-radius: 6px; font-size: 12px; font-weight: bold; padding: 2px 8px;"
            )
        else:
            self._btn_connect.setText("연결")
            self._conn_badge.setText("● 미연결")
            self._conn_badge.setStyleSheet(
                "background-color: #F1F5F9; color: #475569; border: 1px solid #CBD5E1;"
                "border-radius: 6px; font-size: 12px; font-weight: bold; padding: 2px 8px;"
            )
        self._btn_read.setEnabled(connected and self._worker is None)
        self._btn_scan.setEnabled(connected and self._worker is None)
        self._device_combo.setEnabled(not connected)

    # ------------------------------------------------------------------
    # FT260 / FT4222 Connection
    # ------------------------------------------------------------------

    def _refresh_devices(self, log_empty: bool = True) -> None:
        self._device_combo.clear()
        self._devices = []

        ft260_count = 0
        ft4222_count = 0

        try:
            for dev in list_ft260_devices():
                self._devices.append(("ft260", dev))
                self._device_combo.addItem(f"[FT260] {dev.display_name}", ("ft260", dev))
                ft260_count += 1
        except FT260Error as exc:
            self._log(f"FT260 장치 검색 오류: {exc}")

        try:
            for dev in list_ft4222_devices():
                self._devices.append(("ft4222", dev))
                self._device_combo.addItem(f"[FT4222] {dev.display_name}", ("ft4222", dev))
                ft4222_count += 1
        except FT4222Error as exc:
            self._log(f"FT4222 장치 검색 오류: {exc}")

        if not self._devices:
            self._device_combo.addItem("(연결된 FT260 / FT4222 장치 없음)", None)
            if log_empty:
                self._log("연결된 FT260 / FT4222 I2C 장치를 찾을 수 없습니다.")
        else:
            self._log(
                f"I2C 장치 총 {len(self._devices)}개 검색됨 "
                f"(FT260: {ft260_count}, FT4222: {ft4222_count})."
            )

    def _toggle_connection(self) -> None:
        if self._driver.is_open:
            label = self._backend_name or "I2C 장치"
            self._driver.close()
            self._backend_name = ""
            self._log(f"{label} 연결을 해제했습니다.")
            self.statusBar().showMessage(f"{label} 연결 해제됨.")
            self._update_connection_ui()
            return

        selected = self._device_combo.currentData()
        if selected is None:
            self._refresh_devices(log_empty=False)
            selected = self._device_combo.currentData()
            if selected is None:
                QMessageBox.warning(
                    self,
                    "I2C 장치 없음",
                    "연결된 FT260 또는 FT4222 장치를 찾을 수 없습니다.\nUSB 연결 상태를 확인하고 [새로고침]을 눌러주세요.",
                )
                return

        backend, dev_info = selected
        clk = int(self._clock_combo.currentData())
        backend_label = "FT260" if backend == "ft260" else "FT4222"

        try:
            if backend == "ft260":
                drv: Union[FT260I2CDriver, FT4222I2CDriver] = FT260I2CDriver()
                drv.open(path=dev_info.path, clock_khz=clk)
            else:
                drv = FT4222I2CDriver()
                drv.open(loc_id=dev_info.loc_id, clock_khz=clk)

            self._driver = drv
            self._backend_name = backend_label
            st = self._driver.get_i2c_status()
            self._log(
                f"{backend_label} 연결 성공 (I2C Clock: {st.speed_khz} kHz, Status: 0x{st.raw_status:02X})."
            )
            self.statusBar().showMessage(f"{backend_label} 연결됨 ({st.speed_khz} kHz)")
        except Exception as exc:
            self._backend_name = ""
            self._log(f"{backend_label} 연결 실패: {exc}")
            QMessageBox.critical(self, f"{backend_label} 연결 실패", str(exc))
        finally:
            self._update_connection_ui()

    def _on_clock_changed(self) -> None:
        if not self._driver.is_open:
            return
        clk = int(self._clock_combo.currentData())
        try:
            self._driver.set_clock_khz(clk)
            self._log(f"I2C 클럭 변경 완료: {clk} kHz")
        except Exception as exc:
            self._log(f"I2C 클럭 변경 실패: {exc}")

    # ------------------------------------------------------------------
    # I2C Read & Bus Scan (Async QThread)
    # ------------------------------------------------------------------

    def _start_eeprom_read(self) -> None:
        if not self._driver.is_open:
            QMessageBox.warning(self, "연결 필요", "먼저 FT260 또는 FT4222 장치를 연결하세요.")
            return
        if self._worker is not None:
            return

        try:
            slave_8bit = _parse_hex_addr(self._addr_edit.text())
        except ValueError as exc:
            QMessageBox.warning(self, "주소 오류", str(exc))
            return

        base_addr, length = self._range_combo.currentData()
        addr_bytes = int(self._addr_width_combo.currentData())
        chunk_size = int(self._chunk_combo.currentData())
        repeated_start = bool(self._mode_combo.currentData())

        self._log(
            f"[{self._backend_name or 'I2C'}] EEPROM Read 시작: 8-bit 0x{slave_8bit:02X} (7-bit 0x{slave_8bit >> 1:02X}), "
            f"범위 0x{base_addr:02X}~0x{base_addr + length - 1:02X} ({length}B), "
            f"{addr_bytes * 8}-bit addr, chunk={chunk_size}B, "
            f"{'Repeated Start' if repeated_start else 'Stop+Start'}"
        )

        worker = ReadWorker(
            driver=self._driver,
            slave_8bit=slave_8bit,
            base_addr=base_addr,
            length=length,
            addr_bytes=addr_bytes,
            chunk_size=chunk_size,
            repeated_start=repeated_start,
        )
        worker.progress.connect(self._on_worker_progress)
        worker.finished_ok.connect(self._on_read_done)
        worker.failed.connect(self._on_read_failed)
        worker.finished.connect(self._on_worker_finished)
        self._worker = worker
        self._set_busy(True, "EEPROM 데이터 읽는 중...")
        worker.start()

    def _on_worker_progress(self, done: int, total: int) -> None:
        if total > 0:
            self._progress_bar.setValue(int(done * 100 / total))

    def _on_read_done(self, data: bytes, base_addr: int) -> None:
        self._log(f"EEPROM Read 완료 ({len(data)} bytes). 파라미터 파싱 중...")
        label = f"{self._backend_name or 'I2C'} EEPROM Read"
        self._apply_raw_data(data, base_addr=base_addr, source_label=label)

    def _on_read_failed(self, err: str) -> None:
        self._log(f"EEPROM Read 실패: {err}")
        self.statusBar().showMessage(f"Read 실패: {err}")
        QMessageBox.critical(self, "EEPROM Read 실패", err)

    def _start_bus_scan(self) -> None:
        if not self._driver.is_open:
            QMessageBox.warning(self, "연결 필요", "먼저 FT260 또는 FT4222 장치를 연결하세요.")
            return
        if self._worker is not None:
            return

        self._log(f"[{self._backend_name or 'I2C'}] I2C Bus Scan 시작 (7-bit 0x08 ~ 0x77)...")
        worker = ScanWorker(self._driver)
        worker.progress.connect(self._on_worker_progress)
        worker.finished_ok.connect(self._on_scan_done)
        worker.failed.connect(self._on_scan_failed)
        worker.finished.connect(self._on_worker_finished)
        self._worker = worker
        self._set_busy(True, "I2C 버스 스캔 중...")
        worker.start()

    def _on_scan_done(self, devices: list) -> None:
        if not devices:
            self._log("I2C Bus Scan 결과: 응답한 장치가 없습니다.")
            QMessageBox.information(self, "I2C Bus Scan", "응답한 I2C 슬레이브 장치가 없습니다.")
            return

        lines = [f"• 8-bit 0x{a8:02X} (7-bit 0x{a7:02X}) — {label}" for a7, a8, label in devices]
        self._log(f"I2C Bus Scan 완료: {len(devices)}개 장치 응답\n  " + "\n  ".join(lines))
        QMessageBox.information(
            self,
            "I2C Bus Scan 결과",
            f"응답 장치 ({len(devices)}개):\n\n" + "\n".join(lines),
        )

    def _on_scan_failed(self, err: str) -> None:
        self._log(f"I2C Bus Scan 실패: {err}")
        QMessageBox.critical(self, "I2C Bus Scan 실패", err)

    def _on_worker_finished(self) -> None:
        self._worker = None
        self._set_busy(False)
        self._update_connection_ui()

    # ------------------------------------------------------------------
    # File / Sample Data Loading
    # ------------------------------------------------------------------

    def _open_file(self) -> None:
        path, _ = QFileDialog.getOpenFileName(
            self,
            "EEPROM Dump 파일 열기",
            "",
            "EEPROM Dump (*.bin *.hex *.txt);;Binary (*.bin);;Hex/Text (*.hex *.txt);;All Files (*)",
        )
        if not path:
            return
        try:
            raw, base_addr = load_bytes_from_file(path)
            self._log(f"파일 로드 완료: {Path(path).name} ({len(raw)}B, inferred base=0x{base_addr:02X})")
            self._apply_raw_data(raw, base_addr=base_addr, source_label=Path(path).name)
        except Exception as exc:
            self._log(f"파일 열기 실패: {exc}")
            QMessageBox.critical(self, "파일 열기 실패", str(exc))

    def _load_sample_data(self) -> None:
        sample = build_sample_eeprom_256()
        self._log("사양서 기반 샘플 EEPROM 데이터(256B, FishEye)를 로드했습니다.")
        self._apply_raw_data(sample, base_addr=0x00, source_label="샘플 데이터 (FishEye)")

    # ------------------------------------------------------------------
    # Parse & Render
    # ------------------------------------------------------------------

    def _apply_raw_data(self, raw: bytes, base_addr: int, source_label: str) -> None:
        try:
            parsed = parse_eeprom_bytes(raw, base_addr=base_addr)
        except Exception as exc:
            self._log(f"파라미터 파싱 실패: {exc}")
            QMessageBox.warning(self, "파싱 실패", str(exc))
            return

        self._current_raw = bytes(raw)
        self._current_base_addr = base_addr
        self._current_data = parsed

        self._render_validation_banner(parsed)
        self._render_param_table(parsed)
        self._render_summary_card(parsed)
        self._render_memory_grid(raw, base_addr)
        self._update_export_preview()

        if parsed.warnings:
            for w in parsed.warnings:
                self._log(f"[WARN] {w}")

        crc_txt = "PASS" if parsed.checksum_ok else "FAIL"
        self.statusBar().showMessage(
            f"[{source_label}] 변환 완료 — Signature: {parsed.signature}, CRC16: {crc_txt}, "
            f"Model: {parsed.calibration_model_name}, SN: {parsed.serial_number}"
        )

    def _render_validation_banner(self, d: CameraIntrinsicData) -> None:
        self._pill_sig.setValue(
            f'"{d.signature}" ({"OK" if d.signature_ok else "MISMATCH"})',
            "ok" if d.signature_ok else "fail",
        )
        self._pill_crc.setValue(
            f"0x{d.checksum_stored:04X} / 0x{d.checksum_calc:04X} ({'PASS' if d.checksum_ok else 'FAIL'})",
            "ok" if d.checksum_ok else "fail",
        )
        model_tone = "info" if d.calibration_model in (0, 1) else "warn"
        self._pill_model.setValue(f"{d.calibration_model} ({d.calibration_model_name})", model_tone)
        self._pill_ver.setValue(str(d.parameter_version), "info" if d.parameter_version == 2 else "warn")

        mfg_text = (
            f"{d.supplier_code or '-'}  |  {d.part_number or '-'}  |  "
            f"{d.production_date or '-'}  |  SN: {d.serial_number or '-'}"
        )
        self._pill_mfg.setValue(mfg_text, "neutral")

    def _render_param_table(self, d: CameraIntrinsicData) -> None:
        self._param_table.setRowCount(len(d.fields))
        fg_primary = QColor(TEXT_PRIMARY)
        fg_secondary = QColor(TEXT_SECONDARY)

        for row, rec in enumerate(d.fields):
            bg = QColor(REGION_COLORS.get(rec.region, "#FFFFFF"))

            items = [
                QTableWidgetItem(rec.addr_range_str),
                QTableWidgetItem(f"{rec.size} B"),
                QTableWidgetItem(rec.name),
                QTableWidgetItem(f"{rec.data_format} / {rec.byte_order}"),
                QTableWidgetItem(rec.raw_hex),
                QTableWidgetItem(rec.display_value),
                QTableWidgetItem(rec.note),
            ]
            items[0].setFont(_mono_font(9, bold=True))
            items[0].setBackground(bg)
            items[0].setForeground(fg_primary)
            items[0].setTextAlignment(Qt.AlignmentFlag.AlignCenter)

            items[1].setTextAlignment(Qt.AlignmentFlag.AlignCenter)
            items[1].setForeground(fg_secondary)

            items[2].setForeground(fg_primary)
            items[3].setForeground(fg_secondary)

            items[4].setFont(_mono_font(8))
            items[4].setForeground(fg_secondary)

            items[5].setFont(_mono_font(9, bold=True))
            items[5].setForeground(fg_primary)

            items[6].setForeground(fg_secondary)

            if rec.key == "signature":
                items[5].setForeground(QColor(TEXT_OK if d.signature_ok else TEXT_FAIL))
            elif rec.key == "checksum":
                items[5].setForeground(QColor(TEXT_OK if d.checksum_ok else TEXT_FAIL))

            for col, item in enumerate(items):
                self._param_table.setItem(row, col, item)

    def _render_summary_card(self, d: CameraIntrinsicData) -> None:
        k_txt = (
            f"[ {d.fx:10.4f},     0.0000, {d.cx:10.4f} ]\n"
            f"[     0.0000, {d.fy:10.4f}, {d.cy:10.4f} ]\n"
            f"[     0.0000,     0.0000,     1.0000 ]"
        )
        self._summary_k_lbl.setText(k_txt)

        formula = MODEL_FORMULAS.get(d.calibration_model, "")
        if d.calibration_model == 1:
            d_txt = (
                f"FishEye: [ k1={d.k1:.6g}, k2={d.k2:.6g}, k3={d.k3:.6g}, k4={d.k4:.6g} ]\n"
                f"Tangential: p1={d.p1:.6g}, p2={d.p2:.6g}\n"
                f"{formula}"
            )
        else:
            d_txt = (
                f"Jhang  : [ k1={d.k1:.6g}, k2={d.k2:.6g}, p1={d.p1:.6g}, p2={d.p2:.6g}, k3={d.k3:.6g} ]\n"
                f"Extra  : k4={d.k4:.6g}\n"
                f"{formula}"
            )
        self._summary_d_lbl.setText(d_txt)

        crc_status = "PASS" if d.checksum_ok else "FAIL"
        axis_txt = (
            f"Optical Axis : X={d.optical_axis_x:+d}, Y={d.optical_axis_y:+d}\n"
            f"View Axis    : X={d.view_axis_x:+d}, Y={d.view_axis_y:+d}\n"
            f"CRC16        : {crc_status} (0x{d.checksum_stored:04X})"
        )
        self._summary_axis_lbl.setText(axis_txt)

    def _render_memory_grid(self, raw: bytes, base_addr: int) -> None:
        byte_map: dict[int, int] = {}
        for i, b in enumerate(raw):
            abs_addr = base_addr + i
            if 0x00 <= abs_addr <= 0xFF:
                byte_map[abs_addr] = b

        fg_primary = QColor(TEXT_PRIMARY)
        fg_muted = QColor("#94A3B8")

        for row in range(16):
            ascii_chars: list[str] = []
            for col in range(16):
                abs_addr = row * 16 + col
                spec = field_for_address(abs_addr)
                bg_hex = REGION_COLORS[spec.region] if spec else REGION_COLORS["unused"]

                if abs_addr in byte_map:
                    val = byte_map[abs_addr]
                    item = QTableWidgetItem(f"{val:02X}")
                    item.setForeground(fg_primary)
                    ascii_chars.append(chr(val) if 0x20 <= val <= 0x7E else ".")
                    tip = f"Addr: 0x{abs_addr:02X} ({abs_addr}) | Value: 0x{val:02X} ({val})"
                else:
                    item = QTableWidgetItem("--")
                    item.setForeground(fg_muted)
                    ascii_chars.append(" ")
                    tip = f"Addr: 0x{abs_addr:02X} ({abs_addr}) | (읽히지 않음)"

                if spec:
                    tip += f"\nField: {spec.name} ({spec.size}B, {spec.data_format})"
                item.setTextAlignment(Qt.AlignmentFlag.AlignCenter)
                item.setBackground(QColor(bg_hex))
                item.setToolTip(tip)
                self._mem_table.setItem(row, col, item)

            asc_item = QTableWidgetItem("".join(ascii_chars))
            asc_item.setFont(_mono_font(9))
            asc_item.setForeground(QColor(TEXT_SECONDARY))
            asc_item.setBackground(QColor("#FFFFFF"))
            self._mem_table.setItem(row, 16, asc_item)

    def _build_export_text(self) -> str:
        if self._current_data is None:
            return ""
        fmt = self._export_format_combo.currentData()
        if fmt == "yaml":
            return to_opencv_yaml(self._current_data)
        if fmt == "json":
            return to_json(self._current_data)
        if fmt == "csv":
            return to_csv(self._current_data)
        return to_text_report(self._current_data)

    def _update_export_preview(self) -> None:
        self._export_preview.setPlainText(self._build_export_text())

    # ------------------------------------------------------------------
    # Copy & Save Actions
    # ------------------------------------------------------------------

    def _copy_summary_kd(self) -> None:
        if self._current_data is None:
            return
        d = self._current_data
        text = (
            f"fx={d.fx}, fy={d.fy}, cx={d.cx}, cy={d.cy}\n"
            f"k1={d.k1}, k2={d.k2}, k3={d.k3}, k4={d.k4}, p1={d.p1}, p2={d.p2}\n"
            f"optical_axis=({d.optical_axis_x}, {d.optical_axis_y}), "
            f"view_axis=({d.view_axis_x}, {d.view_axis_y})"
        )
        QApplication.clipboard().setText(text)
        self._log("K/D 요약 값을 클립보드에 복사했습니다.")

    def _copy_export_text(self) -> None:
        text = self._export_preview.toPlainText()
        if not text:
            return
        QApplication.clipboard().setText(text)
        self._log("변환 출력 내용을 클립보드에 복사했습니다.")

    def _default_stem(self) -> str:
        if self._current_data is not None:
            sn = self._current_data.serial_number or "camera"
            safe_sn = "".join(c if c.isalnum() or c in "-_" else "_" for c in sn)
            return f"intrinsic_{safe_sn}"
        return "intrinsic_camera"

    def _save_export_file(self) -> None:
        text = self._build_export_text()
        if not text:
            QMessageBox.information(self, "저장할 데이터 없음", "먼저 EEPROM을 읽거나 파일을 열어주세요.")
            return
        fmt = self._export_format_combo.currentData()
        ext_map = {
            "yaml": ("YAML (*.yaml *.yml)", ".yaml"),
            "json": ("JSON (*.json)", ".json"),
            "csv": ("CSV (*.csv)", ".csv"),
            "txt": ("Text (*.txt)", ".txt"),
        }
        filt, ext = ext_map.get(fmt, ("All Files (*)", ".txt"))
        default_name = f"{self._default_stem()}{ext}"
        path, _ = QFileDialog.getSaveFileName(self, "변환 파일 저장", default_name, filt)
        if not path:
            return
        try:
            with open(path, "w", encoding="utf-8") as f:
                f.write(text)
            self._log(f"변환 파일 저장 완료: {path}")
        except Exception as exc:
            QMessageBox.critical(self, "저장 실패", str(exc))

    def _save_raw_bin(self) -> None:
        if self._current_raw is None:
            QMessageBox.information(self, "저장할 데이터 없음", "먼저 EEPROM을 읽거나 파일을 열어주세요.")
            return
        default_name = f"{self._default_stem()}_0x{self._current_base_addr:02X}.bin"
        path, _ = QFileDialog.getSaveFileName(
            self, "RAW BIN 저장", default_name, "Binary (*.bin);;All Files (*)"
        )
        if not path:
            return
        try:
            with open(path, "wb") as f:
                f.write(self._current_raw)
            self._log(f"RAW BIN 저장 완료: {path} ({len(self._current_raw)}B)")
        except Exception as exc:
            QMessageBox.critical(self, "저장 실패", str(exc))

    def closeEvent(self, event) -> None:  # type: ignore[override]
        if self._worker is not None and self._worker.isRunning():
            self._worker.wait(1000)
        self._driver.close()
        event.accept()
