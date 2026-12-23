"""Parser, validator, sample generator, and format converters for MCNEX camera EEPROM parameters.

Memory map range: 0x20 .. 0x9E (127 bytes total)
CRC16 range:      0x20 .. 0x9C (125 bytes, CRC16-CCITT XMODEM, poly=0x1021, init=0x0000)
Checksum field:   0x9D .. 0x9E (2 bytes, uint16 little-endian)
"""

from __future__ import annotations

import csv
from dataclasses import dataclass, field
import io
import json
import math
import re
import struct
from typing import Any


PARAM_START_ADDR = 0x20
PARAM_END_ADDR = 0x9E  # inclusive
PARAM_TOTAL_LEN = PARAM_END_ADDR - PARAM_START_ADDR + 1  # 127 bytes
CRC_DATA_LEN = 125  # 0x20 .. 0x9C inclusive

SIGNATURE_EXPECTED = b"PA"

MODEL_NAMES = {
    0: "Jhang (Zhang / Pinhole)",
    1: "FishEye",
}

MODEL_FORMULAS = {
    0: (
        "Radial: x' = x(1 + k1·r² + k2·r⁴ + k3·r⁶), "
        "y' = y(1 + k1·r² + k2·r⁴ + k3·r⁶)\n"
        "Tangential: x' = x + [2·p1·x·y + p2·(r² + 2x²)], "
        "y' = y + [2·p2·x·y + p1·(r² + 2y²)]"
    ),
    1: "FishEye: θ_distorted = θ · (1 + k1·θ² + k2·θ⁴ + k3·θ⁶ + k4·θ⁸)",
}


def crc16_xmodem(data: bytes) -> int:
    """Compute CRC16-CCITT (XMODEM): poly=0x1021, init=0x0000, refin=False, refout=False."""
    crc = 0x0000
    for byte in data:
        crc ^= byte << 8
        for _ in range(8):
            if crc & 0x8000:
                crc = ((crc << 1) ^ 0x1021) & 0xFFFF
            else:
                crc = (crc << 1) & 0xFFFF
    return crc


def crc16_ccitt_false(data: bytes) -> int:
    """Compute CRC16-CCITT (FALSE): poly=0x1021, init=0xFFFF (used for diagnostics only)."""
    crc = 0xFFFF
    for byte in data:
        crc ^= byte << 8
        for _ in range(8):
            if crc & 0x8000:
                crc = ((crc << 1) ^ 0x1021) & 0xFFFF
            else:
                crc = (crc << 1) & 0xFFFF
    return crc


@dataclass(frozen=True)
class FieldSpec:
    """Static definition of a single field in the camera parameter EEPROM map."""

    offset: int  # Absolute EEPROM address (0x20..0x9E)
    size: int
    key: str
    name: str
    data_format: str
    byte_order: str
    region: str  # For UI color coding
    note: str


FIELD_SPECS: tuple[FieldSpec, ...] = (
    FieldSpec(0x20, 2, "signature", "data signature code", "ASCII", "Big endian", "header", '데이터 유효성 검증 구분자 ("PA" 고정)'),
    FieldSpec(0x22, 8, "parameter_version", "parameter version", "uint64", "Little endian", "header", "포맷 버전 (1: Fixed Point, 2: float + k1~k4)"),
    FieldSpec(0x2A, 4, "calibration_model", "calibration model", "uint32", "Little endian", "header", "0: Jhang(Zhang), 1: FishEye (기본값 1)"),
    FieldSpec(0x2E, 4, "fx", "focal length (fx)", "float32", "Little endian", "intrinsic", "IEEE 754 single precision"),
    FieldSpec(0x32, 4, "fy", "focal length (fy)", "float32", "Little endian", "intrinsic", "IEEE 754 single precision"),
    FieldSpec(0x36, 4, "cx", "principal point (cx)", "float32", "Little endian", "intrinsic", "IEEE 754 single precision"),
    FieldSpec(0x3A, 4, "cy", "principal point (cy)", "float32", "Little endian", "intrinsic", "IEEE 754 single precision"),
    FieldSpec(0x3E, 4, "k1", "radial distortion (k1)", "float32", "Little endian", "distortion", "IEEE 754 single precision"),
    FieldSpec(0x42, 4, "k2", "radial distortion (k2)", "float32", "Little endian", "distortion", "IEEE 754 single precision"),
    FieldSpec(0x46, 4, "k3", "radial distortion (k3)", "float32", "Little endian", "distortion", "IEEE 754 single precision"),
    FieldSpec(0x4A, 4, "k4", "radial distortion (k4)", "float32", "Little endian", "distortion", "IEEE 754 single precision"),
    FieldSpec(0x4E, 20, "reserved1", "Reserved1", "raw bytes", "Big endian", "reserved", "기본값: 0xFF"),
    FieldSpec(0x62, 4, "p1", "Tangential Distortion P1", "float32", "Little endian", "distortion", "Jhang 모델용 (FishEye는 0)"),
    FieldSpec(0x66, 4, "p2", "Tangential Distortion P2", "float32", "Little endian", "distortion", "Jhang 모델용 (FishEye는 0)"),
    FieldSpec(0x6A, 1, "optical_axis_x", "Optical Axis X", "int8 (2's comp)", "Big endian", "axis", "왜곡 광축 X (중앙 0 기준, 소수점 버림)"),
    FieldSpec(0x6B, 1, "optical_axis_y", "Optical Axis Y", "int8 (2's comp)", "Big endian", "axis", "왜곡 광축 Y (중앙 0 기준, 소수점 버림)"),
    FieldSpec(0x6C, 1, "view_axis_x", "View Axis X", "int8 (2's comp)", "Big endian", "axis", "보임 광축 X (마스터 카메라 대비 편차)"),
    FieldSpec(0x6D, 1, "view_axis_y", "View Axis Y", "int8 (2's comp)", "Big endian", "axis", "보임 광축 Y (마스터 카메라 대비 편차)"),
    FieldSpec(0x6E, 4, "reserved2", "Reserved2", "raw bytes", "Big endian", "reserved", "기본값: 0xFF"),
    FieldSpec(0x72, 14, "reserved3", "Reserved3", "raw bytes", "Big endian", "reserved", "기본값: 0xFF"),
    FieldSpec(0x80, 4, "supplier_code", "Supplier code", "ASCII", "Big endian", "mfg", "업체 코드 (예: DK9C = 엠씨넥스)"),
    FieldSpec(0x84, 10, "part_number", "Part number", "ASCII", "Big endian", "mfg", "품번 정보 (예: 99240CV010)"),
    FieldSpec(0x8E, 4, "production_date", "Production date", "BCD HEX", "Big endian", "mfg", "생산연월일 (예: 0x20 18 03 06 → 2018.03.06)"),
    FieldSpec(0x92, 11, "serial_number", "Serial Number", "ASCII", "Big endian", "mfg", "부품 시리얼 (앞자리 0x00 패딩)"),
    FieldSpec(0x9D, 2, "checksum", "camera parameter checksum", "uint16", "Little endian", "checksum", "CRC16-CCITT (XMODEM, 0x1021) 범위: 0x20~0x9C"),
)


def field_for_address(addr: int) -> FieldSpec | None:
    """Return the FieldSpec covering absolute EEPROM address `addr`, if any."""
    for spec in FIELD_SPECS:
        if spec.offset <= addr < spec.offset + spec.size:
            return spec
    return None


@dataclass
class FieldRecord:
    """Parsed value and display metadata for a single EEPROM field."""

    key: str
    name: str
    offset: int
    size: int
    data_format: str
    byte_order: str
    raw_bytes: bytes
    value: Any
    display_value: str
    note: str
    region: str

    @property
    def raw_hex(self) -> str:
        return " ".join(f"{b:02X}" for b in self.raw_bytes)

    @property
    def addr_range_str(self) -> str:
        if self.size == 1:
            return f"0x{self.offset:02X}"
        return f"0x{self.offset:02X}~0x{self.offset + self.size - 1:02X}"


@dataclass
class CameraIntrinsicData:
    """Full parsed result of the camera EEPROM intrinsic parameter block."""

    signature: str
    signature_ok: bool
    parameter_version: int
    calibration_model: int
    calibration_model_name: str
    fx: float
    fy: float
    cx: float
    cy: float
    k1: float
    k2: float
    k3: float
    k4: float
    p1: float
    p2: float
    optical_axis_x: int
    optical_axis_y: int
    view_axis_x: int
    view_axis_y: int
    supplier_code: str
    part_number: str
    production_date: str
    serial_number: str
    checksum_stored: int
    checksum_calc: int
    checksum_ok: bool
    checksum_diag: str
    base_addr: int
    raw_dump: bytes
    fields: list[FieldRecord] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)

    @property
    def camera_matrix(self) -> list[list[float]]:
        return [
            [self.fx, 0.0, self.cx],
            [0.0, self.fy, self.cy],
            [0.0, 0.0, 1.0],
        ]

    @property
    def distortion_coeffs(self) -> list[float]:
        if self.calibration_model == 1:
            return [self.k1, self.k2, self.k3, self.k4]
        return [self.k1, self.k2, self.p1, self.p2, self.k3]

    @property
    def distortion_model_tag(self) -> str:
        if self.calibration_model == 1:
            return "fisheye"
        if self.calibration_model == 0:
            return "plumb_bob"
        return f"unknown_{self.calibration_model}"


def _format_float(val: float) -> str:
    if not math.isfinite(val):
        return f"{val}"
    if val == 0.0:
        return "0.0"
    if abs(val) < 1e-4 or abs(val) >= 1e6:
        return f"{val:.8e}"
    return f"{val:.8f}".rstrip("0").rstrip(".") or "0.0"


def _decode_ascii(raw: bytes, strip_leading_null: bool = True) -> str:
    cleaned = raw.lstrip(b"\x00") if strip_leading_null else raw
    cleaned = cleaned.replace(b"\x00", b"").replace(b"\xff", b"")
    text = cleaned.decode("ascii", errors="replace").strip()
    return text


def _decode_bcd_date(raw: bytes) -> tuple[str, bool]:
    """Decode 4-byte BCD date like 0x20 18 03 06 -> '2018.03.06'."""
    hex_str = "".join(f"{b:02X}" for b in raw)
    is_valid_bcd = all(ch in "0123456789" for ch in hex_str)
    if is_valid_bcd and len(hex_str) == 8:
        yyyy = hex_str[0:4]
        mm = hex_str[4:6]
        dd = hex_str[6:8]
        month_ok = 1 <= int(mm) <= 12
        day_ok = 1 <= int(dd) <= 31
        return f"{yyyy}.{mm}.{dd}", (month_ok and day_ok)
    return f"0x{hex_str}", False


def parse_eeprom_bytes(data: bytes, base_addr: int = 0x00) -> CameraIntrinsicData:
    """Parse camera intrinsic parameters from an EEPROM byte dump.

    Args:
        data: Raw bytes read from EEPROM.
        base_addr: Starting EEPROM address corresponding to data[0].
                   Supports 0x00 (needs >= 0x9F bytes) or 0x20 (needs >= 127 bytes).
    """
    if base_addr == 0x00:
        if len(data) < PARAM_END_ADDR + 1:
            raise ValueError(
                f"base_addr=0x00 기준 최소 {PARAM_END_ADDR + 1}바이트가 필요합니다 (현재 {len(data)}바이트)."
            )
        block = bytes(data[PARAM_START_ADDR : PARAM_END_ADDR + 1])
    elif base_addr == PARAM_START_ADDR:
        if len(data) < PARAM_TOTAL_LEN:
            raise ValueError(
                f"base_addr=0x20 기준 최소 {PARAM_TOTAL_LEN}바이트가 필요합니다 (현재 {len(data)}바이트)."
            )
        block = bytes(data[:PARAM_TOTAL_LEN])
    else:
        raise ValueError(f"지원하지 않는 base_addr입니다: 0x{base_addr:02X} (0x00 또는 0x20만 지원)")

    def _slice(abs_offset: int, size: int) -> bytes:
        rel = abs_offset - PARAM_START_ADDR
        return block[rel : rel + size]

    warnings: list[str] = []
    fields: list[FieldRecord] = []

    # 1. Signature (0x20, 2B, ASCII BE)
    sig_raw = _slice(0x20, 2)
    sig_ok = sig_raw == SIGNATURE_EXPECTED
    sig_str = sig_raw.decode("ascii", errors="replace")
    if not sig_ok:
        warnings.append(
            f"Signature 불일치: 기대값 'PA' (50 41), 실제값 '{sig_str}' ({sig_raw.hex(' ').upper()})"
        )

    # 2. Parameter version (0x22, 8B, uint64 LE)
    ver_raw = _slice(0x22, 8)
    ver_val = struct.unpack("<Q", ver_raw)[0]
    if ver_val != 2:
        warnings.append(f"Parameter version이 기본값(2)과 다릅니다: {ver_val}")

    # 3. Calibration model (0x2A, 4B, uint32 LE)
    model_raw = _slice(0x2A, 4)
    model_val = struct.unpack("<I", model_raw)[0]
    model_name = MODEL_NAMES.get(model_val, f"Unknown ({model_val})")
    if model_val not in MODEL_NAMES:
        warnings.append(f"알 수 없는 Calibration model 값: {model_val} (0: Jhang, 1: FishEye)")

    # 4. Intrinsic & radial distortion floats (0x2E..0x4D, 8 × float32 LE)
    fx = struct.unpack("<f", _slice(0x2E, 4))[0]
    fy = struct.unpack("<f", _slice(0x32, 4))[0]
    cx = struct.unpack("<f", _slice(0x36, 4))[0]
    cy = struct.unpack("<f", _slice(0x3A, 4))[0]
    k1 = struct.unpack("<f", _slice(0x3E, 4))[0]
    k2 = struct.unpack("<f", _slice(0x42, 4))[0]
    k3 = struct.unpack("<f", _slice(0x46, 4))[0]
    k4 = struct.unpack("<f", _slice(0x4A, 4))[0]

    # 5. Reserved1 (0x4E..0x61, 20B)
    res1_raw = _slice(0x4E, 20)
    if any(b != 0xFF for b in res1_raw):
        warnings.append("Reserved1 (0x4E~0x61) 영역에 0xFF 이외의 값이 포함되어 있습니다.")

    # 6. Tangential distortion (0x62..0x69, 2 × float32 LE)
    p1 = struct.unpack("<f", _slice(0x62, 4))[0]
    p2 = struct.unpack("<f", _slice(0x66, 4))[0]

    for label, fval in (
        ("fx", fx), ("fy", fy), ("cx", cx), ("cy", cy),
        ("k1", k1), ("k2", k2), ("k3", k3), ("k4", k4),
        ("p1", p1), ("p2", p2),
    ):
        if not math.isfinite(fval):
            warnings.append(f"파라미터 {label} 값이 유효한 실수가 아닙니다 ({fval}).")

    # 7. Axis offsets (0x6A..0x6D, 4 × signed int8 2's complement)
    opt_x = struct.unpack("b", _slice(0x6A, 1))[0]
    opt_y = struct.unpack("b", _slice(0x6B, 1))[0]
    view_x = struct.unpack("b", _slice(0x6C, 1))[0]
    view_y = struct.unpack("b", _slice(0x6D, 1))[0]

    # 8. Reserved2 (0x6E..0x71, 4B) & Reserved3 (0x72..0x7F, 14B)
    res2_raw = _slice(0x6E, 4)
    res3_raw = _slice(0x72, 14)
    if any(b != 0xFF for b in res2_raw):
        warnings.append("Reserved2 (0x6E~0x71) 영역에 0xFF 이외의 값이 포함되어 있습니다.")
    if any(b != 0xFF for b in res3_raw):
        warnings.append("Reserved3 (0x72~0x7F) 영역에 0xFF 이외의 값이 포함되어 있습니다.")

    # 9. Manufacturing info (0x80..0x9C)
    supplier_raw = _slice(0x80, 4)
    supplier_str = _decode_ascii(supplier_raw, strip_leading_null=False)

    part_raw = _slice(0x84, 10)
    part_str = _decode_ascii(part_raw, strip_leading_null=False)

    date_raw = _slice(0x8E, 4)
    date_str, date_ok = _decode_bcd_date(date_raw)
    if not date_ok:
        warnings.append(f"Production date BCD 형식 확인 필요: {date_str}")

    serial_raw = _slice(0x92, 11)
    serial_str = _decode_ascii(serial_raw, strip_leading_null=True)

    # 10. Checksum (0x9D..0x9E, uint16 LE, CRC16-CCITT XMODEM over 0x20..0x9C)
    crc_raw = _slice(0x9D, 2)
    crc_stored = struct.unpack("<H", crc_raw)[0]
    crc_data = block[:CRC_DATA_LEN]
    crc_calc = crc16_xmodem(crc_data)
    crc_ok = crc_stored == crc_calc

    checksum_diag = ""
    if not crc_ok:
        alt_be = struct.unpack(">H", crc_raw)[0]
        alt_false = crc16_ccitt_false(crc_data)
        hints: list[str] = []
        if alt_be == crc_calc:
            hints.append("저장값이 Big Endian XMODEM CRC와 일치합니다")
        if crc_stored == alt_false:
            hints.append("저장값이 CRC16-CCITT-FALSE(init=0xFFFF)와 일치합니다")
        if alt_be == alt_false:
            hints.append("저장값이 Big Endian CRC16-CCITT-FALSE(init=0xFFFF)와 일치합니다")
        checksum_diag = "; ".join(hints) if hints else "데이터 손상 또는 다른 CRC 방식 가능성"
        warnings.append(
            f"CRC16-XMODEM 불일치: 저장=0x{crc_stored:04X}, 계산=0x{crc_calc:04X} ({checksum_diag})"
        )

    values_by_key: dict[str, tuple[Any, str]] = {
        "signature": (sig_str, f'"{sig_str}"' + (" (OK)" if sig_ok else " (MISMATCH)")),
        "parameter_version": (ver_val, str(ver_val)),
        "calibration_model": (model_val, f"{model_val} ({model_name})"),
        "fx": (fx, _format_float(fx)),
        "fy": (fy, _format_float(fy)),
        "cx": (cx, _format_float(cx)),
        "cy": (cy, _format_float(cy)),
        "k1": (k1, _format_float(k1)),
        "k2": (k2, _format_float(k2)),
        "k3": (k3, _format_float(k3)),
        "k4": (k4, _format_float(k4)),
        "reserved1": (
            res1_raw.hex().upper(),
            "All 0xFF (OK)" if all(b == 0xFF for b in res1_raw) else f"Non-FF ({res1_raw[:4].hex(' ').upper()}...)",
        ),
        "p1": (p1, _format_float(p1)),
        "p2": (p2, _format_float(p2)),
        "optical_axis_x": (opt_x, f"{opt_x:+d} px" if opt_x != 0 else "0 px"),
        "optical_axis_y": (opt_y, f"{opt_y:+d} px" if opt_y != 0 else "0 px"),
        "view_axis_x": (view_x, f"{view_x:+d} px" if view_x != 0 else "0 px"),
        "view_axis_y": (view_y, f"{view_y:+d} px" if view_y != 0 else "0 px"),
        "reserved2": (
            res2_raw.hex().upper(),
            "All 0xFF (OK)" if all(b == 0xFF for b in res2_raw) else f"Non-FF ({res2_raw.hex(' ').upper()})",
        ),
        "reserved3": (
            res3_raw.hex().upper(),
            "All 0xFF (OK)" if all(b == 0xFF for b in res3_raw) else f"Non-FF ({res3_raw[:4].hex(' ').upper()}...)",
        ),
        "supplier_code": (supplier_str, supplier_str or "(empty)"),
        "part_number": (part_str, part_str or "(empty)"),
        "production_date": (date_str, date_str),
        "serial_number": (serial_str, serial_str or "(empty)"),
        "checksum": (
            crc_stored,
            f"0x{crc_stored:04X} (calc: 0x{crc_calc:04X}, {'PASS' if crc_ok else 'FAIL'})",
        ),
    }

    for spec in FIELD_SPECS:
        raw_val = _slice(spec.offset, spec.size)
        val, disp = values_by_key[spec.key]
        fields.append(
            FieldRecord(
                key=spec.key,
                name=spec.name,
                offset=spec.offset,
                size=spec.size,
                data_format=spec.data_format,
                byte_order=spec.byte_order,
                raw_bytes=raw_val,
                value=val,
                display_value=disp,
                note=spec.note,
                region=spec.region,
            )
        )

    return CameraIntrinsicData(
        signature=sig_str,
        signature_ok=sig_ok,
        parameter_version=ver_val,
        calibration_model=model_val,
        calibration_model_name=model_name,
        fx=fx,
        fy=fy,
        cx=cx,
        cy=cy,
        k1=k1,
        k2=k2,
        k3=k3,
        k4=k4,
        p1=p1,
        p2=p2,
        optical_axis_x=opt_x,
        optical_axis_y=opt_y,
        view_axis_x=view_x,
        view_axis_y=view_y,
        supplier_code=supplier_str,
        part_number=part_str,
        production_date=date_str,
        serial_number=serial_str,
        checksum_stored=crc_stored,
        checksum_calc=crc_calc,
        checksum_ok=crc_ok,
        checksum_diag=checksum_diag,
        base_addr=base_addr,
        raw_dump=bytes(data),
        fields=fields,
        warnings=warnings,
    )


def parse_production_date_to_bcd(date_str: str) -> bytes:
    """Parse 'YYYY.MM.DD', 'YYYY-MM-DD', or 'YYYYMMDD' into 4 BCD bytes (e.g., b'\\x20\\x18\\x03\\x06')."""
    digits = re.sub(r"[^0-9]", "", date_str.strip())
    if len(digits) != 8:
        raise ValueError(
            f"생산연월일 형식이 올바르지 않습니다: '{date_str}' (예: 2024.01.04 또는 20240104)"
        )
    yyyy = int(digits[0:4])
    mm = int(digits[4:6])
    dd = int(digits[6:8])
    if not (1900 <= yyyy <= 2199):
        raise ValueError(f"유효하지 않은 연도입니다: {yyyy}")
    if not (1 <= mm <= 12):
        raise ValueError(f"유효하지 않은 월입니다: {mm:02d}")
    if not (1 <= dd <= 31):
        raise ValueError(f"유효하지 않은 일입니다: {dd:02d}")
    return bytes.fromhex(digits)


def _encode_ascii_field(text: str, max_len: int, field_label: str) -> bytes:
    try:
        raw = text.encode("ascii")
    except UnicodeEncodeError as exc:
        raise ValueError(f"{field_label}은(는) ASCII 문자만 입력할 수 있습니다: '{text}'") from exc
    if len(raw) > max_len:
        raise ValueError(f"{field_label} 길이가 {max_len}바이트를 초과했습니다 ({len(raw)}B): '{text}'")
    return raw


def build_parameter_block_127(
    calibration_model: int = 1,
    fx: float = 385.125,
    fy: float = 385.25,
    cx: float = 640.5,
    cy: float = 472.75,
    k1: float = -0.02345,
    k2: float = 0.00123,
    k3: float = -0.00045,
    k4: float = 0.00006,
    p1: float = 0.0,
    p2: float = 0.0,
    optical_axis_x: int = -2,
    optical_axis_y: int = 3,
    view_axis_x: int = -5,
    view_axis_y: int = 1,
    supplier_code: str = "DK9C",
    part_number: str = "99240CV010",
    production_date: str | bytes = "2018.03.06",
    serial_number: str = "QEQ1234",
    parameter_version: int = 2,
    signature: str = "PA",
) -> bytes:
    """Encode all 25 fields into the exact 127-byte EEPROM parameter block (0x20..0x9E) with CRC16-XMODEM."""
    sig_bytes = _encode_ascii_field(signature, 2, "Signature").ljust(2, b"\x00")
    if parameter_version < 0:
        raise ValueError("Parameter version은 0 이상이어야 합니다.")
    if calibration_model not in (0, 1):
        raise ValueError(f"Calibration model은 0 (Jhang) 또는 1 (FishEye)이어야 합니다 (입력: {calibration_model}).")

    float_fields = (
        ("fx", fx), ("fy", fy), ("cx", cx), ("cy", cy),
        ("k1", k1), ("k2", k2), ("k3", k3), ("k4", k4),
        ("p1", p1), ("p2", p2),
    )
    for label, val in float_fields:
        if not math.isfinite(float(val)):
            raise ValueError(f"{label} 값이 유효한 실수가 아닙니다: {val}")

    axis_fields = (
        ("Optical Axis X", optical_axis_x),
        ("Optical Axis Y", optical_axis_y),
        ("View Axis X", view_axis_x),
        ("View Axis Y", view_axis_y),
    )
    for label, aval in axis_fields:
        if not (-128 <= int(aval) <= 127):
            raise ValueError(f"{label} 값은 -128 ~ 127 범위여야 합니다 (입력: {aval}).")

    sup_bytes = _encode_ascii_field(supplier_code.strip(), 4, "Supplier code").ljust(4, b"\x00")
    part_bytes = _encode_ascii_field(part_number.strip(), 10, "Part number").ljust(10, b"\x00")
    if isinstance(production_date, (bytes, bytearray)):
        if len(production_date) != 4:
            raise ValueError("production_date 바이트는 정확히 4바이트여야 합니다.")
        date_bytes = bytes(production_date)
    else:
        date_bytes = parse_production_date_to_bcd(production_date)
    sn_bytes = _encode_ascii_field(serial_number.strip(), 11, "Serial Number").rjust(11, b"\x00")

    buf = bytearray([0xFF] * PARAM_TOTAL_LEN)

    def _put(abs_addr: int, payload: bytes) -> None:
        rel = abs_addr - PARAM_START_ADDR
        buf[rel : rel + len(payload)] = payload

    _put(0x20, sig_bytes)
    _put(0x22, struct.pack("<Q", int(parameter_version)))
    _put(0x2A, struct.pack("<I", int(calibration_model)))
    _put(0x2E, struct.pack("<f", float(fx)))
    _put(0x32, struct.pack("<f", float(fy)))
    _put(0x36, struct.pack("<f", float(cx)))
    _put(0x3A, struct.pack("<f", float(cy)))
    _put(0x3E, struct.pack("<f", float(k1)))
    _put(0x42, struct.pack("<f", float(k2)))
    _put(0x46, struct.pack("<f", float(k3)))
    _put(0x4A, struct.pack("<f", float(k4)))
    # Reserved1 (0x4E..0x61) stays 0xFF
    _put(0x62, struct.pack("<f", float(p1)))
    _put(0x66, struct.pack("<f", float(p2)))
    _put(0x6A, struct.pack("b", int(optical_axis_x)))
    _put(0x6B, struct.pack("b", int(optical_axis_y)))
    _put(0x6C, struct.pack("b", int(view_axis_x)))
    _put(0x6D, struct.pack("b", int(view_axis_y)))
    # Reserved2 (0x6E..0x71) & Reserved3 (0x72..0x7F) stay 0xFF
    _put(0x80, sup_bytes)
    _put(0x84, part_bytes)
    _put(0x8E, date_bytes)
    _put(0x92, sn_bytes)

    crc = crc16_xmodem(bytes(buf[:CRC_DATA_LEN]))
    _put(0x9D, struct.pack("<H", crc))
    return bytes(buf)


def build_sample_eeprom_256(
    calibration_model: int = 1,
    fx: float = 385.125,
    fy: float = 385.25,
    cx: float = 640.5,
    cy: float = 472.75,
    k1: float = -0.02345,
    k2: float = 0.00123,
    k3: float = -0.00045,
    k4: float = 0.00006,
    p1: float = 0.0,
    p2: float = 0.0,
    optical_axis_x: int = -2,
    optical_axis_y: int = 3,
    view_axis_x: int = -5,
    view_axis_y: int = 1,
    supplier_code: str = "DK9C",
    part_number: str = "99240CV010",
    production_date_bcd: bytes = b"\x20\x18\x03\x06",
    serial_number: str = "QEQ1234",
    parameter_version: int = 2,
) -> bytes:
    """Build a valid 256-byte EEPROM image (0x00..0xFF) matching the MCNEX spec."""
    buf = bytearray([0xFF] * 256)
    block = build_parameter_block_127(
        calibration_model=calibration_model,
        fx=fx,
        fy=fy,
        cx=cx,
        cy=cy,
        k1=k1,
        k2=k2,
        k3=k3,
        k4=k4,
        p1=p1,
        p2=p2,
        optical_axis_x=optical_axis_x,
        optical_axis_y=optical_axis_y,
        view_axis_x=view_axis_x,
        view_axis_y=view_axis_y,
        supplier_code=supplier_code,
        part_number=part_number,
        production_date=production_date_bcd,
        serial_number=serial_number,
        parameter_version=parameter_version,
    )
    buf[PARAM_START_ADDR : PARAM_START_ADDR + PARAM_TOTAL_LEN] = block
    return bytes(buf)


def to_dict(parsed: CameraIntrinsicData) -> dict[str, Any]:
    """Convert parsed EEPROM parameters into a JSON-serializable dictionary."""
    return {
        "validation": {
            "signature": parsed.signature,
            "signature_ok": parsed.signature_ok,
            "checksum_algorithm": "CRC16-CCITT-XMODEM (poly=0x1021, init=0x0000, LE)",
            "checksum_stored": f"0x{parsed.checksum_stored:04X}",
            "checksum_calculated": f"0x{parsed.checksum_calc:04X}",
            "checksum_ok": parsed.checksum_ok,
            "checksum_diag": parsed.checksum_diag,
            "warnings": list(parsed.warnings),
        },
        "header": {
            "parameter_version": parsed.parameter_version,
            "calibration_model": parsed.calibration_model,
            "calibration_model_name": parsed.calibration_model_name,
            "distortion_model": parsed.distortion_model_tag,
        },
        "intrinsic": {
            "fx": parsed.fx,
            "fy": parsed.fy,
            "cx": parsed.cx,
            "cy": parsed.cy,
            "camera_matrix": parsed.camera_matrix,
        },
        "distortion": {
            "k1": parsed.k1,
            "k2": parsed.k2,
            "k3": parsed.k3,
            "k4": parsed.k4,
            "p1": parsed.p1,
            "p2": parsed.p2,
            "distortion_coefficients": parsed.distortion_coeffs,
        },
        "axis": {
            "optical_axis_x": parsed.optical_axis_x,
            "optical_axis_y": parsed.optical_axis_y,
            "view_axis_x": parsed.view_axis_x,
            "view_axis_y": parsed.view_axis_y,
        },
        "manufacturing": {
            "supplier_code": parsed.supplier_code,
            "part_number": parsed.part_number,
            "production_date": parsed.production_date,
            "serial_number": parsed.serial_number,
        },
    }


def to_json(parsed: CameraIntrinsicData) -> str:
    """Export parsed parameters as formatted UTF-8 JSON."""
    return json.dumps(to_dict(parsed), indent=2, ensure_ascii=False)


def to_opencv_yaml(parsed: CameraIntrinsicData) -> str:
    """Export parsed parameters in OpenCV FileStorage (%YAML:1.0) format."""
    k_vals = [
        parsed.fx, 0.0, parsed.cx,
        0.0, parsed.fy, parsed.cy,
        0.0, 0.0, 1.0,
    ]
    d_vals = parsed.distortion_coeffs
    d_cols = len(d_vals)

    def _fmt_list(vals: list[float]) -> str:
        return ", ".join(repr(float(v)) if math.isfinite(v) else "0.0" for v in vals)

    lines = [
        "%YAML:1.0",
        "---",
        f"# MCNEX Camera Intrinsic Parameters",
        f"# Supplier: {parsed.supplier_code} | Part: {parsed.part_number} | Date: {parsed.production_date} | SN: {parsed.serial_number}",
        f"# Signature: {parsed.signature} ({'OK' if parsed.signature_ok else 'MISMATCH'}) | CRC16-XMODEM: 0x{parsed.checksum_stored:04X} ({'PASS' if parsed.checksum_ok else 'FAIL'})",
        f'supplier_code: "{parsed.supplier_code}"',
        f'part_number: "{parsed.part_number}"',
        f'production_date: "{parsed.production_date}"',
        f'serial_number: "{parsed.serial_number}"',
        f"parameter_version: {parsed.parameter_version}",
        f"calibration_model: {parsed.calibration_model}",
        f'distortion_model: "{parsed.distortion_model_tag}"',
        "camera_matrix: !!opencv-matrix",
        "   rows: 3",
        "   cols: 3",
        "   dt: d",
        f"   data: [ {_fmt_list(k_vals)} ]",
        "distortion_coefficients: !!opencv-matrix",
        "   rows: 1",
        f"   cols: {d_cols}",
        "   dt: d",
        f"   data: [ {_fmt_list(d_vals)} ]",
        f"optical_axis_offset: [ {parsed.optical_axis_x}, {parsed.optical_axis_y} ]",
        f"view_axis_offset: [ {parsed.view_axis_x}, {parsed.view_axis_y} ]",
    ]
    if parsed.calibration_model == 1:
        lines.append(f"# FishEye 4-param D = [k1, k2, k3, k4] (p1={parsed.p1}, p2={parsed.p2})")
    else:
        lines.append(f"# Jhang/Zhang 5-param D = [k1, k2, p1, p2, k3] (k4={parsed.k4})")
    return "\n".join(lines) + "\n"


def to_csv(parsed: CameraIntrinsicData) -> str:
    """Export all 25 parsed EEPROM fields as CSV."""
    output = io.StringIO()
    writer = csv.writer(output)
    writer.writerow(["Address", "Size(B)", "Name", "Format", "Byte Order", "Raw Hex", "Value", "Description"])
    for rec in parsed.fields:
        writer.writerow([
            rec.addr_range_str,
            rec.size,
            rec.name,
            rec.data_format,
            rec.byte_order,
            rec.raw_hex,
            rec.display_value,
            rec.note,
        ])
    return output.getvalue()


def to_text_report(parsed: CameraIntrinsicData) -> str:
    """Export a human-readable calibration report."""
    lines = [
        "================================================================",
        "  Camera Intrinsic Parameter Report (MCNEX EEPROM 0x20~0x9E)",
        "================================================================",
        f"Signature        : {parsed.signature} ({'OK' if parsed.signature_ok else 'MISMATCH'})",
        f"CRC16-XMODEM     : stored=0x{parsed.checksum_stored:04X}, calc=0x{parsed.checksum_calc:04X} ({'PASS' if parsed.checksum_ok else 'FAIL'})",
    ]
    if parsed.checksum_diag:
        lines.append(f"CRC Diag         : {parsed.checksum_diag}")
    lines.extend([
        f"Parameter Version: {parsed.parameter_version}",
        f"Calibration Model: {parsed.calibration_model} ({parsed.calibration_model_name})",
        "",
        "[Manufacturing Info]",
        f"  Supplier Code  : {parsed.supplier_code}",
        f"  Part Number    : {parsed.part_number}",
        f"  Production Date: {parsed.production_date}",
        f"  Serial Number  : {parsed.serial_number}",
        "",
        "[Camera Matrix K (3x3)]",
        f"  [ {_format_float(parsed.fx):>14s}, {'0.0':>14s}, {_format_float(parsed.cx):>14s} ]",
        f"  [ {'0.0':>14s}, {_format_float(parsed.fy):>14s}, {_format_float(parsed.cy):>14s} ]",
        f"  [ {'0.0':>14s}, {'0.0':>14s}, {'1.0':>14s} ]",
        "",
        "[Distortion Coefficients]",
        f"  k1 = {_format_float(parsed.k1)}",
        f"  k2 = {_format_float(parsed.k2)}",
        f"  k3 = {_format_float(parsed.k3)}",
        f"  k4 = {_format_float(parsed.k4)}",
        f"  p1 = {_format_float(parsed.p1)}",
        f"  p2 = {_format_float(parsed.p2)}",
        "",
        "[Axis Offsets (int8, 2's complement)]",
        f"  Optical Axis   : X={parsed.optical_axis_x:+d}, Y={parsed.optical_axis_y:+d}",
        f"  View Axis      : X={parsed.view_axis_x:+d}, Y={parsed.view_axis_y:+d}",
        "",
        "[All Fields]",
    ])
    for rec in parsed.fields:
        lines.append(
            f"  {rec.addr_range_str:<10s} ({rec.size:2d}B) {rec.name:<26s}: {rec.display_value}  [{rec.raw_hex}]"
        )
    if parsed.warnings:
        lines.extend(["", "[Warnings]"])
        for w in parsed.warnings:
            lines.append(f"  - {w}")
    return "\n".join(lines) + "\n"


def load_bytes_from_file(path: str) -> tuple[bytes, int]:
    """Load raw EEPROM bytes from a .bin file or whitespace/comma-separated .hex/.txt dump.

    Returns:
        (raw_bytes, inferred_base_addr)
    """
    lower = path.lower()
    if lower.endswith(".bin"):
        with open(path, "rb") as f:
            raw = f.read()
    else:
        with open(path, "r", encoding="utf-8", errors="replace") as f:
            text = f.read()
        # Strip inline comments starting with # or //
        lines = [re.sub(r"(#|//).*$", "", ln) for ln in text.splitlines()]
        cleaned = " ".join(lines)
        tokens = re.findall(r"(?:0[xX])?[0-9a-fA-F]{2}\b", cleaned)
        if not tokens:
            raise ValueError("파일에서 유효한 HEX 바이트 데이터를 찾을 수 없습니다.")
        raw = bytes(int(tok, 16) for tok in tokens)

    # Infer base address: 127/128-byte dump starting with "PA" is 0x20-based
    if len(raw) in (PARAM_TOTAL_LEN, PARAM_TOTAL_LEN + 1) and raw[:2] == SIGNATURE_EXPECTED:
        return raw, PARAM_START_ADDR
    if len(raw) < PARAM_END_ADDR + 1 and len(raw) >= PARAM_TOTAL_LEN and raw[:2] == SIGNATURE_EXPECTED:
        return raw, PARAM_START_ADDR
    return raw, 0x00


def load_params_from_json_or_yaml(path: str) -> dict[str, Any]:
    """Load camera intrinsic parameters exported by this tool (JSON or OpenCV %YAML:1.0)."""
    with open(path, "r", encoding="utf-8") as f:
        text = f.read()

    lower = path.lower()
    if lower.endswith(".json"):
        doc = json.loads(text)
        header = doc.get("header", {})
        intr = doc.get("intrinsic", {})
        dist = doc.get("distortion", {})
        axis = doc.get("axis", {})
        mfg = doc.get("manufacturing", {})
        return {
            "signature": "PA",
            "parameter_version": int(header.get("parameter_version", 2)),
            "calibration_model": int(header.get("calibration_model", 1)),
            "fx": float(intr.get("fx", 0.0)),
            "fy": float(intr.get("fy", 0.0)),
            "cx": float(intr.get("cx", 0.0)),
            "cy": float(intr.get("cy", 0.0)),
            "k1": float(dist.get("k1", 0.0)),
            "k2": float(dist.get("k2", 0.0)),
            "k3": float(dist.get("k3", 0.0)),
            "k4": float(dist.get("k4", 0.0)),
            "p1": float(dist.get("p1", 0.0)),
            "p2": float(dist.get("p2", 0.0)),
            "optical_axis_x": int(axis.get("optical_axis_x", 0)),
            "optical_axis_y": int(axis.get("optical_axis_y", 0)),
            "view_axis_x": int(axis.get("view_axis_x", 0)),
            "view_axis_y": int(axis.get("view_axis_y", 0)),
            "supplier_code": str(mfg.get("supplier_code", "")),
            "part_number": str(mfg.get("part_number", "")),
            "production_date": str(mfg.get("production_date", "")),
            "serial_number": str(mfg.get("serial_number", "")),
        }

    # OpenCV %YAML:1.0 FileStorage parsing (regex-based so no dependency on custom YAML tag handlers)
    def _str_field(key: str, default: str = "") -> str:
        m = re.search(rf'^\s*{re.escape(key)}\s*:\s*"?([^"\r\n#]+)"?', text, re.MULTILINE)
        return m.group(1).strip() if m else default

    def _int_field(key: str, default: int = 0) -> int:
        m = re.search(rf"^\s*{re.escape(key)}\s*:\s*(-?\d+)", text, re.MULTILINE)
        return int(m.group(1)) if m else default

    def _num_list_after(key: str) -> list[float]:
        m = re.search(
            rf"{re.escape(key)}\s*:.*?data\s*:\s*\[([^\]]*)\]",
            text,
            re.DOTALL,
        )
        if not m:
            return []
        return [float(tok) for tok in re.findall(r"[-+]?\d*\.?\d+(?:[eE][-+]?\d+)?", m.group(1))]

    def _pair_list(key: str) -> tuple[int, int]:
        m = re.search(rf"^\s*{re.escape(key)}\s*:\s*\[\s*(-?\d+)\s*,\s*(-?\d+)\s*\]", text, re.MULTILINE)
        if not m:
            return (0, 0)
        return (int(m.group(1)), int(m.group(2)))

    model = _int_field("calibration_model", 1)
    k_mat = _num_list_after("camera_matrix")
    d_vec = _num_list_after("distortion_coefficients")
    if len(k_mat) < 9:
        raise ValueError("YAML에서 camera_matrix (3x3) 데이터를 찾을 수 없습니다.")

    fx, cx, fy, cy = k_mat[0], k_mat[2], k_mat[4], k_mat[5]
    k1 = k2 = k3 = k4 = p1 = p2 = 0.0
    if model == 1:
        if len(d_vec) >= 1:
            k1 = d_vec[0]
        if len(d_vec) >= 2:
            k2 = d_vec[1]
        if len(d_vec) >= 3:
            k3 = d_vec[2]
        if len(d_vec) >= 4:
            k4 = d_vec[3]
    else:
        # OpenCV plumb_bob order: [k1, k2, p1, p2, k3]
        if len(d_vec) >= 1:
            k1 = d_vec[0]
        if len(d_vec) >= 2:
            k2 = d_vec[1]
        if len(d_vec) >= 3:
            p1 = d_vec[2]
        if len(d_vec) >= 4:
            p2 = d_vec[3]
        if len(d_vec) >= 5:
            k3 = d_vec[4]

    opt_x, opt_y = _pair_list("optical_axis_offset")
    view_x, view_y = _pair_list("view_axis_offset")

    return {
        "signature": "PA",
        "parameter_version": _int_field("parameter_version", 2),
        "calibration_model": model,
        "fx": fx,
        "fy": fy,
        "cx": cx,
        "cy": cy,
        "k1": k1,
        "k2": k2,
        "k3": k3,
        "k4": k4,
        "p1": p1,
        "p2": p2,
        "optical_axis_x": opt_x,
        "optical_axis_y": opt_y,
        "view_axis_x": view_x,
        "view_axis_y": view_y,
        "supplier_code": _str_field("supplier_code", ""),
        "part_number": _str_field("part_number", ""),
        "production_date": _str_field("production_date", ""),
        "serial_number": _str_field("serial_number", ""),
    }
