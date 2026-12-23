"""FTDI FT260 USB-to-I2C HID driver implementing AN_394 report framing."""

from __future__ import annotations

from dataclasses import dataclass
import time
from typing import Any, Callable, Optional

try:
    import hid  # type: ignore
except ImportError:  # pragma: no cover - handled gracefully when hidapi is missing
    hid = None


FT260_VID = 0x0403
FT260_PID = 0x6030

# FT260 HID Feature Reports (AN_394)
REPORT_SYSTEM_SETTING = 0xA1
SUBCMD_I2C_RESET = 0x20
SUBCMD_I2C_CLOCK = 0x22
REPORT_I2C_STATUS = 0xC0

# FT260 HID Output / Input Reports (AN_394)
REPORT_I2C_READ_REQ = 0xC2
REPORT_I2C_WRITE_BASE = 0xD0  # 0xD0 .. 0xDE (4 .. 60 payload bytes in 4-byte steps)

# FT260 I2C Transaction Flags
FLAG_NONE = 0x00
FLAG_START = 0x02
FLAG_REPEATED_START = 0x03
FLAG_STOP = 0x04
FLAG_START_AND_STOP = 0x06
FLAG_REPEATED_START_AND_STOP = 0x07

# I2C Status Register Bits (Feature Report 0xC0, byte 1)
STATUS_CONTROLLER_BUSY = 0x01
STATUS_ERROR = 0x02
STATUS_SLAVE_ADDR_NACK = 0x04
STATUS_DATA_NACK = 0x08
STATUS_ARBITRATION_LOST = 0x10
STATUS_CONTROLLER_IDLE = 0x20
STATUS_BUS_BUSY = 0x40

# Known MCNEX camera chain 8-bit I2C addresses
KNOWN_DEVICES_8BIT: dict[int, str] = {
    0xD4: "MAX96714R (Deserializer)",
    0x84: "MAX96717F (Serializer)",
    0xA0: "EEPROM (Camera Parameter)",
    0x6C: "Image Sensor",
}

MIN_CLOCK_KHZ = 60
MAX_CLOCK_KHZ = 3400
MAX_WRITE_CHUNK = 60
MAX_READ_CHUNK = 256


class FT260Error(RuntimeError):
    """Raised when an FT260 HID or I2C transaction fails."""


@dataclass(frozen=True)
class FT260DeviceInfo:
    """Metadata for a single FT260 I2C/GPIO HID interface (Interface 0)."""

    path: bytes | str
    vid: int
    pid: int
    interface_number: int
    manufacturer: str
    product: str
    serial_number: str

    @property
    def display_name(self) -> str:
        sn = self.serial_number.strip() if self.serial_number else "N/A"
        prod = self.product.strip() if self.product else "FT260"
        return f"{prod} (SN: {sn}, VID:0x{self.vid:04X} PID:0x{self.pid:04X})"


@dataclass(frozen=True)
class I2CStatus:
    """Parsed response from FT260 Get I2C Status (Feature Report 0xC0)."""

    raw_status: int
    speed_khz: int

    @property
    def controller_busy(self) -> bool:
        return bool(self.raw_status & STATUS_CONTROLLER_BUSY)

    @property
    def error(self) -> bool:
        return bool(self.raw_status & STATUS_ERROR)

    @property
    def slave_addr_nack(self) -> bool:
        return bool(self.raw_status & STATUS_SLAVE_ADDR_NACK)

    @property
    def data_nack(self) -> bool:
        return bool(self.raw_status & STATUS_DATA_NACK)

    @property
    def arbitration_lost(self) -> bool:
        return bool(self.raw_status & STATUS_ARBITRATION_LOST)

    @property
    def controller_idle(self) -> bool:
        return bool(self.raw_status & STATUS_CONTROLLER_IDLE)

    @property
    def bus_busy(self) -> bool:
        return bool(self.raw_status & STATUS_BUS_BUSY)

    @property
    def has_error(self) -> bool:
        return bool(
            self.raw_status
            & (
                STATUS_ERROR
                | STATUS_SLAVE_ADDR_NACK
                | STATUS_DATA_NACK
                | STATUS_ARBITRATION_LOST
            )
        )

    def error_summary(self) -> str:
        flags: list[str] = []
        if self.slave_addr_nack:
            flags.append("Slave Address NACK")
        if self.data_nack:
            flags.append("Data NACK")
        if self.arbitration_lost:
            flags.append("Arbitration Lost")
        if self.error and not flags:
            flags.append("I2C Error")
        elif self.error:
            flags.append("Error Bit")
        return ", ".join(flags) if flags else "OK"


def _is_i2c_interface(dev_dict: dict[str, Any]) -> bool:
    """Return True if a hid.enumerate entry represents FT260 Interface 0 (I2C/GPIO)."""
    iface = dev_dict.get("interface_number", -1)
    if iface == 0:
        return True
    if iface > 0:
        return False

    # On some platforms/backends interface_number is -1; filter Windows MI_01 (UART)
    raw_path = dev_dict.get("path", b"")
    path_str = (
        raw_path.decode("utf-8", errors="ignore").lower()
        if isinstance(raw_path, (bytes, bytearray))
        else str(raw_path).lower()
    )
    if "mi_01" in path_str:
        return False
    return True


def list_ft260_devices(
    vid: int = FT260_VID,
    pid: int = FT260_PID,
    hid_module: Any = None,
) -> list[FT260DeviceInfo]:
    """Enumerate connected FT260 Interface 0 (I2C/GPIO) HID devices."""
    mod = hid_module if hid_module is not None else hid
    if mod is None:
        raise FT260Error("hidapi 패키지가 설치되어 있지 않습니다. `pip install hidapi`를 실행하세요.")

    try:
        raw_list = mod.enumerate(vid, pid)
    except Exception as exc:
        raise FT260Error(f"FT260 장치 검색 실패: {exc}") from exc

    devices: list[FT260DeviceInfo] = []
    for entry in raw_list:
        if not _is_i2c_interface(entry):
            continue
        devices.append(
            FT260DeviceInfo(
                path=entry.get("path", b""),
                vid=int(entry.get("vendor_id", vid)),
                pid=int(entry.get("product_id", pid)),
                interface_number=int(entry.get("interface_number", -1)),
                manufacturer=str(entry.get("manufacturer_string") or ""),
                product=str(entry.get("product_string") or "FT260"),
                serial_number=str(entry.get("serial_number") or ""),
            )
        )
    return devices


def build_write_report(slave_7bit: int, data: bytes, flag: int = FLAG_START_AND_STOP) -> list[int]:
    """Build an AN_394 FT260 I2C Write Output Report packet (0xD0..0xDE)."""
    if not (0x00 <= slave_7bit <= 0x7F):
        raise ValueError(f"유효하지 않은 7-bit I2C 주소입니다: 0x{slave_7bit:02X}")
    n = len(data)
    if not (1 <= n <= MAX_WRITE_CHUNK):
        raise ValueError(f"FT260 I2C 단일 쓰기 길이는 1~{MAX_WRITE_CHUNK} 바이트여야 합니다 (현재 {n}).")

    k = (n - 1) // 4
    report_id = REPORT_I2C_WRITE_BASE + k
    packet_len = 4 + 4 * (k + 1)
    packet = [report_id, slave_7bit & 0x7F, flag & 0xFF, n] + list(data)
    if len(packet) < packet_len:
        packet.extend([0] * (packet_len - len(packet)))
    return packet


def build_read_request_report(
    slave_7bit: int,
    length: int,
    flag: int = FLAG_START_AND_STOP,
) -> list[int]:
    """Build an AN_394 FT260 I2C Read Request Output Report packet (0xC2)."""
    if not (0x00 <= slave_7bit <= 0x7F):
        raise ValueError(f"유효하지 않은 7-bit I2C 주소입니다: 0x{slave_7bit:02X}")
    if not (1 <= length <= 0xFFFF):
        raise ValueError(f"유효하지 않은 I2C 읽기 길이입니다: {length}")
    return [
        REPORT_I2C_READ_REQ,
        slave_7bit & 0x7F,
        flag & 0xFF,
        length & 0xFF,
        (length >> 8) & 0xFF,
    ]


class FT260I2CDriver:
    """Clean HID-over-I2C driver for FTDI FT260 (AN_394 compliant)."""

    def __init__(self, hid_module: Any = None, hid_device: Any = None) -> None:
        self._hid_module = hid_module if hid_module is not None else hid
        self._dev = hid_device
        self._is_open = hid_device is not None
        self._opened_info: Optional[FT260DeviceInfo] = None

    @property
    def is_open(self) -> bool:
        return self._is_open and self._dev is not None

    @property
    def device_info(self) -> Optional[FT260DeviceInfo]:
        return self._opened_info

    def _require_open(self) -> Any:
        if not self.is_open or self._dev is None:
            raise FT260Error("FT260 장치가 연결되어 있지 않습니다.")
        return self._dev

    def open(
        self,
        path: Optional[bytes | str] = None,
        vid: int = FT260_VID,
        pid: int = FT260_PID,
        clock_khz: int = 100,
    ) -> None:
        """Open FT260 I2C interface by HID path (or first available matching VID/PID)."""
        if self._hid_module is None:
            raise FT260Error("hidapi 패키지가 설치되어 있지 않습니다. `pip install hidapi`를 실행하세요.")

        self.close()

        selected_info: Optional[FT260DeviceInfo] = None
        devices = list_ft260_devices(vid=vid, pid=pid, hid_module=self._hid_module)

        if path is not None:
            for d in devices:
                if d.path == path:
                    selected_info = d
                    break
            target_path = path
        else:
            if not devices:
                raise FT260Error(
                    f"FT260 장치를 찾을 수 없습니다 (VID=0x{vid:04X}, PID=0x{pid:04X}). "
                    "USB 연결 및 드라이버 상태를 확인하세요."
                )
            selected_info = devices[0]
            target_path = selected_info.path

        dev = self._hid_module.device()
        try:
            dev.open_path(target_path)
            dev.set_nonblocking(0)
        except Exception as exc:
            raise FT260Error(f"FT260 장치 열기 실패: {exc}") from exc

        self._dev = dev
        self._is_open = True
        self._opened_info = selected_info

        try:
            self.reset_i2c()
            self.set_clock_khz(clock_khz)
            self.wait_idle(timeout_s=0.3)
        except Exception:
            self.close()
            raise

    def close(self) -> None:
        """Close the underlying HID handle safely."""
        if self._dev is not None:
            try:
                self._dev.close()
            except Exception:
                pass
        self._dev = None
        self._is_open = False
        self._opened_info = None

    def reset_i2c(self) -> None:
        """Reset FT260 I2C master controller."""
        dev = self._require_open()
        try:
            res = dev.send_feature_report([REPORT_SYSTEM_SETTING, SUBCMD_I2C_RESET])
        except Exception as exc:
            raise FT260Error(f"I2C Reset 실패: {exc}") from exc
        if res < 0:
            raise FT260Error(f"I2C Reset Feature Report 오류 (code={res})")
        time.sleep(0.01)

    def set_clock_khz(self, clock_khz: int) -> None:
        """Configure FT260 I2C SCL frequency in kHz (60..3400)."""
        dev = self._require_open()
        clk = int(clock_khz)
        if not (MIN_CLOCK_KHZ <= clk <= MAX_CLOCK_KHZ):
            raise ValueError(
                f"I2C 클럭은 {MIN_CLOCK_KHZ}~{MAX_CLOCK_KHZ} kHz 범위여야 합니다 (입력: {clk} kHz)."
            )
        payload = [
            REPORT_SYSTEM_SETTING,
            SUBCMD_I2C_CLOCK,
            clk & 0xFF,
            (clk >> 8) & 0xFF,
        ]
        try:
            res = dev.send_feature_report(payload)
        except Exception as exc:
            raise FT260Error(f"I2C 클럭 설정 실패 ({clk} kHz): {exc}") from exc
        if res < 0:
            raise FT260Error(f"I2C 클럭 설정 Feature Report 오류 (code={res})")

    def get_i2c_status(self) -> I2CStatus:
        """Read FT260 I2C status and configured clock speed via Feature Report 0xC0."""
        dev = self._require_open()
        try:
            resp = dev.get_feature_report(REPORT_I2C_STATUS, 64)
        except Exception as exc:
            raise FT260Error(f"I2C 상태 조회 실패: {exc}") from exc
        if not resp or len(resp) < 4:
            raise FT260Error(f"비정상적인 I2C 상태 응답 길이: {len(resp) if resp else 0}")
        raw_status = int(resp[1]) & 0xFF
        speed_khz = (int(resp[2]) & 0xFF) | ((int(resp[3]) & 0xFF) << 8)
        return I2CStatus(raw_status=raw_status, speed_khz=speed_khz)

    def wait_idle(self, timeout_s: float = 0.5, poll_interval_s: float = 0.002) -> I2CStatus:
        """Poll FT260 I2C status until controller is no longer busy."""
        deadline = time.monotonic() + timeout_s
        last_status: Optional[I2CStatus] = None
        while True:
            status = self.get_i2c_status()
            last_status = status
            if not status.controller_busy:
                return status
            if time.monotonic() >= deadline:
                raise FT260Error(
                    f"I2C 컨트롤러 Busy 타임아웃 ({timeout_s:.2f}s, status=0x{status.raw_status:02X})"
                )
            time.sleep(poll_interval_s)

    def _drain_input_buffer(self) -> None:
        """Clear any stale HID input reports before issuing a new read request."""
        dev = self._require_open()
        while True:
            try:
                stale = dev.read(64, 5)
            except Exception:
                break
            if not stale:
                break

    def write(
        self,
        slave_7bit: int,
        data: bytes,
        flag: int = FLAG_START_AND_STOP,
        check_status: bool = True,
    ) -> I2CStatus:
        """Send an I2C write report (1..60 bytes)."""
        dev = self._require_open()
        packet = build_write_report(slave_7bit, data, flag=flag)
        try:
            written = dev.write(packet)
        except Exception as exc:
            raise FT260Error(f"I2C Write 전송 실패 (0x{slave_7bit:02X}): {exc}") from exc
        if written < 0:
            raise FT260Error(f"I2C Write HID 오류 (code={written}, 0x{slave_7bit:02X})")

        status = self.wait_idle()
        if check_status and status.has_error:
            raise FT260Error(
                f"I2C Write 오류 (7-bit 0x{slave_7bit:02X} / 8-bit 0x{slave_7bit << 1:02X}): "
                f"{status.error_summary()} (status=0x{status.raw_status:02X})"
            )
        return status

    def read(
        self,
        slave_7bit: int,
        length: int,
        flag: int = FLAG_START_AND_STOP,
        timeout_ms: int = 500,
    ) -> bytes:
        """Issue an I2C read request (0xC2) and collect HID input report bytes."""
        dev = self._require_open()
        self._drain_input_buffer()

        req = build_read_request_report(slave_7bit, length, flag=flag)
        try:
            written = dev.write(req)
        except Exception as exc:
            raise FT260Error(f"I2C Read 요청 실패 (0x{slave_7bit:02X}): {exc}") from exc
        if written < 0:
            raise FT260Error(f"I2C Read 요청 HID 오류 (code={written}, 0x{slave_7bit:02X})")

        buf = bytearray()
        deadline = time.monotonic() + (timeout_ms / 1000.0)
        while len(buf) < length:
            remaining_ms = int((deadline - time.monotonic()) * 1000)
            if remaining_ms <= 0:
                break
            read_timeout = min(remaining_ms, 200)
            try:
                report = dev.read(64, max(read_timeout, 10))
            except Exception as exc:
                raise FT260Error(f"I2C Read 수신 실패 (0x{slave_7bit:02X}): {exc}") from exc

            if not report:
                status = self.get_i2c_status()
                if not status.controller_busy and status.has_error:
                    raise FT260Error(
                        f"I2C Read 오류 (7-bit 0x{slave_7bit:02X} / 8-bit 0x{slave_7bit << 1:02X}): "
                        f"{status.error_summary()} (status=0x{status.raw_status:02X})"
                    )
                continue

            if len(report) < 2:
                continue
            count = int(report[1]) & 0xFF
            if count == 0:
                continue
            chunk = bytes(report[2 : 2 + count])
            buf.extend(chunk)

        status = self.wait_idle()
        if status.has_error:
            raise FT260Error(
                f"I2C Read 오류 (7-bit 0x{slave_7bit:02X} / 8-bit 0x{slave_7bit << 1:02X}): "
                f"{status.error_summary()} (status=0x{status.raw_status:02X})"
            )

        if len(buf) < length:
            raise FT260Error(
                f"I2C Read 타임아웃/불완전 수신 (요청 {length}B, 수신 {len(buf)}B, "
                f"7-bit 0x{slave_7bit:02X} / status=0x{status.raw_status:02X})"
            )

        return bytes(buf[:length])

    def read_memory(
        self,
        slave_8bit: int,
        mem_addr: int,
        length: int,
        addr_bytes: int = 2,
        chunk_size: int = 32,
        repeated_start: bool = True,
        progress_cb: Optional[Callable[[int, int], None]] = None,
        timeout_ms: int = 500,
    ) -> bytes:
        """Read sequential bytes from an I2C EEPROM/Flash memory device.

        Args:
            slave_8bit: 8-bit I2C device address (e.g., 0xA0 -> 7-bit 0x50).
            mem_addr: Starting memory address offset.
            length: Total number of bytes to read.
            addr_bytes: 2 for 16-bit big-endian [hi, lo] or 1 for 8-bit [lo].
            chunk_size: Maximum bytes per I2C read transaction.
            repeated_start: If True, uses START (0x02) + REPEATED_START_AND_STOP (0x07).
                            If False, uses START_AND_STOP (0x06) + START_AND_STOP (0x06).
            progress_cb: Optional callback invoked as progress_cb(bytes_read, total_bytes).
            timeout_ms: Per-chunk read timeout in milliseconds.
        """
        if not (0x00 <= slave_8bit <= 0xFF):
            raise ValueError(f"유효하지 않은 8-bit I2C 주소입니다: 0x{slave_8bit:02X}")
        if addr_bytes not in (1, 2):
            raise ValueError("addr_bytes는 1 (8-bit) 또는 2 (16-bit)만 지원합니다.")
        if length <= 0:
            raise ValueError("읽기 길이는 1 이상이어야 합니다.")
        if chunk_size <= 0 or chunk_size > MAX_READ_CHUNK:
            raise ValueError(f"chunk_size는 1~{MAX_READ_CHUNK} 범위여야 합니다.")

        slave_7bit = (slave_8bit >> 1) & 0x7F
        result = bytearray()

        write_flag = FLAG_START if repeated_start else FLAG_START_AND_STOP
        read_flag = FLAG_REPEATED_START_AND_STOP if repeated_start else FLAG_START_AND_STOP

        offset = 0
        while offset < length:
            cur_addr = mem_addr + offset
            cur_len = min(chunk_size, length - offset)

            if addr_bytes == 2:
                addr_payload = bytes([(cur_addr >> 8) & 0xFF, cur_addr & 0xFF])
            else:
                addr_payload = bytes([cur_addr & 0xFF])

            try:
                self.write(slave_7bit, addr_payload, flag=write_flag, check_status=False)
                # For Repeated Start, FT260 keeps the bus held until the 0xC2 read finishes.
                # Only fail immediately on error in Stop+Start mode.
                if not repeated_start:
                    st = self.get_i2c_status()
                    if st.has_error:
                        raise FT260Error(
                            f"EEPROM 주소 설정 오류 (addr=0x{cur_addr:04X}): "
                            f"{st.error_summary()} (status=0x{st.raw_status:02X})"
                        )
                chunk = self.read(slave_7bit, cur_len, flag=read_flag, timeout_ms=timeout_ms)
            except FT260Error:
                # Reset controller cleanly so subsequent retries are not stuck in mid-transaction
                try:
                    self.reset_i2c()
                except Exception:
                    pass
                raise

            result.extend(chunk)
            offset += len(chunk)
            if progress_cb is not None:
                progress_cb(offset, length)

        return bytes(result)

    def write_memory(
        self,
        slave_8bit: int,
        mem_addr: int,
        data: bytes,
        addr_bytes: int = 2,
        page_size: int = 8,
        write_delay_ms: int = 10,
        progress_cb: Optional[Callable[[int, int], None]] = None,
    ) -> None:
        """Write sequential bytes to an I2C EEPROM/Flash device with strict page-boundary alignment."""
        if not (0x00 <= slave_8bit <= 0xFF):
            raise ValueError(f"유효하지 않은 8-bit I2C 주소입니다: 0x{slave_8bit:02X}")
        if addr_bytes not in (1, 2):
            raise ValueError("addr_bytes는 1 (8-bit) 또는 2 (16-bit)만 지원합니다.")
        if page_size <= 0:
            raise ValueError("page_size는 1 이상이어야 합니다.")
        if not data:
            raise ValueError("쓸 데이터가 비어 있습니다.")

        slave_7bit = (slave_8bit >> 1) & 0x7F
        max_payload = MAX_WRITE_CHUNK - addr_bytes
        total = len(data)
        offset = 0

        while offset < total:
            cur_addr = mem_addr + offset
            bytes_to_page_end = page_size - (cur_addr % page_size)
            cur_len = min(page_size, bytes_to_page_end, total - offset, max_payload)
            chunk = bytes(data[offset : offset + cur_len])

            if addr_bytes == 2:
                addr_payload = bytes([(cur_addr >> 8) & 0xFF, cur_addr & 0xFF])
            else:
                addr_payload = bytes([cur_addr & 0xFF])

            try:
                self.write(slave_7bit, addr_payload + chunk, flag=FLAG_START_AND_STOP, check_status=True)
            except FT260Error:
                try:
                    self.reset_i2c()
                except Exception:
                    pass
                raise

            if write_delay_ms > 0:
                time.sleep(write_delay_ms / 1000.0)

            offset += cur_len
            if progress_cb is not None:
                progress_cb(offset, total)

    def write_reg16(self, slave_8bit: int, reg_addr: int, value_byte: int) -> None:
        """Write a single byte to a 16-bit big-endian device register (e.g., MAX96717F)."""
        if not (0x00 <= slave_8bit <= 0xFF):
            raise ValueError(f"유효하지 않은 8-bit I2C 주소입니다: 0x{slave_8bit:02X}")
        slave_7bit = (slave_8bit >> 1) & 0x7F
        payload = bytes([(reg_addr >> 8) & 0xFF, reg_addr & 0xFF, value_byte & 0xFF])
        try:
            self.write(slave_7bit, payload, flag=FLAG_START_AND_STOP, check_status=True)
        except FT260Error:
            try:
                self.reset_i2c()
            except Exception:
                pass
            raise

    def read_reg16(self, slave_8bit: int, reg_addr: int, repeated_start: bool = True) -> int:
        """Read a single byte from a 16-bit big-endian device register (e.g., MAX96717F)."""
        data = self.read_memory(
            slave_8bit=slave_8bit,
            mem_addr=reg_addr,
            length=1,
            addr_bytes=2,
            chunk_size=1,
            repeated_start=repeated_start,
        )
        return data[0]

    def scan_bus(
        self,
        start_7bit: int = 0x08,
        end_7bit: int = 0x77,
        progress_cb: Optional[Callable[[int, int], None]] = None,
    ) -> list[tuple[int, int, str]]:
        """Probe 7-bit I2C addresses and return responding (addr_7bit, addr_8bit, label) tuples."""
        found: list[tuple[int, int, str]] = []
        total = max(1, end_7bit - start_7bit + 1)

        for idx, addr_7bit in enumerate(range(start_7bit, end_7bit + 1), start=1):
            try:
                # Issue 1-byte read probe (works safely on EEPROMs/SerDes without modifying registers)
                req = build_read_request_report(addr_7bit, 1, flag=FLAG_START_AND_STOP)
                dev = self._require_open()
                self._drain_input_buffer()
                dev.write(req)
                # Wait briefly for transaction to complete
                deadline = time.monotonic() + 0.03
                received = False
                while time.monotonic() < deadline:
                    rep = dev.read(64, 10)
                    if rep and len(rep) >= 2 and rep[1] > 0:
                        received = True
                        break
                    st = self.get_i2c_status()
                    if not st.controller_busy:
                        break
                st = self.wait_idle(timeout_s=0.1)
                if received and not st.slave_addr_nack and not st.has_error:
                    addr_8bit = (addr_7bit << 1) & 0xFE
                    label = KNOWN_DEVICES_8BIT.get(addr_8bit, "Unknown Device")
                    found.append((addr_7bit, addr_8bit, label))
                elif st.controller_busy or st.arbitration_lost or st.error:
                    self.reset_i2c()
            except Exception:
                try:
                    self.reset_i2c()
                except Exception:
                    pass
            if progress_cb is not None:
                progress_cb(idx, total)

        return found
