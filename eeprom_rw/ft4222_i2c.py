"""FTDI FT4222H USB-to-I2C Master driver wrapping the `ft4222` (LibFT4222) package."""

from __future__ import annotations

from dataclasses import dataclass
import time
from typing import Any, Callable, Optional

from ft260_i2c import I2CStatus, KNOWN_DEVICES_8BIT

try:
    import ft4222  # type: ignore
except ImportError:  # pragma: no cover - handled gracefully when ft4222 is missing
    ft4222 = None


FT4222_USB_ID = 0x0403601C

# FT4222 I2C Master Flags (matches ft4222.I2CMaster.Flag IntFlag)
FLAG_START = 0x02
FLAG_REPEATED_START = 0x03
FLAG_STOP = 0x04
FLAG_START_AND_STOP = 0x06
FLAG_REPEATED_START_AND_STOP = FLAG_REPEATED_START | FLAG_STOP  # 0x07

MIN_CLOCK_KHZ = 60
MAX_CLOCK_KHZ = 3400
MAX_READ_CHUNK = 256


class FT4222Error(RuntimeError):
    """Raised when an FT4222 device or I2C transaction fails."""


@dataclass(frozen=True)
class FT4222DeviceInfo:
    """Metadata for an FT4222 I2C-capable interface (typically Interface A)."""

    loc_id: int
    serial_number: str
    description: str
    device_id: int

    @property
    def display_name(self) -> str:
        sn = self.serial_number.strip() if self.serial_number else "N/A"
        desc = self.description.strip() if self.description else "FT4222"
        return f"{desc} (SN: {sn}, Loc:0x{self.loc_id:04X})"


def _decode_field(val: Any) -> str:
    if isinstance(val, (bytes, bytearray)):
        return val.decode("utf-8", errors="ignore").strip()
    return str(val or "").strip()


def _is_i2c_capable_ft4222(desc: str, device_id: int) -> bool:
    """Return True if a device detail entry is an I2C-capable FT4222 interface.

    In FT4222 Mode 0 (default I2C + GPIO), Interface A handles I2C while
    Interface B is GPIO-only. In Mode 3 (single interface), description has no ' B'.
    """
    desc_upper = desc.upper()
    is_4222 = ("4222" in desc_upper) or (device_id == FT4222_USB_ID)
    if not is_4222:
        return False
    # Exclude Interface B (GPIO-only in Mode 0/1/2)
    if desc_upper.endswith(" B") or desc_upper == "FT4222 B":
        return False
    return True


def list_ft4222_devices(ft4222_module: Any = None) -> list[FT4222DeviceInfo]:
    """Enumerate connected I2C-capable FT4222 interfaces."""
    mod = ft4222_module if ft4222_module is not None else ft4222
    if mod is None:
        raise FT4222Error("ft4222 패키지가 설치되어 있지 않습니다. `pip install ft4222`를 실행하세요.")

    try:
        count = int(mod.createDeviceInfoList())
    except Exception as exc:
        raise FT4222Error(f"FT4222 장치 검색 실패: {exc}") from exc

    devices: list[FT4222DeviceInfo] = []
    for idx in range(count):
        try:
            detail = mod.getDeviceInfoDetail(idx, update=False)
        except Exception:
            continue

        desc = _decode_field(detail.get("description"))
        serial = _decode_field(detail.get("serial"))
        dev_id = int(detail.get("id", 0))
        loc_id = int(detail.get("location", 0))

        if not _is_i2c_capable_ft4222(desc, dev_id):
            continue

        devices.append(
            FT4222DeviceInfo(
                loc_id=loc_id,
                serial_number=serial,
                description=desc,
                device_id=dev_id,
            )
        )
    return devices


class FT4222I2CDriver:
    """I2C Master driver for FTDI FT4222H using the same interface as FT260I2CDriver."""

    def __init__(self, ft4222_module: Any = None, device: Any = None, clock_khz: int = 100) -> None:
        self._mod = ft4222_module if ft4222_module is not None else ft4222
        self._dev = device
        self._is_open = device is not None
        self._clock_khz = int(clock_khz)
        self._opened_info: Optional[FT4222DeviceInfo] = None

    @property
    def is_open(self) -> bool:
        return self._is_open and self._dev is not None

    @property
    def device_info(self) -> Optional[FT4222DeviceInfo]:
        return self._opened_info

    def _require_open(self) -> Any:
        if not self.is_open or self._dev is None:
            raise FT4222Error("FT4222 장치가 연결되어 있지 않습니다.")
        return self._dev

    def open(self, loc_id: Optional[int] = None, clock_khz: int = 100) -> None:
        """Open an FT4222 I2C interface by USB location ID (or first available)."""
        if self._mod is None:
            raise FT4222Error("ft4222 패키지가 설치되어 있지 않습니다. `pip install ft4222`를 실행하세요.")

        self.close()

        devices = list_ft4222_devices(ft4222_module=self._mod)
        selected_info: Optional[FT4222DeviceInfo] = None

        if loc_id is not None:
            for d in devices:
                if d.loc_id == loc_id:
                    selected_info = d
                    break
            target_loc = int(loc_id)
        else:
            if not devices:
                raise FT4222Error(
                    "FT4222 장치를 찾을 수 없습니다. USB 연결 및 D2XX 드라이버 상태를 확인하세요."
                )
            selected_info = devices[0]
            target_loc = selected_info.loc_id

        try:
            dev = self._mod.openByLocation(target_loc)
        except Exception as exc:
            raise FT4222Error(f"FT4222 장치 열기 실패 (Loc=0x{target_loc:04X}): {exc}") from exc

        self._dev = dev
        self._is_open = True
        self._opened_info = selected_info

        try:
            self.set_clock_khz(clock_khz)
            self.reset_i2c()
        except Exception:
            self.close()
            raise

    def close(self) -> None:
        """Close the FT4222 device handle safely."""
        if self._dev is not None:
            try:
                self._dev.close()
            except Exception:
                pass
        self._dev = None
        self._is_open = False
        self._opened_info = None

    def reset_i2c(self) -> None:
        """Reset FT4222 I2C master controller."""
        dev = self._require_open()
        try:
            dev.i2cMaster_Reset()
        except Exception as exc:
            raise FT4222Error(f"FT4222 I2C Reset 실패: {exc}") from exc

    def set_clock_khz(self, clock_khz: int) -> None:
        """Initialize/update FT4222 I2C SCL frequency in kHz."""
        dev = self._require_open()
        clk = int(clock_khz)
        if not (MIN_CLOCK_KHZ <= clk <= MAX_CLOCK_KHZ):
            raise ValueError(
                f"I2C 클럭은 {MIN_CLOCK_KHZ}~{MAX_CLOCK_KHZ} kHz 범위여야 합니다 (입력: {clk} kHz)."
            )
        try:
            dev.i2cMaster_Init(clk)
        except Exception as exc:
            raise FT4222Error(f"FT4222 I2C 클럭 설정 실패 ({clk} kHz): {exc}") from exc
        self._clock_khz = clk

    def get_i2c_status(self) -> I2CStatus:
        """Query FT4222 I2C controller status and wrap in shared I2CStatus."""
        dev = self._require_open()
        try:
            raw = int(dev.i2cMaster_GetStatus()) & 0xFF
        except Exception as exc:
            raise FT4222Error(f"FT4222 I2C 상태 조회 실패: {exc}") from exc
        return I2CStatus(raw_status=raw, speed_khz=self._clock_khz)

    def _get_flag(self, name: str, fallback: int) -> int:
        if self._mod is not None and hasattr(self._mod, "I2CMaster"):
            flag_cls = getattr(self._mod.I2CMaster, "Flag", None)
            if flag_cls is not None and hasattr(flag_cls, name):
                return int(getattr(flag_cls, name))
        return fallback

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
        """Read sequential bytes from an I2C EEPROM/Flash device via FT4222."""
        del timeout_ms  # LibFT4222 manages timeouts internally
        if not (0x00 <= slave_8bit <= 0xFF):
            raise ValueError(f"유효하지 않은 8-bit I2C 주소입니다: 0x{slave_8bit:02X}")
        if addr_bytes not in (1, 2):
            raise ValueError("addr_bytes는 1 (8-bit) 또는 2 (16-bit)만 지원합니다.")
        if length <= 0:
            raise ValueError("읽기 길이는 1 이상이어야 합니다.")
        if chunk_size <= 0 or chunk_size > MAX_READ_CHUNK:
            raise ValueError(f"chunk_size는 1~{MAX_READ_CHUNK} 범위여야 합니다.")

        dev = self._require_open()
        slave_7bit = (slave_8bit >> 1) & 0x7F
        result = bytearray()

        f_start = self._get_flag("START", FLAG_START)
        f_rep_start = self._get_flag("REPEATED_START", FLAG_REPEATED_START)
        f_stop = self._get_flag("STOP", FLAG_STOP)
        f_start_stop = self._get_flag("START_AND_STOP", FLAG_START_AND_STOP)

        write_flag = f_start if repeated_start else f_start_stop
        read_flag = (f_rep_start | f_stop) if repeated_start else f_start_stop

        offset = 0
        while offset < length:
            cur_addr = mem_addr + offset
            cur_len = min(chunk_size, length - offset)

            if addr_bytes == 2:
                addr_payload = bytes([(cur_addr >> 8) & 0xFF, cur_addr & 0xFF])
            else:
                addr_payload = bytes([cur_addr & 0xFF])

            try:
                dev.i2cMaster_WriteEx(slave_7bit, write_flag, addr_payload)
                if not repeated_start:
                    st = self.get_i2c_status()
                    if st.has_error:
                        raise FT4222Error(
                            f"EEPROM 주소 설정 오류 (addr=0x{cur_addr:04X}): "
                            f"{st.error_summary()} (status=0x{st.raw_status:02X})"
                        )

                chunk = bytes(dev.i2cMaster_ReadEx(slave_7bit, read_flag, cur_len))
                st = self.get_i2c_status()
                if st.has_error:
                    raise FT4222Error(
                        f"I2C Read 오류 (7-bit 0x{slave_7bit:02X} / 8-bit 0x{slave_8bit:02X}): "
                        f"{st.error_summary()} (status=0x{st.raw_status:02X})"
                    )
                if len(chunk) < cur_len:
                    raise FT4222Error(
                        f"I2C Read 불완전 수신 (요청 {cur_len}B, 수신 {len(chunk)}B, "
                        f"addr=0x{cur_addr:04X})"
                    )
            except FT4222Error:
                try:
                    self.reset_i2c()
                except Exception:
                    pass
                raise
            except Exception as exc:
                try:
                    self.reset_i2c()
                except Exception:
                    pass
                raise FT4222Error(
                    f"FT4222 I2C 통신 실패 (7-bit 0x{slave_7bit:02X}, addr=0x{cur_addr:04X}): {exc}"
                ) from exc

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

        dev = self._require_open()
        slave_7bit = (slave_8bit >> 1) & 0x7F
        f_start_stop = self._get_flag("START_AND_STOP", FLAG_START_AND_STOP)
        total = len(data)
        offset = 0

        while offset < total:
            cur_addr = mem_addr + offset
            bytes_to_page_end = page_size - (cur_addr % page_size)
            cur_len = min(page_size, bytes_to_page_end, total - offset)
            chunk = bytes(data[offset : offset + cur_len])

            if addr_bytes == 2:
                addr_payload = bytes([(cur_addr >> 8) & 0xFF, cur_addr & 0xFF])
            else:
                addr_payload = bytes([cur_addr & 0xFF])

            try:
                dev.i2cMaster_WriteEx(slave_7bit, f_start_stop, addr_payload + chunk)
                st = self.get_i2c_status()
                if st.has_error:
                    raise FT4222Error(
                        f"I2C Write 오류 (7-bit 0x{slave_7bit:02X} / addr=0x{cur_addr:04X}): "
                        f"{st.error_summary()} (status=0x{st.raw_status:02X})"
                    )
            except FT4222Error:
                try:
                    self.reset_i2c()
                except Exception:
                    pass
                raise
            except Exception as exc:
                try:
                    self.reset_i2c()
                except Exception:
                    pass
                raise FT4222Error(
                    f"FT4222 I2C Write 실패 (7-bit 0x{slave_7bit:02X}, addr=0x{cur_addr:04X}): {exc}"
                ) from exc

            if write_delay_ms > 0:
                time.sleep(write_delay_ms / 1000.0)

            offset += cur_len
            if progress_cb is not None:
                progress_cb(offset, total)

    def write_reg16(self, slave_8bit: int, reg_addr: int, value_byte: int) -> None:
        """Write a single byte to a 16-bit big-endian device register (e.g., MAX96717F)."""
        if not (0x00 <= slave_8bit <= 0xFF):
            raise ValueError(f"유효하지 않은 8-bit I2C 주소입니다: 0x{slave_8bit:02X}")
        dev = self._require_open()
        slave_7bit = (slave_8bit >> 1) & 0x7F
        f_start_stop = self._get_flag("START_AND_STOP", FLAG_START_AND_STOP)
        payload = bytes([(reg_addr >> 8) & 0xFF, reg_addr & 0xFF, value_byte & 0xFF])
        try:
            dev.i2cMaster_WriteEx(slave_7bit, f_start_stop, payload)
            st = self.get_i2c_status()
            if st.has_error:
                raise FT4222Error(
                    f"FT4222 Register Write 오류 (0x{slave_8bit:02X}, reg=0x{reg_addr:04X}): "
                    f"{st.error_summary()} (status=0x{st.raw_status:02X})"
                )
        except FT4222Error:
            try:
                self.reset_i2c()
            except Exception:
                pass
            raise
        except Exception as exc:
            try:
                self.reset_i2c()
            except Exception:
                pass
            raise FT4222Error(
                f"FT4222 Register Write 실패 (0x{slave_8bit:02X}, reg=0x{reg_addr:04X}): {exc}"
            ) from exc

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
        dev = self._require_open()
        f_start_stop = self._get_flag("START_AND_STOP", FLAG_START_AND_STOP)
        found: list[tuple[int, int, str]] = []
        total = max(1, end_7bit - start_7bit + 1)

        for idx, addr_7bit in enumerate(range(start_7bit, end_7bit + 1), start=1):
            try:
                data = dev.i2cMaster_ReadEx(addr_7bit, f_start_stop, 1)
                st = self.get_i2c_status()
                if data and not st.slave_addr_nack and not st.has_error:
                    addr_8bit = (addr_7bit << 1) & 0xFE
                    label = KNOWN_DEVICES_8BIT.get(addr_8bit, "Unknown Device")
                    found.append((addr_7bit, addr_8bit, label))
                elif st.has_error or st.controller_busy:
                    self.reset_i2c()
            except Exception:
                try:
                    self.reset_i2c()
                except Exception:
                    pass
            if progress_cb is not None:
                progress_cb(idx, total)

        return found
