"""MAX96717F Serializer Write Protect (MFP8, Reg 0x02D6) control and safe EEPROM write workflow.

From MCNEX Camera Specification (Slide 1):
  - Serializer Device : MAX96717F, 8-bit I2C Addr 0x84 (7-bit 0x42)
  - Pin               : Pin 32, MFP8 (Memory Protection Output)
  - Register          : 0x02D6 (16-bit big-endian [0x02, 0xD6])
  - WP OFF (writable) : 0x80 (Low 0V, bit 4 GPIO_OUT = 0)
  - WP ON  (protected): 0x90 (High 1.8V, bit 4 GPIO_OUT = 1)
"""

from __future__ import annotations

from dataclasses import dataclass
import time
from typing import Any, Callable, Optional


DEFAULT_SER_ADDR_8BIT = 0x84
REG_MFP8_WP = 0x02D6

VAL_WP_OFF_LOW = 0x80   # Low (0V): EEPROM data write enabled
VAL_WP_ON_HIGH = 0x90   # High (1.8V): EEPROM data write protected

BIT_GPIO_OUT = 0x10     # Bit 4: MFP8 output level (1=High/Protected, 0=Low/Writable)
BIT_GPIO_IN = 0x08      # Bit 3: MFP8 sensed input level (when read back)


class SerializerWPError(RuntimeError):
    """Raised when reading/setting/verifying the MAX96717F MFP8 WP pin fails."""


@dataclass(frozen=True)
class WPStatus:
    """Decoded state of MAX96717F register 0x02D6 (MFP8)."""

    raw_value: int
    is_protected: bool
    gpio_out_high: bool
    gpio_in_high: bool

    @property
    def label(self) -> str:
        if self.is_protected:
            return f"ON / 보호됨 (0x{self.raw_value:02X}, High 1.8V)"
        return f"OFF / 쓰기 가능 (0x{self.raw_value:02X}, Low 0V)"


def decode_wp_status(raw_value: int) -> WPStatus:
    val = int(raw_value) & 0xFF
    out_high = bool(val & BIT_GPIO_OUT)
    in_high = bool(val & BIT_GPIO_IN)
    return WPStatus(
        raw_value=val,
        is_protected=out_high,
        gpio_out_high=out_high,
        gpio_in_high=in_high,
    )


def read_wp_status(
    driver: Any,
    ser_addr_8bit: int = DEFAULT_SER_ADDR_8BIT,
    repeated_start: bool = True,
) -> WPStatus:
    """Read MAX96717F register 0x02D6 and decode the MFP8 write-protect state."""
    try:
        raw = driver.read_reg16(
            ser_addr_8bit,
            REG_MFP8_WP,
            repeated_start=repeated_start,
        )
    except Exception as exc:
        raise SerializerWPError(
            f"Serializer WP 상태 읽기 실패 (0x{ser_addr_8bit:02X}, reg=0x{REG_MFP8_WP:04X}): {exc}"
        ) from exc
    return decode_wp_status(raw)


def set_write_protect(
    driver: Any,
    protect_on: bool,
    ser_addr_8bit: int = DEFAULT_SER_ADDR_8BIT,
    verify: bool = True,
    settle_ms: int = 10,
    repeated_start: bool = True,
) -> WPStatus:
    """Set MAX96717F MFP8 write-protect pin ON (0x90) or OFF (0x80) and verify by read-back."""
    target_val = VAL_WP_ON_HIGH if protect_on else VAL_WP_OFF_LOW
    action = "ON (보호, 0x90)" if protect_on else "OFF (해제, 0x80)"

    try:
        driver.write_reg16(ser_addr_8bit, REG_MFP8_WP, target_val)
    except Exception as exc:
        raise SerializerWPError(
            f"Serializer WP {action} 설정 실패 (0x{ser_addr_8bit:02X}, reg=0x{REG_MFP8_WP:04X}): {exc}"
        ) from exc

    if settle_ms > 0:
        time.sleep(settle_ms / 1000.0)

    if not verify:
        return decode_wp_status(target_val)

    status = read_wp_status(driver, ser_addr_8bit=ser_addr_8bit, repeated_start=repeated_start)
    if status.is_protected != protect_on:
        raise SerializerWPError(
            f"Serializer WP {action} 검증 실패: 기대={'보호(bit4=1)' if protect_on else '해제(bit4=0)'}, "
            f"실제=0x{status.raw_value:02X} (bit4={int(status.gpio_out_high)})"
        )
    return status


def write_eeprom_with_wp(
    driver: Any,
    eeprom_addr_8bit: int,
    payload: bytes,
    base_addr: int = 0x20,
    addr_bytes: int = 2,
    page_size: int = 8,
    write_delay_ms: int = 10,
    control_wp: bool = True,
    ser_addr_8bit: int = DEFAULT_SER_ADDR_8BIT,
    repeated_start: bool = True,
    verify_readback: bool = True,
    progress_cb: Optional[Callable[[int, int], None]] = None,
    log_cb: Optional[Callable[[str], None]] = None,
) -> tuple[Optional[bytes], Optional[WPStatus]]:
    """Safely write EEPROM bytes with automatic MFP8 WP OFF -> Write -> WP ON -> Read-Back verify.

    Safety invariant:
      If `control_wp` is True, WP ON (0x90) is ALWAYS attempted in `finally`, even if the
      EEPROM write raises an error mid-transfer.
    """
    if not payload:
        raise ValueError("쓸 데이터가 비어 있습니다.")

    def _emit(msg: str) -> None:
        if log_cb is not None:
            log_cb(msg)

    final_wp: Optional[WPStatus] = None
    wp_unlocked = False
    write_error: Optional[BaseException] = None

    try:
        if control_wp:
            _emit(f"Serializer WP 해제 요청 (0x{ser_addr_8bit:02X} reg 0x{REG_MFP8_WP:04X} ← 0x{VAL_WP_OFF_LOW:02X})...")
            wp_off = set_write_protect(
                driver,
                protect_on=False,
                ser_addr_8bit=ser_addr_8bit,
                verify=True,
                settle_ms=10,
                repeated_start=repeated_start,
            )
            wp_unlocked = True
            _emit(f"Serializer WP 해제 확인: {wp_off.label}")

        _emit(
            f"EEPROM Write 시작 (0x{eeprom_addr_8bit:02X}, addr=0x{base_addr:02X}~0x{base_addr + len(payload) - 1:02X}, "
            f"{len(payload)}B, page={page_size}B, t_WR={write_delay_ms}ms)..."
        )
        driver.write_memory(
            slave_8bit=eeprom_addr_8bit,
            mem_addr=base_addr,
            data=payload,
            addr_bytes=addr_bytes,
            page_size=page_size,
            write_delay_ms=write_delay_ms,
            progress_cb=progress_cb,
        )
        _emit("EEPROM Write 전송 완료.")
    except BaseException as exc:
        write_error = exc
        raise
    finally:
        if control_wp and wp_unlocked:
            try:
                _emit(f"Serializer WP 보호 복원 요청 (0x{ser_addr_8bit:02X} reg 0x{REG_MFP8_WP:04X} ← 0x{VAL_WP_ON_HIGH:02X})...")
                final_wp = set_write_protect(
                    driver,
                    protect_on=True,
                    ser_addr_8bit=ser_addr_8bit,
                    verify=True,
                    settle_ms=10,
                    repeated_start=repeated_start,
                )
                _emit(f"Serializer WP 보호 복원 확인: {final_wp.label}")
            except Exception as wp_exc:
                _emit(f"[WARN] Serializer WP 보호 복원 실패: {wp_exc}")
                if write_error is None:
                    raise

    if not verify_readback:
        return None, final_wp

    _emit(f"Read-Back 검증 시작 (0x{base_addr:02X}~0x{base_addr + len(payload) - 1:02X}, {len(payload)}B)...")
    readback = driver.read_memory(
        slave_8bit=eeprom_addr_8bit,
        mem_addr=base_addr,
        length=len(payload),
        addr_bytes=addr_bytes,
        chunk_size=min(32, len(payload)),
        repeated_start=repeated_start,
    )

    if readback != payload:
        mismatches = [
            f"0x{base_addr + i:02X} (write=0x{payload[i]:02X}, read=0x{readback[i]:02X})"
            for i in range(min(len(payload), len(readback)))
            if payload[i] != readback[i]
        ]
        preview = ", ".join(mismatches[:6])
        if len(mismatches) > 6:
            preview += f" ... 외 {len(mismatches) - 6}바이트"
        raise SerializerWPError(
            f"Read-Back 검증 실패 ({len(mismatches)}바이트 불일치): {preview}\n"
            "※ WP 핀이 실제로 해제되었는지(Low 0V), EEPROM Page Size가 맞는지, 전원 상태를 확인하세요."
        )

    _emit("Read-Back 검증 성공: Write 데이터와 100% 일치합니다.")
    return readback, final_wp
