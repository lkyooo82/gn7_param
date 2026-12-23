"""Comprehensive unit tests for the Read/Write version (eeprom_rw)."""

from __future__ import annotations

import os
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ft260_i2c import (  # noqa: E402
    FLAG_START_AND_STOP,
    FT260Error,
    FT260I2CDriver,
    REPORT_I2C_READ_REQ,
    STATUS_CONTROLLER_IDLE,
)
from ft4222_i2c import (  # noqa: E402
    FT4222Error,
    FT4222I2CDriver,
)
from intrinsic_parser import (  # noqa: E402
    PARAM_START_ADDR,
    PARAM_TOTAL_LEN,
    build_parameter_block_127,
    build_sample_eeprom_256,
    crc16_xmodem,
    load_params_from_json_or_yaml,
    parse_eeprom_bytes,
    parse_production_date_to_bcd,
    to_json,
    to_opencv_yaml,
)
from serializer_wp import (  # noqa: E402
    REG_MFP8_WP,
    VAL_WP_OFF_LOW,
    VAL_WP_ON_HIGH,
    SerializerWPError,
    read_wp_status,
    set_write_protect,
    write_eeprom_with_wp,
)


class _FakeFT260HID:
    def __init__(self, mem_size: int = 256, addr_bytes: int = 2) -> None:
        self.memory = bytearray([0xFF] * mem_size)
        self.addr_bytes = addr_bytes
        self.write_chunks: list[tuple[int, int, bytes]] = []  # (slave_7bit, mem_addr, data)
        self.read_queue: list[list[int]] = []
        self.status_byte = STATUS_CONTROLLER_IDLE
        self.speed_khz = 100
        self._cur_ptr = 0

    def send_feature_report(self, data: list[int]) -> int:
        return len(data)

    def get_feature_report(self, report_id: int, length: int) -> list[int]:
        return [0xC0, self.status_byte, self.speed_khz & 0xFF, (self.speed_khz >> 8) & 0xFF] + [0] * 60

    def write(self, data: list[int]) -> int:
        rid = data[0]
        if 0xD0 <= rid <= 0xDE:
            slave = data[1]
            count = data[3]
            payload = bytes(data[4 : 4 + count])
            if len(payload) > self.addr_bytes:
                addr = (payload[0] << 8) | payload[1] if self.addr_bytes == 2 else payload[0]
                body = payload[self.addr_bytes :]
                self.write_chunks.append((slave, addr, body))
                self.memory[addr : addr + len(body)] = body
            elif len(payload) == self.addr_bytes:
                self._cur_ptr = (payload[0] << 8) | payload[1] if self.addr_bytes == 2 else payload[0]
        elif rid == REPORT_I2C_READ_REQ:
            req_len = data[3] | (data[4] << 8)
            chunk = bytes(self.memory[self._cur_ptr : self._cur_ptr + req_len])
            self._cur_ptr += len(chunk)
            self.read_queue.append([0xD3, len(chunk)] + list(chunk))
        return len(data)

    def read(self, max_length: int, timeout_ms: int = 0) -> list[int]:
        return self.read_queue.pop(0) if self.read_queue else []

    def close(self) -> None:
        pass


class _FakeFT4222Flag:
    START = 0x02
    REPEATED_START = 0x03
    STOP = 0x04
    START_AND_STOP = 0x06


class _FakeFT4222I2CMaster:
    Flag = _FakeFT4222Flag


class _FakeFT4222Mod:
    I2CMaster = _FakeFT4222I2CMaster


class _FakeFT4222Dev:
    def __init__(self, mem_size: int = 256, addr_bytes: int = 2) -> None:
        self.memory = bytearray([0xFF] * mem_size)
        self.addr_bytes = addr_bytes
        self.write_chunks: list[tuple[int, int, bytes]] = []
        self.status_byte = STATUS_CONTROLLER_IDLE
        self.reset_count = 0
        self._cur_ptr = 0

    def i2cMaster_Init(self, kbps: int) -> None:
        pass

    def i2cMaster_Reset(self) -> None:
        self.reset_count += 1

    def i2cMaster_GetStatus(self) -> int:
        return self.status_byte

    def i2cMaster_WriteEx(self, addr: int, flag: int, data: bytes) -> int:
        payload = bytes(data)
        if len(payload) > self.addr_bytes:
            maddr = (payload[0] << 8) | payload[1] if self.addr_bytes == 2 else payload[0]
            body = payload[self.addr_bytes :]
            self.write_chunks.append((addr, maddr, body))
            self.memory[maddr : maddr + len(body)] = body
        elif len(payload) == self.addr_bytes:
            self._cur_ptr = (payload[0] << 8) | payload[1] if self.addr_bytes == 2 else payload[0]
        return len(payload)

    def i2cMaster_ReadEx(self, addr: int, flag: int, length: int) -> bytes:
        chunk = bytes(self.memory[self._cur_ptr : self._cur_ptr + length])
        self._cur_ptr += len(chunk)
        return chunk

    def close(self) -> None:
        pass


class _FakeChainDriver:
    """Simulates MAX96717F (0x84 reg 0x02D6) + EEPROM (0xA0) for end-to-end WP workflow tests."""

    def __init__(
        self,
        initial_wp: int = VAL_WP_ON_HIGH,
        fail_write_on_call: bool = False,
        corrupt_readback: bool = False,
        ignore_wp_write: bool = False,
    ) -> None:
        self.wp_reg = initial_wp
        self.eeprom = bytearray([0xFF] * 256)
        self.events: list[tuple[str, int]] = []
        self.fail_write_on_call = fail_write_on_call
        self.corrupt_readback = corrupt_readback
        self.ignore_wp_write = ignore_wp_write

    def read_reg16(self, slave_8bit: int, reg_addr: int, repeated_start: bool = True) -> int:
        assert slave_8bit == 0x84 and reg_addr == REG_MFP8_WP
        self.events.append(("read_wp", self.wp_reg))
        return self.wp_reg

    def write_reg16(self, slave_8bit: int, reg_addr: int, value_byte: int) -> None:
        assert slave_8bit == 0x84 and reg_addr == REG_MFP8_WP
        self.events.append(("write_wp", value_byte))
        if not self.ignore_wp_write:
            self.wp_reg = value_byte

    def write_memory(
        self,
        slave_8bit: int,
        mem_addr: int,
        data: bytes,
        addr_bytes: int = 2,
        page_size: int = 8,
        write_delay_ms: int = 10,
        progress_cb=None,
    ) -> None:
        self.events.append(("write_eeprom", mem_addr))
        if self.fail_write_on_call:
            raise RuntimeError("Simulated EEPROM NACK mid-write")
        self.eeprom[mem_addr : mem_addr + len(data)] = data
        if progress_cb is not None:
            progress_cb(len(data), len(data))

    def read_memory(
        self,
        slave_8bit: int,
        mem_addr: int,
        length: int,
        addr_bytes: int = 2,
        chunk_size: int = 32,
        repeated_start: bool = True,
        progress_cb=None,
    ) -> bytes:
        self.events.append(("read_eeprom", mem_addr))
        raw = bytearray(self.eeprom[mem_addr : mem_addr + length])
        if self.corrupt_readback and raw:
            raw[5] ^= 0xFF
        return bytes(raw)


class TestParameterEncoder(unittest.TestCase):
    def test_date_to_bcd_formats(self) -> None:
        self.assertEqual(parse_production_date_to_bcd("2018.03.06"), b"\x20\x18\x03\x06")
        self.assertEqual(parse_production_date_to_bcd("2024-01-04"), b"\x20\x24\x01\x04")
        self.assertEqual(parse_production_date_to_bcd("20261223"), b"\x20\x26\x12\x23")
        with self.assertRaises(ValueError):
            parse_production_date_to_bcd("2024.13.01")
        with self.assertRaises(ValueError):
            parse_production_date_to_bcd("2024.01")

    def test_build_127_roundtrip_fisheye_and_jhang(self) -> None:
        block = build_parameter_block_127(
            calibration_model=1,
            fx=333.01825,
            fy=332.56558,
            cx=641.56537,
            cy=467.63699,
            k1=0.107389,
            k2=-0.034882,
            k3=0.007240,
            k4=-0.000924,
            p1=0.0,
            p2=0.0,
            optical_axis_x=-128,
            optical_axis_y=127,
            view_axis_x=-5,
            view_axis_y=1,
            supplier_code="DK9C",
            part_number="99250AR500",
            production_date="2024.01.04",
            serial_number="TAD0121",
            parameter_version=2,
        )
        self.assertEqual(len(block), PARAM_TOTAL_LEN)
        self.assertEqual(block[0x4E - 0x20 : 0x62 - 0x20], b"\xFF" * 20)
        self.assertEqual(block[0x6E - 0x20 : 0x80 - 0x20], b"\xFF" * 18)
        self.assertEqual(block[0x92 - 0x20 : 0x9D - 0x20], b"\x00\x00\x00\x00TAD0121")

        parsed = parse_eeprom_bytes(block, base_addr=PARAM_START_ADDR)
        self.assertTrue(parsed.signature_ok)
        self.assertTrue(parsed.checksum_ok)
        self.assertEqual(parsed.checksum_calc, crc16_xmodem(block[:125]))
        self.assertEqual(parsed.optical_axis_x, -128)
        self.assertEqual(parsed.optical_axis_y, 127)
        self.assertEqual(parsed.production_date, "2024.01.04")
        self.assertEqual(parsed.serial_number, "TAD0121")
        self.assertAlmostEqual(parsed.fx, 333.01825, places=4)

        # Jhang model round-trip via JSON and OpenCV YAML
        jhang_blk = build_parameter_block_127(
            calibration_model=0, p1=0.0012, p2=-0.0034, serial_number="JHANG01"
        )
        jhang = parse_eeprom_bytes(jhang_blk, base_addr=0x20)
        with tempfile.TemporaryDirectory() as tmp:
            jpath = Path(tmp) / "p.json"
            ypath = Path(tmp) / "p.yaml"
            jpath.write_text(to_json(jhang), encoding="utf-8")
            ypath.write_text(to_opencv_yaml(jhang), encoding="utf-8")

            dj = load_params_from_json_or_yaml(str(jpath))
            dy = load_params_from_json_or_yaml(str(ypath))
            self.assertEqual(dj["calibration_model"], 0)
            self.assertAlmostEqual(dj["p1"], 0.0012, places=6)
            self.assertEqual(dy["calibration_model"], 0)
            self.assertAlmostEqual(dy["p1"], 0.0012, places=6)
            self.assertAlmostEqual(dy["p2"], -0.0034, places=6)
            self.assertEqual(dy["serial_number"], "JHANG01")


class TestPageAlignedWrite(unittest.TestCase):
    def _assert_no_page_crossing(self, chunks: list[tuple[int, int, bytes]], page_size: int) -> None:
        for _slave, addr, body in chunks:
            start_page = addr // page_size
            end_page = (addr + len(body) - 1) // page_size
            self.assertEqual(
                start_page,
                end_page,
                f"Write crossed page boundary: addr=0x{addr:02X}, len={len(body)}, page={page_size}",
            )

    def test_ft260_write_memory_page_aligned(self) -> None:
        fake = _FakeFT260HID()
        drv = FT260I2CDriver(hid_device=fake)
        payload = bytes(range(25))
        drv.write_memory(0xA0, 0x23, payload, addr_bytes=2, page_size=8, write_delay_ms=0)

        self._assert_no_page_crossing(fake.write_chunks, 8)
        self.assertEqual([(a, len(b)) for _, a, b in fake.write_chunks], [(0x23, 5), (0x28, 8), (0x30, 8), (0x38, 4)])
        self.assertEqual(bytes(fake.memory[0x23 : 0x23 + len(payload)]), payload)

    def test_ft4222_write_memory_page_aligned(self) -> None:
        fake = _FakeFT4222Dev()
        drv = FT4222I2CDriver(ft4222_module=_FakeFT4222Mod(), device=fake)
        payload = build_parameter_block_127()
        drv.write_memory(0xA0, 0x20, payload, addr_bytes=2, page_size=16, write_delay_ms=0)

        self._assert_no_page_crossing(fake.write_chunks, 16)
        self.assertEqual(bytes(fake.memory[0x20 : 0x20 + len(payload)]), payload)
        self.assertTrue(parse_eeprom_bytes(bytes(fake.memory), base_addr=0x00).checksum_ok)


class TestSerializerWPAndWorkflow(unittest.TestCase):
    def test_read_and_set_wp_status(self) -> None:
        drv = _FakeChainDriver(initial_wp=0x98)
        st = read_wp_status(drv)
        self.assertTrue(st.is_protected)
        self.assertTrue(st.gpio_in_high)

        st_off = set_write_protect(drv, protect_on=False, settle_ms=0)
        self.assertFalse(st_off.is_protected)
        self.assertEqual(drv.wp_reg, VAL_WP_OFF_LOW)

        st_on = set_write_protect(drv, protect_on=True, settle_ms=0)
        self.assertTrue(st_on.is_protected)
        self.assertEqual(drv.wp_reg, VAL_WP_ON_HIGH)

    def test_wp_verify_mismatch_raises(self) -> None:
        drv = _FakeChainDriver(initial_wp=VAL_WP_ON_HIGH, ignore_wp_write=True)
        with self.assertRaises(SerializerWPError):
            set_write_protect(drv, protect_on=False, verify=True, settle_ms=0)

    def test_write_eeprom_with_wp_full_sequence(self) -> None:
        drv = _FakeChainDriver(initial_wp=VAL_WP_ON_HIGH)
        payload = build_parameter_block_127(serial_number="WRTEST1")
        rb, final_wp = write_eeprom_with_wp(
            drv,
            eeprom_addr_8bit=0xA0,
            payload=payload,
            base_addr=0x20,
            page_size=8,
            write_delay_ms=0,
            control_wp=True,
            verify_readback=True,
        )
        self.assertEqual(rb, payload)
        self.assertIsNotNone(final_wp)
        self.assertTrue(final_wp.is_protected)
        self.assertEqual(
            drv.events,
            [
                ("write_wp", VAL_WP_OFF_LOW),
                ("read_wp", VAL_WP_OFF_LOW),
                ("write_eeprom", 0x20),
                ("write_wp", VAL_WP_ON_HIGH),
                ("read_wp", VAL_WP_ON_HIGH),
                ("read_eeprom", 0x20),
            ],
        )

    def test_write_failure_still_restores_wp_on(self) -> None:
        drv = _FakeChainDriver(initial_wp=VAL_WP_ON_HIGH, fail_write_on_call=True)
        payload = build_parameter_block_127()
        with self.assertRaises(RuntimeError):
            write_eeprom_with_wp(
                drv,
                eeprom_addr_8bit=0xA0,
                payload=payload,
                base_addr=0x20,
                page_size=8,
                write_delay_ms=0,
                control_wp=True,
                verify_readback=True,
            )
        # WP MUST be restored to 0x90 even when EEPROM write failed!
        self.assertEqual(drv.wp_reg, VAL_WP_ON_HIGH)
        self.assertIn(("write_wp", VAL_WP_ON_HIGH), drv.events)

    def test_readback_mismatch_raises(self) -> None:
        drv = _FakeChainDriver(initial_wp=VAL_WP_ON_HIGH, corrupt_readback=True)
        payload = build_parameter_block_127()
        with self.assertRaises(SerializerWPError) as ctx:
            write_eeprom_with_wp(
                drv,
                eeprom_addr_8bit=0xA0,
                payload=payload,
                base_addr=0x20,
                page_size=8,
                write_delay_ms=0,
                control_wp=True,
                verify_readback=True,
            )
        self.assertIn("Read-Back", str(ctx.exception))
        self.assertEqual(drv.wp_reg, VAL_WP_ON_HIGH)


class TestMainWindowRWSmoke(unittest.TestCase):
    def test_write_tab_and_load_from_read(self) -> None:
        os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
        from PyQt6.QtWidgets import QApplication
        from main_window import MainWindow

        app = QApplication.instance() or QApplication(sys.argv)
        win = MainWindow()
        self.assertEqual(win._tabs.count(), 4)

        win._load_sample_data()
        win._tabs.setCurrentIndex(3)
        win._load_read_into_form()

        payload = win._collect_write_payload_127()
        self.assertEqual(len(payload), 127)
        self.assertIn("CRC16-XMODEM: 0x", win._write_crc_lbl.text())

        parsed = parse_eeprom_bytes(payload, base_addr=0x20)
        self.assertTrue(parsed.checksum_ok)
        self.assertEqual(parsed.serial_number, "QEQ1234")

        win.close()
        app.processEvents()


if __name__ == "__main__":
    unittest.main()
