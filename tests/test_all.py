"""Unit tests for FT260 driver, intrinsic parameter parser, converters, and PyQt6 UI."""

from __future__ import annotations

import json
import os
import struct
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ft260_i2c import (  # noqa: E402
    FLAG_REPEATED_START_AND_STOP,
    FLAG_START,
    FLAG_START_AND_STOP,
    FT260Error,
    FT260I2CDriver,
    REPORT_I2C_READ_REQ,
    STATUS_CONTROLLER_IDLE,
    build_read_request_report,
    build_write_report,
    list_ft260_devices,
)
from ft4222_i2c import (  # noqa: E402
    FT4222Error,
    FT4222I2CDriver,
    list_ft4222_devices,
)
from intrinsic_parser import (  # noqa: E402
    PARAM_START_ADDR,
    PARAM_TOTAL_LEN,
    build_sample_eeprom_256,
    crc16_xmodem,
    load_bytes_from_file,
    parse_eeprom_bytes,
    to_csv,
    to_dict,
    to_json,
    to_opencv_yaml,
    to_text_report,
)


class _FakeHIDDevice:
    """Simulated FT260 HID device for testing AN_394 framing and multi-chunk reads."""

    def __init__(self, memory: bytes, addr_bytes: int = 2) -> None:
        self.memory = memory
        self.addr_bytes = addr_bytes
        self.feature_reports: list[list[int]] = []
        self.written_packets: list[list[int]] = []
        self.read_queue: list[list[int]] = []
        self.closed = False
        self.status_byte = STATUS_CONTROLLER_IDLE
        self.speed_khz = 100
        self._cur_ptr = 0

    def open_path(self, path: bytes | str) -> None:
        self.opened_path = path

    def set_nonblocking(self, flag: int) -> None:
        pass

    def close(self) -> None:
        self.closed = True

    def send_feature_report(self, data: list[int]) -> int:
        self.feature_reports.append(list(data))
        if len(data) >= 4 and data[0] == 0xA1 and data[1] == 0x22:
            self.speed_khz = data[2] | (data[3] << 8)
        return len(data)

    def get_feature_report(self, report_id: int, length: int) -> list[int]:
        if report_id == 0xC0:
            return [0xC0, self.status_byte, self.speed_khz & 0xFF, (self.speed_khz >> 8) & 0xFF] + [0] * 60
        return [report_id] + [0] * (length - 1)

    def write(self, data: list[int]) -> int:
        self.written_packets.append(list(data))
        report_id = data[0]
        if 0xD0 <= report_id <= 0xDE:
            count = data[3]
            payload = bytes(data[4 : 4 + count])
            if self.addr_bytes == 2 and len(payload) == 2:
                self._cur_ptr = (payload[0] << 8) | payload[1]
            elif self.addr_bytes == 1 and len(payload) == 1:
                self._cur_ptr = payload[0]
        elif report_id == REPORT_I2C_READ_REQ:
            req_len = data[3] | (data[4] << 8)
            chunk = self.memory[self._cur_ptr : self._cur_ptr + req_len]
            self._cur_ptr += len(chunk)
            # Split into smaller HID input packets (max 16B per report) to test reassembly
            pos = 0
            while pos < len(chunk):
                sub = chunk[pos : pos + 16]
                self.read_queue.append([0xD3, len(sub)] + list(sub))
                pos += len(sub)
        return len(data)

    def read(self, max_length: int, timeout_ms: int = 0) -> list[int]:
        if self.read_queue:
            return self.read_queue.pop(0)
        return []


class _FakeHIDModule:
    def __init__(self, fake_entries: list[dict], fake_dev: _FakeHIDDevice) -> None:
        self._entries = fake_entries
        self._dev = fake_dev

    def enumerate(self, vid: int, pid: int) -> list[dict]:
        return list(self._entries)

    def device(self) -> _FakeHIDDevice:
        return self._dev


class TestIntrinsicParser(unittest.TestCase):
    def test_crc16_xmodem_standard_vector(self) -> None:
        self.assertEqual(crc16_xmodem(b"123456789"), 0x31C3)

    def test_parse_sample_256_fisheye(self) -> None:
        raw = build_sample_eeprom_256(
            calibration_model=1,
            fx=385.125,
            fy=385.25,
            cx=640.5,
            cy=472.75,
            k1=-0.02345,
            k2=0.00123,
            k3=-0.00045,
            k4=0.00006,
            p1=0.0,
            p2=0.0,
            optical_axis_x=-128,
            optical_axis_y=127,
            view_axis_x=-5,
            view_axis_y=1,
            supplier_code="DK9C",
            part_number="99240CV010",
            production_date_bcd=b"\x20\x18\x03\x06",
            serial_number="QEQ1234",
            parameter_version=2,
        )
        self.assertEqual(len(raw), 256)
        parsed = parse_eeprom_bytes(raw, base_addr=0x00)

        self.assertTrue(parsed.signature_ok)
        self.assertEqual(parsed.signature, "PA")
        self.assertTrue(parsed.checksum_ok)
        self.assertEqual(parsed.checksum_stored, parsed.checksum_calc)
        self.assertEqual(parsed.parameter_version, 2)
        self.assertEqual(parsed.calibration_model, 1)
        self.assertEqual(parsed.calibration_model_name, "FishEye")
        self.assertAlmostEqual(parsed.fx, 385.125, places=5)
        self.assertAlmostEqual(parsed.fy, 385.25, places=5)
        self.assertAlmostEqual(parsed.cx, 640.5, places=5)
        self.assertAlmostEqual(parsed.cy, 472.75, places=5)
        self.assertAlmostEqual(parsed.k1, -0.02345, places=5)
        self.assertAlmostEqual(parsed.k2, 0.00123, places=5)
        self.assertAlmostEqual(parsed.k3, -0.00045, places=5)
        self.assertAlmostEqual(parsed.k4, 0.00006, places=6)
        self.assertEqual(parsed.optical_axis_x, -128)
        self.assertEqual(parsed.optical_axis_y, 127)
        self.assertEqual(parsed.view_axis_x, -5)
        self.assertEqual(parsed.view_axis_y, 1)
        self.assertEqual(parsed.supplier_code, "DK9C")
        self.assertEqual(parsed.part_number, "99240CV010")
        self.assertEqual(parsed.production_date, "2018.03.06")
        self.assertEqual(parsed.serial_number, "QEQ1234")
        self.assertEqual(len(parsed.fields), 25)
        self.assertEqual(parsed.warnings, [])

        # Verify leading zero padding for serial number (0x92..0x9C)
        self.assertEqual(raw[0x92:0x9D], b"\x00\x00\x00\x00QEQ1234")

    def test_corrupted_byte_fails_crc(self) -> None:
        raw = bytearray(build_sample_eeprom_256())
        raw[0x30] ^= 0x01  # Flip 1 bit in fx
        parsed = parse_eeprom_bytes(bytes(raw), base_addr=0x00)
        self.assertTrue(parsed.signature_ok)
        self.assertFalse(parsed.checksum_ok)
        self.assertNotEqual(parsed.checksum_stored, parsed.checksum_calc)
        self.assertTrue(any("CRC16-XMODEM" in w for w in parsed.warnings))

    def test_parse_base_addr_0x20_slice(self) -> None:
        full = build_sample_eeprom_256()
        slice_127 = full[PARAM_START_ADDR : PARAM_START_ADDR + PARAM_TOTAL_LEN]
        slice_128 = full[PARAM_START_ADDR : PARAM_START_ADDR + PARAM_TOTAL_LEN + 1]
        self.assertEqual(len(slice_127), 127)

        p127 = parse_eeprom_bytes(slice_127, base_addr=0x20)
        p128 = parse_eeprom_bytes(slice_128, base_addr=0x20)
        self.assertTrue(p127.checksum_ok)
        self.assertTrue(p128.checksum_ok)
        self.assertEqual(p127.serial_number, "QEQ1234")

    def test_exports_fisheye_vs_jhang(self) -> None:
        fish = parse_eeprom_bytes(build_sample_eeprom_256(calibration_model=1), base_addr=0x00)
        jhang = parse_eeprom_bytes(
            build_sample_eeprom_256(calibration_model=0, p1=0.001, p2=-0.002), base_addr=0x00
        )

        # FishEye OpenCV YAML: cols=4, distortion_model="fisheye"
        yaml_fish = to_opencv_yaml(fish)
        self.assertIn("%YAML:1.0", yaml_fish)
        self.assertIn('distortion_model: "fisheye"', yaml_fish)
        self.assertIn("cols: 4", yaml_fish)

        # Jhang OpenCV YAML: cols=5, distortion_model="plumb_bob", order [k1, k2, p1, p2, k3]
        yaml_jhang = to_opencv_yaml(jhang)
        self.assertIn('distortion_model: "plumb_bob"', yaml_jhang)
        self.assertIn("cols: 5", yaml_jhang)
        self.assertEqual(len(jhang.distortion_coeffs), 5)
        self.assertAlmostEqual(jhang.distortion_coeffs[2], 0.001, places=6)
        self.assertAlmostEqual(jhang.distortion_coeffs[3], -0.002, places=6)

        # JSON / CSV / Text report sanity
        parsed_json = json.loads(to_json(fish))
        self.assertEqual(parsed_json["manufacturing"]["supplier_code"], "DK9C")
        self.assertTrue(parsed_json["validation"]["checksum_ok"])
        self.assertEqual(len(parsed_json["intrinsic"]["camera_matrix"]), 3)
        self.assertIn("focal length (fx)", to_csv(fish))
        self.assertIn("Camera Intrinsic Parameter Report", to_text_report(jhang))
        self.assertEqual(to_dict(fish)["header"]["calibration_model"], 1)

    def test_load_bytes_from_bin_and_hex_files(self) -> None:
        raw = build_sample_eeprom_256()
        slice_128 = raw[0x20:0xA0]
        with tempfile.TemporaryDirectory() as tmp:
            bin_path = Path(tmp) / "dump.bin"
            bin_path.write_bytes(raw)
            loaded, base = load_bytes_from_file(str(bin_path))
            self.assertEqual(base, 0x00)
            self.assertEqual(loaded, raw)

            hex_path = Path(tmp) / "dump_0x20.hex"
            hex_path.write_text(" ".join(f"0x{b:02X}" for b in slice_128), encoding="utf-8")
            loaded_h, base_h = load_bytes_from_file(str(hex_path))
            self.assertEqual(base_h, 0x20)
            self.assertEqual(loaded_h, slice_128)


class TestFT260Driver(unittest.TestCase):
    def test_write_and_read_report_framing(self) -> None:
        # 1..4 bytes -> report 0xD0, length 8
        pkt2 = build_write_report(0x50, b"\x00\x20", flag=FLAG_START)
        self.assertEqual(len(pkt2), 8)
        self.assertEqual(pkt2[:6], [0xD0, 0x50, FLAG_START, 2, 0x00, 0x20])
        self.assertEqual(pkt2[6:], [0, 0])

        # 5 bytes -> report 0xD1, length 12
        pkt5 = build_write_report(0x50, b"\x01\x02\x03\x04\x05", flag=FLAG_START_AND_STOP)
        self.assertEqual(len(pkt5), 12)
        self.assertEqual(pkt5[0], 0xD1)
        self.assertEqual(pkt5[3], 5)

        # Read request report 0xC2
        req = build_read_request_report(0x50, 32, flag=FLAG_REPEATED_START_AND_STOP)
        self.assertEqual(req, [0xC2, 0x50, FLAG_REPEATED_START_AND_STOP, 32, 0])

    def test_list_devices_filters_interface_0(self) -> None:
        entries = [
            {
                "path": b"\\\\?\\hid#vid_0403&pid_6030&mi_00",
                "vendor_id": 0x0403,
                "product_id": 0x6030,
                "interface_number": 0,
                "product_string": "FT260 I2C",
            },
            {
                "path": b"\\\\?\\hid#vid_0403&pid_6030&mi_01",
                "vendor_id": 0x0403,
                "product_id": 0x6030,
                "interface_number": 1,
                "product_string": "FT260 UART",
            },
            {
                "path": b"\\\\?\\hid#vid_0403&pid_6030&mi_01#fallback",
                "vendor_id": 0x0403,
                "product_id": 0x6030,
                "interface_number": -1,
                "product_string": "FT260 UART Fallback",
            },
        ]
        devs = list_ft260_devices(hid_module=_FakeHIDModule(entries, _FakeHIDDevice(b"")))
        self.assertEqual(len(devs), 1)
        self.assertEqual(devs[0].interface_number, 0)

    def test_read_memory_16bit_repeated_start_multi_chunk(self) -> None:
        memory = build_sample_eeprom_256()
        fake_dev = _FakeHIDDevice(memory, addr_bytes=2)
        drv = FT260I2CDriver(hid_device=fake_dev)

        progress_calls: list[tuple[int, int]] = []
        data = drv.read_memory(
            slave_8bit=0xA0,
            mem_addr=0x20,
            length=128,
            addr_bytes=2,
            chunk_size=32,
            repeated_start=True,
            progress_cb=lambda d, t: progress_calls.append((d, t)),
        )
        self.assertEqual(data, memory[0x20:0xA0])
        self.assertEqual(progress_calls[-1], (128, 128))
        self.assertEqual(len(progress_calls), 4)

        # First write must shift 0xA0 -> 0x50 and send 16-bit BE address [0x00, 0x20]
        first_write = fake_dev.written_packets[0]
        self.assertEqual(first_write[:6], [0xD0, 0x50, FLAG_START, 2, 0x00, 0x20])
        first_read = fake_dev.written_packets[1]
        self.assertEqual(first_read, [0xC2, 0x50, FLAG_REPEATED_START_AND_STOP, 32, 0])

        # Verify parsed output matches
        parsed = parse_eeprom_bytes(data, base_addr=0x20)
        self.assertTrue(parsed.checksum_ok)

    def test_read_memory_8bit_stop_start(self) -> None:
        memory = build_sample_eeprom_256()
        fake_dev = _FakeHIDDevice(memory, addr_bytes=1)
        drv = FT260I2CDriver(hid_device=fake_dev)

        data = drv.read_memory(
            slave_8bit=0xA0,
            mem_addr=0x00,
            length=256,
            addr_bytes=1,
            chunk_size=32,
            repeated_start=False,
        )
        self.assertEqual(data, memory)
        first_write = fake_dev.written_packets[0]
        self.assertEqual(first_write[:5], [0xD0, 0x50, FLAG_START_AND_STOP, 1, 0x00])
        first_read = fake_dev.written_packets[1]
        self.assertEqual(first_read, [0xC2, 0x50, FLAG_START_AND_STOP, 32, 0])

    def test_open_resets_and_sets_clock(self) -> None:
        fake_dev = _FakeHIDDevice(b"\xFF" * 64)
        entries = [
            {
                "path": b"fake_path_0",
                "vendor_id": 0x0403,
                "product_id": 0x6030,
                "interface_number": 0,
                "product_string": "FT260",
                "serial_number": "TEST01",
            }
        ]
        drv = FT260I2CDriver(hid_module=_FakeHIDModule(entries, fake_dev))
        drv.open(clock_khz=400)
        self.assertTrue(drv.is_open)
        self.assertEqual(fake_dev.feature_reports[0], [0xA1, 0x20])
        self.assertEqual(fake_dev.feature_reports[1], [0xA1, 0x22, 0x90, 0x01])  # 400 kHz LE
        st = drv.get_i2c_status()
        self.assertEqual(st.speed_khz, 400)
        self.assertFalse(st.has_error)
        drv.close()
        self.assertTrue(fake_dev.closed)

    def test_write_nack_raises_error(self) -> None:
        fake_dev = _FakeHIDDevice(b"")
        fake_dev.status_byte = 0x06  # ERROR | SLAVE_ADDR_NACK
        drv = FT260I2CDriver(hid_device=fake_dev)
        with self.assertRaises(FT260Error) as ctx:
            drv.write(0x50, b"\x00\x20")
        self.assertIn("NACK", str(ctx.exception))


class _FakeFT4222Flag:
    START = 0x02
    REPEATED_START = 0x03
    STOP = 0x04
    START_AND_STOP = 0x06


class _FakeFT4222I2CMaster:
    Flag = _FakeFT4222Flag


class _FakeFT4222Device:
    def __init__(self, memory: bytes, addr_bytes: int = 2, ack_addrs: set[int] | None = None) -> None:
        self.memory = memory
        self.addr_bytes = addr_bytes
        self.ack_addrs = ack_addrs
        self.init_kbps: list[int] = []
        self.writes: list[tuple[int, int, bytes]] = []
        self.reads: list[tuple[int, int, int]] = []
        self.reset_count = 0
        self.closed = False
        self.status_byte = STATUS_CONTROLLER_IDLE
        self._cur_ptr = 0

    def i2cMaster_Init(self, kbps: int) -> None:
        self.init_kbps.append(kbps)

    def i2cMaster_Reset(self) -> None:
        self.reset_count += 1

    def i2cMaster_GetStatus(self) -> int:
        return self.status_byte

    def i2cMaster_WriteEx(self, addr: int, flag: int, data: bytes) -> int:
        payload = bytes(data)
        self.writes.append((addr, flag, payload))
        if self.ack_addrs is not None and addr not in self.ack_addrs:
            self.status_byte = 0x06  # ERROR | ADDRESS_NACK
            return 0
        if self.addr_bytes == 2 and len(payload) == 2:
            self._cur_ptr = (payload[0] << 8) | payload[1]
        elif self.addr_bytes == 1 and len(payload) == 1:
            self._cur_ptr = payload[0]
        return len(payload)

    def i2cMaster_ReadEx(self, addr: int, flag: int, length: int) -> bytes:
        self.reads.append((addr, flag, length))
        if self.ack_addrs is not None and addr not in self.ack_addrs:
            self.status_byte = 0x06  # ERROR | ADDRESS_NACK
            return b"\x00" * length
        self.status_byte = STATUS_CONTROLLER_IDLE
        chunk = self.memory[self._cur_ptr : self._cur_ptr + length]
        self._cur_ptr += len(chunk)
        return chunk

    def close(self) -> None:
        self.closed = True


class _FakeFT4222Module:
    I2CMaster = _FakeFT4222I2CMaster

    def __init__(self, details: list[dict], dev: _FakeFT4222Device) -> None:
        self._details = details
        self._dev = dev
        self.opened_loc: int | None = None

    def createDeviceInfoList(self) -> int:
        return len(self._details)

    def getDeviceInfoDetail(self, devnum: int, update: bool = False) -> dict:
        return self._details[devnum]

    def openByLocation(self, loc_id: int) -> _FakeFT4222Device:
        self.opened_loc = loc_id
        return self._dev


class TestFT4222Driver(unittest.TestCase):
    def test_list_devices_filters_interface_a(self) -> None:
        details = [
            {
                "index": 0,
                "id": 0x0403601C,
                "location": 0x0111,
                "serial": b"A1B2C3",
                "description": b"FT4222 A",
            },
            {
                "index": 1,
                "id": 0x0403601C,
                "location": 0x0112,
                "serial": b"A1B2C3B",
                "description": b"FT4222 B",
            },
            {
                "index": 2,
                "id": 0x04036001,
                "location": 0x0200,
                "serial": b"UART01",
                "description": b"FT232R USB UART",
            },
        ]
        devs = list_ft4222_devices(ft4222_module=_FakeFT4222Module(details, _FakeFT4222Device(b"")))
        self.assertEqual(len(devs), 1)
        self.assertEqual(devs[0].loc_id, 0x0111)
        self.assertEqual(devs[0].description, "FT4222 A")
        self.assertEqual(devs[0].serial_number, "A1B2C3")

    def test_open_initializes_and_closes(self) -> None:
        details = [
            {
                "index": 0,
                "id": 0x0403601C,
                "location": 0x0333,
                "serial": b"SN4222",
                "description": b"FT4222 A",
            }
        ]
        fake_dev = _FakeFT4222Device(b"\xFF" * 64)
        fake_mod = _FakeFT4222Module(details, fake_dev)
        drv = FT4222I2CDriver(ft4222_module=fake_mod)
        drv.open(loc_id=0x0333, clock_khz=400)
        self.assertTrue(drv.is_open)
        self.assertEqual(fake_mod.opened_loc, 0x0333)
        self.assertEqual(fake_dev.init_kbps, [400])
        self.assertEqual(drv.get_i2c_status().speed_khz, 400)
        drv.close()
        self.assertTrue(fake_dev.closed)

    def test_read_memory_16bit_repeated_start_and_8bit_stop_start(self) -> None:
        memory = build_sample_eeprom_256()

        # 16-bit Repeated Start
        dev16 = _FakeFT4222Device(memory, addr_bytes=2)
        drv16 = FT4222I2CDriver(ft4222_module=_FakeFT4222Module([], dev16), device=dev16)
        progress: list[tuple[int, int]] = []
        data16 = drv16.read_memory(
            slave_8bit=0xA0,
            mem_addr=0x20,
            length=128,
            addr_bytes=2,
            chunk_size=32,
            repeated_start=True,
            progress_cb=lambda d, t: progress.append((d, t)),
        )
        self.assertEqual(data16, memory[0x20:0xA0])
        self.assertEqual(progress[-1], (128, 128))
        self.assertEqual(dev16.writes[0], (0x50, FLAG_START, b"\x00\x20"))
        self.assertEqual(dev16.reads[0], (0x50, FLAG_REPEATED_START_AND_STOP, 32))
        self.assertTrue(parse_eeprom_bytes(data16, base_addr=0x20).checksum_ok)

        # 8-bit Stop + Start
        dev8 = _FakeFT4222Device(memory, addr_bytes=1)
        drv8 = FT4222I2CDriver(ft4222_module=_FakeFT4222Module([], dev8), device=dev8)
        data8 = drv8.read_memory(
            slave_8bit=0xA0,
            mem_addr=0x00,
            length=256,
            addr_bytes=1,
            chunk_size=32,
            repeated_start=False,
        )
        self.assertEqual(data8, memory)
        self.assertEqual(dev8.writes[0], (0x50, FLAG_START_AND_STOP, b"\x00"))
        self.assertEqual(dev8.reads[0], (0x50, FLAG_START_AND_STOP, 32))

    def test_nack_triggers_reset_and_error(self) -> None:
        dev = _FakeFT4222Device(b"\xFF" * 64, ack_addrs=set())
        drv = FT4222I2CDriver(ft4222_module=_FakeFT4222Module([], dev), device=dev)
        with self.assertRaises(FT4222Error) as ctx:
            drv.read_memory(slave_8bit=0xA0, mem_addr=0x00, length=16, repeated_start=True)
        self.assertIn("NACK", str(ctx.exception))
        self.assertGreaterEqual(dev.reset_count, 1)

    def test_scan_bus_detects_eeprom(self) -> None:
        dev = _FakeFT4222Device(b"\xAA" * 256, ack_addrs={0x50, 0x42})
        drv = FT4222I2CDriver(ft4222_module=_FakeFT4222Module([], dev), device=dev)
        found = drv.scan_bus()
        self.assertEqual(
            found,
            [
                (0x42, 0x84, "MAX96717F (Serializer)"),
                (0x50, 0xA0, "EEPROM (Camera Parameter)"),
            ],
        )


class TestMainWindowSmoke(unittest.TestCase):
    def test_window_sample_load_and_tabs(self) -> None:
        os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
        from PyQt6.QtWidgets import QApplication
        from main_window import MainWindow

        app = QApplication.instance() or QApplication(sys.argv)
        win = MainWindow()
        win._load_sample_data()

        self.assertIsNotNone(win._current_data)
        self.assertTrue(win._current_data.checksum_ok)
        self.assertEqual(win._param_table.rowCount(), 25)
        self.assertEqual(win._mem_table.rowCount(), 16)
        self.assertEqual(win._mem_table.columnCount(), 17)

        # Cycle through all tabs and export formats
        for tab_idx in range(win._tabs.count()):
            win._tabs.setCurrentIndex(tab_idx)
        for fmt_idx in range(win._export_format_combo.count()):
            win._export_format_combo.setCurrentIndex(fmt_idx)
            self.assertGreater(len(win._export_preview.toPlainText()), 20)

        win.close()
        app.processEvents()


if __name__ == "__main__":
    unittest.main()
