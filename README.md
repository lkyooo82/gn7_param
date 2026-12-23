# GN7 Camera Intrinsic Parameter Reader & Writer (FT260 / FT4222 I2C)

FTDI **FT260** / **FT4222H** USB-to-I2C 브리지를 통해 MCNEX GN7 카메라 EEPROM(`0xA0`, 7-bit `0x50`)의 인트린직 파라미터(`0x20`~`0x9E`, 127B)를 읽고 변환하거나, 값을 편집해 다시 Write 하는 PyQt6 데스크톱 유틸리티입니다.

## 폴더 구성

- **루트 (`.`): Read 전용 버전** (`GN7_Intrinsic_Reader.exe`)
  - `main.py` / `main_window.py`: 라이트 테마 PyQt6 UI (변환 테이블, 16×16 메모리 맵, OpenCV YAML / JSON / CSV / TXT 출력)
  - `ft260_i2c.py`: FT260 AN_394 규격 HID-over-I2C 드라이버 (`hidapi` 직접 사용)
  - `ft4222_i2c.py`: FT4222H I2C Master 드라이버 (`ft4222` / `LibFT4222`)
  - `intrinsic_parser.py`: 25개 필드 파서, CRC16-CCITT(XMODEM) 검증, 샘플 생성기 및 포맷 변환기
  - `tests/test_all.py`: 단위 테스트 및 UI 스모크 테스트
  - `build_exe.bat`: 단일 실행파일(`dist/GN7_Intrinsic_Reader.exe`) 빌드 스크립트

- **`eeprom_rw/`: Read / Write + Serializer WP 제어 버전** (`GN7_Intrinsic_RW.exe`)
  - 루트 Read 기능 전체 포함 + **`EEPROM Write (값 편집 & 쓰기)`** 탭 추가
  - `serializer_wp.py`: `MAX96717F` (`0x84`) `MFP8` (`Reg 0x02D6`) Write Protect 제어(`0x80` 해제 ↔ `0x90` 보호) 및 안전한 Write 시퀀스(WP 해제 → 페이지 정렬 Write → `finally` 보호 복원 → Read-Back 1:1 검증)
  - `eeprom_rw/tests/test_all.py`: 인코더, 페이지 경계 정렬 Write, WP 워크플로우 단위 테스트
  - `eeprom_rw/build_exe.bat`: 단일 실행파일(`eeprom_rw/dist/GN7_Intrinsic_RW.exe`) 빌드 스크립트

## 설치 및 실행

```powershell
pip install -r requirements.txt

# Read 전용 실행
python main.py

# Read / Write 실행
python eeprom_rw\main.py
```

## 테스트

```powershell
# Read 전용 테스트
python -m unittest discover -s tests -v

# Read / Write 테스트
python -m unittest discover -s eeprom_rw\tests -v
```

## 실행파일(.exe) 빌드

```powershell
# Read 전용 -> dist\GN7_Intrinsic_Reader.exe
.\build_exe.bat

# Read / Write -> eeprom_rw\dist\GN7_Intrinsic_RW.exe
.\eeprom_rw\build_exe.bat
```
