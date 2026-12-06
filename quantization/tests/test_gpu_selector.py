"""Check CUDA metadata lookup without requiring a GPU."""

import ctypes
import unittest
import uuid
from unittest.mock import Mock, patch

from n4la_ae import gpu_selector as selector

GPU = "GPU-36101f40-1f68-75be-e4d4-255f6a7c2cbc"


class Driver:
    """Only metadata API symbols exist; context calls would fail the test."""

    def __init__(self, identifier=GPU, count=1, status=0, legacy=False):
        self.cuInit = Mock(return_value=status)

        def set_count(pointer):
            pointer._obj.value = count
            return 0

        def set_device(pointer, ordinal):
            assert ordinal == 0
            pointer._obj.value = 0
            return 0

        def set_uuid(pointer, device):
            assert device == 0
            ctypes.memmove(pointer, uuid.UUID(identifier[4:]).bytes, 16)
            return 0

        self.cuDeviceGetCount = Mock(side_effect=set_count)
        self.cuDeviceGet = Mock(side_effect=set_device)
        setattr(
            self,
            "cuDeviceGetUuid" if legacy else "cuDeviceGetUuid_v2",
            Mock(side_effect=set_uuid),
        )


class SelectorTests(unittest.TestCase):
    def test_driver_metadata_errors_are_checked(self):
        for symbol in ("cuDeviceGetCount", "cuDeviceGet", "cuDeviceGetUuid_v2"):
            driver = Driver()
            setattr(driver, symbol, Mock(return_value=999))
            with (
                self.subTest(symbol=symbol),
                patch.object(selector.ctypes, "CDLL", return_value=driver),
            ):
                with self.assertRaisesRegex(selector.SelectorError, "status 999"):
                    selector.driver_uuid()

    def test_unavailable_driver_and_legacy_uuid_api(self):
        with patch.object(selector.ctypes, "CDLL", side_effect=OSError("absent")):
            with self.assertRaisesRegex(selector.SelectorError, "unavailable"):
                selector.driver_uuid()
        # Includes NUL bytes, proving the binary UUID is not treated as a C string.
        identifier = "GPU-00000000-0000-0000-0000-000000000001"
        with patch.object(
            selector.ctypes,
            "CDLL",
            return_value=Driver(identifier=identifier, legacy=True),
        ):
            self.assertEqual(selector.driver_uuid(), identifier)

    def test_multiple_visible_devices_rejected(self):
        with patch.object(selector.ctypes, "CDLL", return_value=Driver(count=2)):
            with self.assertRaisesRegex(selector.SelectorError, "exactly one GPU"):
                selector.driver_uuid()
