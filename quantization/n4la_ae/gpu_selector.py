"""Verify the UUID exposed by a numeric CUDA selector before reasoning inference."""

import ctypes
import uuid


class SelectorError(RuntimeError):
    """The numeric selector could not be proven to name the leased device."""


def driver_uuid():
    """Return ordinal zero's UUID after checking that the new mask exposes one GPU."""
    try:
        driver = ctypes.CDLL("libcuda.so.1")
        init = driver.cuInit
        count = driver.cuDeviceGetCount
        get = driver.cuDeviceGet
        get_uuid = getattr(driver, "cuDeviceGetUuid_v2", None)
        if get_uuid is None:
            get_uuid = driver.cuDeviceGetUuid
        init.argtypes = [ctypes.c_uint]
        count.argtypes = [ctypes.POINTER(ctypes.c_int)]
        get.argtypes = [ctypes.POINTER(ctypes.c_int), ctypes.c_int]
        uuid_type = ctypes.c_ubyte * 16
        get_uuid.argtypes = [ctypes.POINTER(uuid_type), ctypes.c_int]
        for function in (init, count, get, get_uuid):
            function.restype = ctypes.c_int

        def check(code, operation):
            if code != 0:
                raise SelectorError(f"CUDA driver {operation} failed (status {code})")

        check(init(0), "cuInit")
        devices = ctypes.c_int()
        check(count(ctypes.byref(devices)), "cuDeviceGetCount")
        if devices.value != 1:
            raise SelectorError("Numeric CUDA selector must expose exactly one GPU")
        device = ctypes.c_int()
        check(get(ctypes.byref(device), 0), "cuDeviceGet")
        identifier = uuid_type()
        check(get_uuid(ctypes.byref(identifier), device.value), "cuDeviceGetUuid")
        return "GPU-" + str(uuid.UUID(bytes=bytes(identifier)))
    except (OSError, AttributeError) as exc:
        raise SelectorError("CUDA driver metadata API is unavailable") from exc
