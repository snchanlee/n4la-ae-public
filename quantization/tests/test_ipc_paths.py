"""CPU-only checks for vLLM's short Unix-domain socket paths."""

import os
import socket
import stat
import tempfile
import unittest
import uuid
from pathlib import Path

from n4la_ae.ipc_paths import short_ipc_directory


class ShortIPCPathTests(unittest.TestCase):
    def test_socket_binds_under_long_work_path_and_directory_is_private(self):
        with (
            tempfile.TemporaryDirectory(prefix="i-", dir="/tmp") as short_base,
            tempfile.TemporaryDirectory(
                prefix="a-deliberately-long-work-directory-for-the-full-n4la-reasoning-experiment-",
                dir="/tmp",
            ) as work,
        ):
            ipc = short_ipc_directory(work, base=short_base)
            self.assertEqual(stat.S_IMODE(ipc.stat().st_mode), 0o700)
            self.assertEqual(ipc.stat().st_uid, os.getuid())
            endpoint = ipc / str(uuid.uuid4())
            self.assertLessEqual(len(os.fsencode(endpoint)), 100)
            self.assertGreater(
                len(os.fsencode(Path(work) / "scratch" / endpoint.name)), 107
            )
            with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as listener:
                listener.bind(str(endpoint))
                self.assertTrue(endpoint.exists())

    def test_work_path_maps_deterministically_to_distinct_directories(self):
        with tempfile.TemporaryDirectory(prefix="i-", dir="/tmp") as base:
            first = short_ipc_directory("/work/one", base=base)
            self.assertEqual(first, short_ipc_directory("/work/one", base=base))
            self.assertNotEqual(first, short_ipc_directory("/work/two", base=base))

    def test_symlink_is_rejected_without_changing_target(self):
        with tempfile.TemporaryDirectory(prefix="i-", dir="/tmp") as base:
            work = "/work/symlink"
            expected = short_ipc_directory_name(work)
            target = Path(base) / "target"
            target.mkdir(mode=0o700)
            (Path(base) / expected).symlink_to(target, target_is_directory=True)
            with self.assertRaisesRegex(ValueError, "symlink"):
                short_ipc_directory(work, base=base)
            self.assertEqual(stat.S_IMODE(target.stat().st_mode), 0o700)

    def test_group_or_world_accessible_directory_is_rejected(self):
        with tempfile.TemporaryDirectory(prefix="i-", dir="/tmp") as base:
            path = Path(base) / short_ipc_directory_name("/work/open")
            path.mkdir(mode=0o755)
            path.chmod(0o755)
            with self.assertRaisesRegex(ValueError, "permissions"):
                short_ipc_directory("/work/open", base=base)

    def test_owner_nonwritable_directory_is_rejected(self):
        with tempfile.TemporaryDirectory(prefix="i-", dir="/tmp") as base:
            path = Path(base) / short_ipc_directory_name("/work/readonly")
            path.mkdir(mode=0o500)
            path.chmod(0o500)
            with self.assertRaisesRegex(ValueError, "not writable"):
                short_ipc_directory("/work/readonly", base=base)


def short_ipc_directory_name(work):
    """Mirror the public naming contract to construct hostile preexisting paths."""
    import hashlib

    digest = hashlib.sha256(os.fsencode(str(Path(work).resolve()))).hexdigest()[:12]
    return f"n4la-ipc-{os.getuid()}-{digest}"


if __name__ == "__main__":
    unittest.main()
