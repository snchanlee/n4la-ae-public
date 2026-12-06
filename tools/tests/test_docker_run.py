"""Check the Docker argv without requiring a daemon or allocating a GPU."""

import json
import os
from pathlib import Path
import subprocess
import tempfile
import unittest

SCRIPT = Path(__file__).resolve().parents[2] / "docker-run.sh"
GPU = "GPU-11111111-1111-1111-1111-11111111111"


class DockerLauncherTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.home = Path(tmp.name)
        for name, code in {
            "docker": (
                "#!/usr/bin/env python3\nimport json, sys\n"
                "if sys.argv[1] == 'info': print('name=rootless')\n"
                "if sys.argv[1] == 'run': print(json.dumps(sys.argv[2:]))\n"
            ),
            "nvidia-smi": '#!/bin/sh\nprintf "%s%s\\n" "' + GPU + '" "${1#--id=}"\n',
        }.items():
            path = self.home / name
            path.write_text(code)
            path.chmod(0o755)
        self.env = {
            "PATH": str(self.home) + ":" + os.environ["PATH"],
            "HOME": str(self.home),
            "N4LA_RESULTS": str(self.home / "results with spaces"),
        }

    def launch(self, *args, check=True):
        return subprocess.run(
            [SCRIPT, *args], env=self.env, capture_output=True, text=True, check=check
        )

    def test_cpu_review_offline(self):
        argv = json.loads(self.launch("--review").stdout)
        self.assertEqual(argv[-3:], ["n4la-ae:hpca2027", "./run.sh", "--review"])
        self.assertEqual(argv[argv.index("--network") + 1], "none")
        self.assertIn(self.env["N4LA_RESULTS"] + ":/artifact/results", argv)
        self.assertNotIn("--gpus", argv)

    def test_shared_allocation_and_existing_lease(self):
        argv = json.loads(self.launch("--gpus", "0").stdout)
        self.assertFalse(any(":/leases" in option for option in argv))
        self.env["N4LA_PAPER_LEASE_DIR"] = str(self.home)
        argv = json.loads(self.launch("--gpus", "1,3", "--check").stdout)
        self.assertEqual(argv[argv.index("--gpus") + 1], f'"device={GPU}1,{GPU}3"')
        self.assertIn(str(self.home) + ":/leases", argv)
        self.assertNotIn("--network", argv)

    def test_dedicated_lease_and_backend_replay(self):
        argv = json.loads(
            self.launch(
                "--gpus", "2", "--exclusive", "--", "python3", "job.py", "--resume"
            ).stdout
        )
        self.assertEqual(argv[-3:], ["python3", "job.py", "--resume"])
        locks = self.home / ".local/state/n4la/gpu-leases"
        self.assertTrue(locks.is_dir())
        self.assertIn(str(locks) + ":/leases", argv)
