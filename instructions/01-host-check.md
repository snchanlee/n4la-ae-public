# 1. Unpack and check the host

Download the ZIP from the review entry and open a terminal in its directory.

```sh
unzip N4LA_HPCA2027_AE.zip
cd n4la-ae
sha256sum -c --quiet MANIFEST.sha256
./run.sh --check
```

`sha256sum` is silent on success. The host check reports the CPU, RAM, disk
and available GPUs. **Ready** indicates an offline CPU workflow; **Prepare**
indicates a missing prerequisite. GPU workflows require Python 3.11 with
`venv`, `ensurepip` and `sqlite3`. CPU checks need Python 3.10 or newer.

![Actual host-check terminal](screenshots/real-check.png)

See [environment setup](../docs/SETUP.md) for driver, CUDA and GPU allocation
requirements. Continue with [the CPU checks](02-cpu-reproduction.md).
