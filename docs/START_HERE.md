# N4LA · HPCA 2027 artifact

Download the files for your review from this paper's AE entry. Keep the ZIP,
image archive and checksum file in the same download directory if you use Docker.

| File | Use |
|---|---|
| `N4LA_Paper_and_Artifact_Appendix.pdf` | Review manuscript with the two-page IEEE appendix |
| `N4LA_HPCA2027_AE.zip` | Source, README, experiment runners and bundled reference inputs |
| `n4la-ae-hpca2027.tar.zst` | Optional Linux x86-64 image with the CUDA 13 Quick environment |
| `SHA256SUMS.txt` and `REVISION.txt` | Download integrity and the exact source revision |
| `verification/` | Validation records for the release and prior measurements |

## Start with the CPU figures

On Linux with Python 3.10+, run from the download directory:

```sh
sha256sum -c --ignore-missing SHA256SUMS.txt
unzip N4LA_HPCA2027_AE.zip
cd n4la-ae
sha256sum -c --quiet MANIFEST.sha256
./run.sh --check
./run.sh --review
```

For a source-only download, start with `unzip` and verify the ZIP contents
with `MANIFEST.sha256`. The CPU run needs no network or GPU and checks
12 Figure 8 values and 13 Figure 10 values. Read `run.json` and the two
figure check reports in the printed run directory.

## Add a GPU check

Open the experiment guide in the extracted `README.md` to choose an
experiment and locate its result. Start with **Quick** for one PPL window
per corpus. Then select **Custom → Table I → Qwen3-8B** and both methods
to verify SPR checkpoint generation and evaluation together.

To use the provided image, run from the extracted `n4la-ae/` directory:

```sh
zstd -dc ../n4la-ae-hpca2027.tar.zst | docker load
./docker-run.sh --review
./docker-run.sh --gpus 0
```

GPU execution requires an assigned device, a compatible driver, and NVIDIA Container Toolkit. For native Qwen3-8B quality on RTX 3090 or RTX 4090 with R535,
export `N4LA_PAPER_QUALITY_CUDA=cu126` before setup and running. Table III
requires approved Hugging Face access to GPQA.
