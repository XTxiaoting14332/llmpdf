# Distribution artifacts

Large generated artifacts are published as GitHub Release assets instead of being tracked in Git history.

Expected local files after running the download script:

```text
dist/llmpdf.pdf
dist/tinygpt27_final.tgq
```

Download and verify them with:

```bash
./scripts/download_artifacts.sh
```

The script downloads release tag `v0.1.1` by default. Override it with `RELEASE_TAG` when testing a different release:

```bash
RELEASE_TAG=v0.1.1 ./scripts/download_artifacts.sh
```
