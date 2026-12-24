# Contributing

Please open an issue before starting a large change so we can discuss the approach.

Use Python 3.12.3 or later in the 3.12 series. The [README build recipes](README.md#build-a-component)
cover each component. To run the same checks as CI, use a fresh virtual environment
and run these commands from the repository root with [tools/ci.sh](tools/ci.sh).

```sh
python -m pip install --require-hashes --no-deps -r .github/requirements-ci.txt
tools/ci.sh build
tools/ci.sh digests
tools/ci.sh test
```

Changing the contents of a published release changes its digest and requires
a new version.

Contributions are licensed under [Apache-2.0](LICENSE).
