# Contributing to Forge Ultimate

Thank you for contributing to Forge Ultimate!

## License & Developer Certificate of Origin (DCO)

Forge Ultimate is licensed under the **Apache License, Version 2.0** (inbound = outbound). By submitting a pull request, you agree that your contribution is licensed under the Apache License, Version 2.0 (Section 5 of `LICENSE`).

Please sign off your commits with the DCO (`git commit -s`):

```text
Signed-off-by: Your Name <you@example.com>
```

## Clean-Room IP & Licensing Policy (Strict)

To keep Forge Ultimate commercially safe for studios and indie developers alike:

1. **Zero Copyleft Code:** Do not introduce GPL, LGPL, AGPL, or SSPL dependencies. All dependencies must be MIT, Apache-2.0, BSD, Boost-1.0, Zlib, or Public Domain.
2. **Zero Non-Commercial Models or Datasets:** Never add or train on `CC-BY-NC`, `RMBG-1.4`, `RMBG-2.0`, `nvdiffrast`, or store assets marked *"AI use: No"*.
3. **Never Commit Proprietary SDK Headers or Third-Party Assets:** OptiX headers remain opt-in fetch-only (`FORGE_OPTIX=OFF` by default). Keep external evaluation datasets outside the repository.
4. **Zero Python at Runtime:** Runtime engine features in `core/`, `generation/`, `inspector/`, `topology/`, `rigging/`, `physics/`, and `export/` must be native C++20 (with Metal / CUDA acceleration where appropriate). Python is reserved strictly for offline `training/` and `benchmarks/`.

## Quality Gates Before Opening a PR

- Build cleanly with zero warnings on macOS (`AppleClang`) and/or Windows (`MSVC`) / Linux (`Clang`/`GCC`).
- Pass 100% of `ctest --output-on-failure` in your build directory.
- For geometry/rigging changes, never relax the 7-gate surface integrity guarantees (zero new holes, zero disconnected fragments, automatic rollback on degradation).
