# Releasing

## Prepare and verify locally

1. Set the repository version in `CMakeLists.txt` and update `CHANGELOG.md`. The training tools read their version from `CMakeLists.txt`.

   - The middle number is for new capabilities in the engine or tools. The last is for a release without them: a bug fix, a new built-in net, or a speed-up that returns the same results, as in 0.17.1.
   - `poe2-train handoff --apply` already raised the last number when it installed a net ([nets.md](nets.md#the-built-in-net)), so two engines with different built-in nets never share a version. Prefer installing a net on a tagged release, so that the next release changes only the net.
   - The release section's heading names the version, the date, and the built-in net, as in `## 0.3.1 - 2026-11-17 · net run1/g001`. Since MCTS got a built-in net of its own in 0.17.0, the heading names it after minimax's: `## 0.17.0 - 2026-12-13 · net run2/g000 · mcts net mcts2/g000`.
   - When the release holds more than one gated change, play and record one comparison against the previous release ([evaluation.md](evaluation.md#release-comparison)) and quote it in the release section.
   - A section describes the difference from the previous release. Edit and merge its entries as work lands instead of appending dated ones, and drop an entry when what it describes is removed again. How things work belongs in `docs/`, results in `eval/results.csv` and `models/`, and experiment findings in [research-log.md](research-log.md).

2. Run the native Debug and Release checks, the exactness check, and build the packaged WebAssembly artifact:
   ```bash
   make release-verify
   ```

   The native build uses the host toolchain, and the isolated training-tool tests use its frozen uv environment. The exactness check (`make exact-stress`, about 80 seconds on the development machine) plays 1,500 games on one engine of the Release build, with a different time, depth, and number of lines for every position, and compares every result the search calls exact with a full play-out ([`tests/exact_stress.cpp`](../tests/exact_stress.cpp)); at the same time it plays them again with the engine searching on four threads. It finds what the fixed tests cannot reach, such as a search stopped by its clock inside the full search of its last depth, or a helper thread whose entries in the shared table look like a full search's while it reduces moves. The package build uses the Emscripten version pinned by `.emscripten-version` inside Docker, runs the WebAssembly smoke test, and exports:

   ```text
   build/dist/v<version>/poe2-engine-wasm-<version>.tgz
   build/dist/v<version>/SHA256SUMS
   ```

3. Inspect the staged changes, package contents, and checksum before committing:

   ```bash
   git diff --check
   tar --list --file build/dist/vx.y.z/poe2-engine-wasm-vx.y.z.tgz
   cd build/dist/vx.y.z && sha256sum --check SHA256SUMS
   ```

Docker is only the reproducible WebAssembly build environment. This process does not build or publish a runtime image. Native Release builds enable host CPU tuning and are therefore not distributed as portable binaries.

## Speed

A release that changes the search, the build options, or the browser package's engine file is timed against the previous release on a quiet machine, natively and in Chromium. Node runs the same JavaScript engine as Chromium and is not timed apart from it. Firefox, in a Mozilla build, and WebKit are timed at every fifth release, patch releases included, and after any change to the shared table operations of the search threads, whose atomic accesses cost those two browsers more than Chromium. 0.19.0 was timed in all of them, so the next such release is the fifth after it.

## Publish later

After the release-preparation commit is on `main` and CI passes, create an annotated `vx.y.z` tag at that commit. Push the tag, create a GitHub release from it using the matching `CHANGELOG.md` section, and attach the `.tgz` and `SHA256SUMS` files. Publish the package to npm only if npm distribution is intended.

Tag creation, pushing, GitHub release creation, and npm publication are deliberately separate from `make release-verify`.
