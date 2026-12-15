.DEFAULT_GOAL := check

PRESET ?= debug
PROJECT_VERSION = $(shell awk '$$1 == "VERSION" { print $$2; exit }' CMakeLists.txt)
EMSCRIPTEN_VERSION = $(shell sed -n '1p' .emscripten-version)
DIST_DIR ?= build/dist/v$(PROJECT_VERSION)
GIT_COMMIT_COUNT = $(shell git rev-list --count HEAD)
GIT_COMMIT = $(shell git rev-parse --short=12 HEAD)
GIT_BUILD_ID = $(shell printf "%06d-%s" $(GIT_COMMIT_COUNT) $(GIT_COMMIT))
GIT_BUILD_DIR = build/by-commit/$(GIT_BUILD_ID)/$(PRESET)
NEW_ENGINE ?=
BASE_ENGINE ?=
NEW_ENGINE_ARGS ?=
BASE_ENGINE_ARGS ?=
BASE ?=
BOOK ?= eval/openings/holdout-v3.txt
KIND ?= gate
SMOKE_BOOK ?= eval/openings/development-v3.txt
OPENING_SEED ?=
GAMES ?= 2000
SMOKE_GAMES ?= 100
WORKERS ?= 1
TIMEOUT_MS ?= 1000
GO_MOVETIME_MS ?= 100
# The v3 books are balanced for 7 points, and the v2 books for 5.5 (docs/evaluation.md).
HANDICAP_HALF_POINTS ?= 14
SEQUENTIAL_NULL ?= 0
SEQUENTIAL_ALT ?= 20
SEQUENTIAL_ALPHA ?= 0.05
SEQUENTIAL_BETA ?= 0.05
EXACT_STRESS_GAMES ?= 1500
EXACT_STRESS_FIRST_EMPTIES ?= 16
TSAN_STRESS_GAMES ?= 10
EXACT_STRESS_THREADS ?= 1 4
TEST_JOBS ?= $(shell nproc 2>/dev/null || sysctl -n hw.ncpu 2>/dev/null || echo 4)

.PHONY: configure build test format format-check tidy tidy-fix fix check full-check exact-stress tsan-check ready clean debug release release-package release-verify training-test train-plan train-validate train-status train-run train-iteration train-comparison wasm-configure wasm-build wasm-test require-clean git-configure git-build git-test require-base require-eval-engines eval-gate eval-smoke

TRAIN_CONFIG ?= training/minimax/recipes/pilot.toml
TRAIN_ITERATION ?=

configure:
	cmake --preset $(PRESET)

build: configure
	cmake --build --preset $(PRESET)

test: build
	ctest --preset $(PRESET) --parallel $(TEST_JOBS)

format: configure
	cmake --build --preset $(PRESET) --target format

format-check: configure
	cmake --build --preset $(PRESET) --target format-check

tidy: build
	cmake --build --preset $(PRESET) --target tidy

tidy-fix: build
	cmake --build --preset $(PRESET) --target tidy-fix

fix:
	$(MAKE) tidy-fix PRESET=$(PRESET)
	$(MAKE) format PRESET=$(PRESET)

check:
	$(MAKE) test PRESET=$(PRESET)
	$(MAKE) format-check PRESET=$(PRESET)
	$(MAKE) tidy PRESET=$(PRESET)

full-check:
	$(MAKE) check PRESET=debug
	$(MAKE) check PRESET=release

# Once for each number of threads: a helper storing a reduced score unmarked fails only with threads.
exact-stress:
	$(MAKE) build PRESET=release
	pids=; for threads in $(EXACT_STRESS_THREADS); do \
	  build/release/tests/poe2_exact_stress $(EXACT_STRESS_GAMES) $(EXACT_STRESS_FIRST_EMPTIES) \
	    $$threads & pids="$$pids $$!"; \
	done; \
	status=0; for pid in $$pids; do wait $$pid || status=1; done; exit $$status

# The tests where threads share a table, built with ThreadSanitizer, which fails a run that races.
tsan-check:
	cmake --preset tsan
	cmake --build --preset tsan --target poe2_core_tests poe2_minimax_tests poe2_mcts_tests poe2_exact_stress
	build/tsan/tests/poe2_core_tests "[shared]"
	build/tsan/tests/poe2_minimax_tests "[threads]"
	build/tsan/tests/poe2_mcts_tests "[threads]"
	build/tsan/tests/poe2_exact_stress $(TSAN_STRESS_GAMES) $(EXACT_STRESS_FIRST_EMPTIES) 4

ready:
	$(MAKE) fix PRESET=debug
	$(MAKE) full-check

clean:
	cmake -E rm -rf build/debug build/release build/tsan build/wasm-release

debug:
	$(MAKE) check PRESET=debug

release:
	$(MAKE) check PRESET=release

release-package:
	docker buildx build \
	  --progress=plain \
	  --file docker/wasm-release.Dockerfile \
	  --build-arg EMSCRIPTEN_VERSION=$(EMSCRIPTEN_VERSION) \
	  --target release-artifacts \
	  --output type=local,dest=$(DIST_DIR) \
	  .
	cd $(DIST_DIR) && sha256sum --check SHA256SUMS

release-verify:
	$(MAKE) full-check
	$(MAKE) exact-stress
	$(MAKE) training-test
	$(MAKE) release-package

training-test:
	cd training/minimax && uv lock --check
	cd training/minimax && uv run --frozen python -m unittest discover -s tests -v

train-plan:
	cd training/minimax && uv run --frozen poe2-train plan --config $(abspath $(TRAIN_CONFIG))

train-validate:
	cd training/minimax && uv run --frozen poe2-train validate --config $(abspath $(TRAIN_CONFIG))

train-status:
	cd training/minimax && uv run --frozen poe2-train status --config $(abspath $(TRAIN_CONFIG))

train-run:
	cd training/minimax && uv run --frozen poe2-train run --config $(abspath $(TRAIN_CONFIG))

train-iteration:
	@test -n "$(TRAIN_ITERATION)" || \
	  (echo "TRAIN_ITERATION=<name> is required" >&2; exit 1)
	cd training/minimax && uv run --frozen poe2-train iteration --config $(abspath $(TRAIN_CONFIG)) $(TRAIN_ITERATION)

train-comparison:
	@test -n "$(TRAIN_COMPARISON)" || \
	  (echo "TRAIN_COMPARISON=<name> is required" >&2; exit 1)
	cd training/minimax && uv run --frozen poe2-train comparison --config $(abspath $(TRAIN_CONFIG)) $(TRAIN_COMPARISON)

wasm-configure:
	cmake --preset wasm-release

wasm-build: wasm-configure
	cmake --build --preset wasm-release

wasm-test: wasm-build
	ctest --preset wasm-release

require-clean:
	@test -z "$$(git status --porcelain)" || \
	  (echo "working tree is dirty; commit or stash changes before using git-build" >&2; \
	   git status --short >&2; \
	   exit 1)

require-base:
	@test -n "$(BASE)" || \
	  (echo "BASE=<build-id|build-dir|engine-binary> is required" >&2; \
	   exit 1)

require-eval-engines:
	@test -n "$(NEW_ENGINE)" || \
	  (echo "NEW_ENGINE=<engine-binary-name> is required" >&2; \
	   exit 1)
	@test -n "$(BASE_ENGINE)" || \
	  (echo "BASE_ENGINE=<engine-binary-name> is required" >&2; \
	   exit 1)

git-configure: require-clean
	cmake --preset $(PRESET) -B $(GIT_BUILD_DIR)

git-build: git-configure
	cmake --build $(GIT_BUILD_DIR)

git-test: git-build
	ctest --test-dir $(GIT_BUILD_DIR) --output-on-failure --parallel $(TEST_JOBS)

eval-gate: require-base require-eval-engines git-test
	$(GIT_BUILD_DIR)/runner/poe2_runner eval \
	  --new-build $(GIT_BUILD_DIR) \
	  --base $(BASE) \
	  --new-engine $(NEW_ENGINE) \
	  --base-engine $(BASE_ENGINE) \
	  $(if $(NEW_ENGINE_ARGS),--new-engine-args '$(NEW_ENGINE_ARGS)',) \
	  $(if $(BASE_ENGINE_ARGS),--base-engine-args '$(BASE_ENGINE_ARGS)',) \
	  --preset $(PRESET) \
	  --kind $(KIND) \
	  --opening-book $(BOOK) \
	  --shuffle-openings \
	  $(if $(OPENING_SEED),--opening-seed $(OPENING_SEED),) \
	  --games $(GAMES) \
	  --workers $(WORKERS) \
	  --timeout-ms $(TIMEOUT_MS) \
	  --go-movetime-ms $(GO_MOVETIME_MS) \
	  --handicap-half-points $(HANDICAP_HALF_POINTS) \
	  --sequential-stop \
	  --sequential-null $(SEQUENTIAL_NULL) \
	  --sequential-alt $(SEQUENTIAL_ALT) \
	  --sequential-alpha $(SEQUENTIAL_ALPHA) \
	  --sequential-beta $(SEQUENTIAL_BETA) \
	  --require-accept-alt

eval-smoke: require-base require-eval-engines git-test
	$(GIT_BUILD_DIR)/runner/poe2_runner eval \
	  --new-build $(GIT_BUILD_DIR) \
	  --base $(BASE) \
	  --new-engine $(NEW_ENGINE) \
	  --base-engine $(BASE_ENGINE) \
	  $(if $(NEW_ENGINE_ARGS),--new-engine-args '$(NEW_ENGINE_ARGS)',) \
	  $(if $(BASE_ENGINE_ARGS),--base-engine-args '$(BASE_ENGINE_ARGS)',) \
	  --preset $(PRESET) \
	  --kind smoke \
	  --opening-book $(SMOKE_BOOK) \
	  --shuffle-openings \
	  $(if $(OPENING_SEED),--opening-seed $(OPENING_SEED),) \
	  --games $(SMOKE_GAMES) \
	  --workers $(WORKERS) \
	  --timeout-ms $(TIMEOUT_MS) \
	  --go-movetime-ms $(GO_MOVETIME_MS) \
	  --handicap-half-points $(HANDICAP_HALF_POINTS)
