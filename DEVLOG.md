# Devlog

## 2026-12-17

- Fixed `Tokenizer::load` trusting model files blindly (the TODO item from
  2026-12-14): it now validates that each merge id is the next consecutive
  id after 256, and that both tokens in a pair reference an id already
  defined earlier in the file. A corrupt or hand-edited model (out-of-order
  ids, forward references, non-numeric garbage) now throws
  `std::runtime_error` with a specific message instead of silently building
  a garbage vocab.
- Added `test_load_rejects_corrupt_models` covering: non-consecutive merge
  id, forward/self reference, negative token id, trailing malformed line,
  bad header, and that a well-formed file still loads cleanly.
- Verified locally: fresh `cmake` configure + build + `ctest` all pass
  (6/6 cases in the single test binary).

### TODO (next sessions)

- [ ] GPT-2 style regex pre-splitting before BPE (currently merges can cross
  word boundaries, unlike real tokenizers) — add a `--no-split` flag to keep
  the current raw-byte mode for comparison.
- [ ] Special tokens support (e.g. reserve ids for `<|endoftext|>`) in both
  train/encode/decode and the save/load format.
- [ ] Benchmark: vocab size vs. compression ratio (bytes/token) vs. train
  time, on a few different corpora sizes; record results in README or a
  `benchmarks/` doc.
- [ ] Speed up `count_pairs`/`merge` — currently O(n) full rescans per merge
  step; a priority queue + incremental updates (as in minbpe's "fast"
  variant) would make large-corpus training much faster.
- [ ] Switch the model file format to something more interoperable (e.g.
  JSON) so a Python script could load the same vocab/merges.
- [ ] Consider pybind11 bindings once the C++ API stabilizes.

## 2026-12-14

- Added a GitHub Actions workflow (`.github/workflows/ci.yml`) that
  configures, builds, and runs `ctest` on every push/PR to `main`, on
  both `ubuntu-latest` and `macos-latest`. Closes the "add CI" item from
  the previous session's TODO list.
- Added a CI status badge to the README.
- Verified locally: fresh `cmake` configure + build + `ctest` all pass
  before committing (5/5 tests green).

### TODO (next sessions)

- [ ] GPT-2 style regex pre-splitting before BPE (currently merges can cross
  word boundaries, unlike real tokenizers) — add a `--no-split` flag to keep
  the current raw-byte mode for comparison.
- [ ] Special tokens support (e.g. reserve ids for `<|endoftext|>`) in both
  train/encode/decode and the save/load format.
- [ ] Benchmark: vocab size vs. compression ratio (bytes/token) vs. train
  time, on a few different corpora sizes; record results in README or a
  `benchmarks/` doc.
- [ ] Speed up `count_pairs`/`merge` — currently O(n) full rescans per merge
  step; a priority queue + incremental updates (as in minbpe's "fast"
  variant) would make large-corpus training much faster.
- [ ] Switch the model file format to something more interoperable (e.g.
  JSON) so a Python script could load the same vocab/merges.
- [ ] `Tokenizer::load` trusts the file blindly (no bounds/order checks on
  `a`/`b`/`id`) — a corrupt or hand-edited model file can silently produce
  garbage vocab entries instead of a clean error. Add validation.
- [ ] Consider pybind11 bindings once the C++ API stabilizes.

## 2026-12-12

First working version:

- `bpe::Tokenizer` (header-only, `include/bpe/tokenizer.hpp`): byte-level BPE
  `train` / `encode` / `decode` / `save` / `load`, no external dependencies.
- CLI (`src/main.cpp`): `bpe train|encode|decode` subcommands.
- Tests (`tests/test_tokenizer.cpp`): 5 cases, all passing via `ctest`.
- Fixed a signed/unsigned comparison bug during training: `best_count` was
  `int` initialized to `-1` and compared against a `size_t` pair count, so
  `-1` silently promoted to a huge unsigned value and no merge ever looked
  "better" than the initial one — training always learned 0 merges. Caught
  by the "training reduces token count" test.
- Verified end-to-end on `data/sample.txt` (8 KB Alice in Wonderland
  excerpt): 500-token vocab, encode/decode roundtrips byte-exact.

### TODO (next sessions)

- [ ] GPT-2 style regex pre-splitting before BPE (currently merges can cross
  word boundaries, unlike real tokenizers) — add a `--no-split` flag to keep
  the current raw-byte mode for comparison.
- [ ] Special tokens support (e.g. reserve ids for `<|endoftext|>`) in both
  train/encode/decode and the save/load format.
- [ ] Benchmark: vocab size vs. compression ratio (bytes/token) vs. train
  time, on a few different corpora sizes; record results in README or a
  `benchmarks/` doc.
- [ ] Speed up `count_pairs`/`merge` — currently O(n) full rescans per merge
  step; a priority queue + incremental updates (as in minbpe's "fast"
  variant) would make large-corpus training much faster.
- [ ] Switch the model file format to something more interoperable (e.g.
  JSON) so a Python script could load the same vocab/merges.
- [ ] Add a GitHub Actions workflow to build + run ctest on push.
- [ ] Consider pybind11 bindings once the C++ API stabilizes.
