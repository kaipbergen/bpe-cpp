# bpe-cpp

[![CI](https://github.com/kaipbergen/bpe-cpp/actions/workflows/ci.yml/badge.svg)](https://github.com/kaipbergen/bpe-cpp/actions/workflows/ci.yml)

A small, dependency-free C++ implementation of byte-level byte-pair encoding
(BPE) — the subword tokenization algorithm behind GPT-2/GPT-3/GPT-4 style
language models. Header-only library plus a CLI for training, encoding, and
decoding.

## Why

Tokenizers are usually used as a black box. This project implements the
algorithm from scratch in C++ to understand (and let others poke at) exactly
how text turns into the integer ids a language model actually sees — with no
Python, no ML framework, and no network access required.

The implementation follows the approach popularized by Andrej Karpathy's
[minbpe](https://github.com/karpathy/minbpe): operate directly on UTF-8
bytes (ids 0–255), and repeatedly merge the most frequent adjacent pair of
ids into a new id until the target vocabulary size is reached.

## Install / build

Requires CMake 3.14+ and a C++17 compiler. No external dependencies.

```sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j
```

This produces `build/bpe` (the CLI) and `build/bpe_tests` (the test suite).

## Usage

As a library (header-only, just add `include/` to your include path):

```cpp
#include "bpe/tokenizer.hpp"

bpe::Tokenizer tok;
tok.train(corpus_text, /*vocab_size=*/1000);

std::vector<int> ids = tok.encode("hello, tokenizer!");
std::string text = tok.decode(ids);  // == "hello, tokenizer!"

tok.save("model.bpe");  // later: tok.load("model.bpe");
```

As a CLI:

```sh
# Train a 500-token vocabulary on a text file
./build/bpe train --input data/sample.txt --vocab-size 500 --model model.bpe

# Encode text into token ids (space-separated integers)
./build/bpe encode --model model.bpe --input data/sample.txt --output ids.txt

# Decode token ids back into text
./build/bpe decode --model model.bpe --input ids.txt --output decoded.txt
```

`data/sample.txt` is an 8 KB public-domain excerpt from *Alice's Adventures
in Wonderland* (Project Gutenberg) included for quick experimentation —
point the CLI at any text file to train on your own corpus.

## Tests

```sh
cmake --build build -j
ctest --test-dir build --output-on-failure
```

Tests cover: untrained byte roundtrip, that training actually reduces token
count, model save/load producing identical encodings, empty input, and
multi-byte UTF-8 roundtrip correctness.

## Roadmap

See [DEVLOG.md](DEVLOG.md) for the running log and next steps. Planned:

- GPT-2 style regex pre-splitting (so merges never cross word/punctuation
  boundaries)
- Special tokens (e.g. `<|endoftext|>`)
- A JSON-based model format for interop with Python tooling
- Benchmarks comparing vocab size vs. compression ratio vs. encode speed
- Optional Python bindings (pybind11) for use alongside PyTorch/HF tooling
