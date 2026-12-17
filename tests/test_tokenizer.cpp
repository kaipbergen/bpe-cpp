#include <cstdlib>
#include <fstream>
#include <iostream>
#include <string>

#include "bpe/tokenizer.hpp"

namespace {

int failures = 0;

void check(bool condition, const std::string& message) {
    if (!condition) {
        std::cerr << "FAIL: " << message << "\n";
        ++failures;
    }
}

void test_roundtrip_untrained() {
    bpe::Tokenizer tok;  // base byte vocab only, no training
    std::string text = "Hello, world! 123";
    auto ids = tok.encode(text);
    check(ids.size() == text.size(), "untrained encode should be one id per byte");
    check(tok.decode(ids) == text, "untrained roundtrip should reproduce the text");
}

void test_training_reduces_token_count() {
    bpe::Tokenizer tok;
    std::string text;
    for (int i = 0; i < 200; ++i) text += "the quick brown fox jumps over the lazy dog. ";

    auto before = tok.encode(text);
    tok.train(text, 256 + 64);
    auto after = tok.encode(text);

    check(after.size() < before.size(), "trained encoding should use fewer tokens than raw bytes");
    check(tok.decode(after) == text, "trained roundtrip should reproduce the text exactly");
    check(tok.num_merges() <= 64, "should not learn more merges than requested");
}

void test_save_and_load() {
    bpe::Tokenizer tok;
    std::string text = "ababababababab cdcdcdcdcdcdcd";
    tok.train(text, 256 + 8);

    std::string path = "test_model.tmp";
    tok.save(path);

    bpe::Tokenizer loaded;
    loaded.load(path);
    std::remove(path.c_str());

    check(loaded.num_merges() == tok.num_merges(), "loaded model should have the same merge count");

    auto ids_original = tok.encode(text);
    auto ids_loaded = loaded.encode(text);
    check(ids_original == ids_loaded, "loaded model should encode identically to the original");
    check(loaded.decode(ids_loaded) == text, "loaded model should decode correctly");
}

void test_empty_input() {
    bpe::Tokenizer tok;
    auto ids = tok.encode("");
    check(ids.empty(), "encoding empty text should produce no tokens");
    check(tok.decode(ids).empty(), "decoding no tokens should produce empty text");
}

void write_file(const std::string& path, const std::string& contents) {
    std::ofstream out(path);
    out << contents;
}

bool load_throws(const std::string& contents) {
    std::string path = "test_corrupt_model.tmp";
    write_file(path, contents);
    bool threw = false;
    try {
        bpe::Tokenizer tok;
        tok.load(path);
    } catch (const std::runtime_error&) {
        threw = true;
    }
    std::remove(path.c_str());
    return threw;
}

void test_load_rejects_corrupt_models() {
    check(load_throws("bpe v1\n256 257 300\n"),
          "load should reject a merge id that isn't the next consecutive id");
    check(load_throws("bpe v1\n300 1 256\n"),
          "load should reject a pair referencing a token id not yet defined (>= id)");
    check(load_throws("bpe v1\n1 -1 256\n"),
          "load should reject a negative token id in a pair");
    check(load_throws("bpe v1\n1 2 256\nbogus garbage here\n"),
          "load should reject a malformed merge line");
    check(load_throws("not a bpe model\n"), "load should reject an unrecognized header");

    // A well-formed single-merge file should still load without throwing.
    bool threw = false;
    std::string path = "test_valid_model.tmp";
    write_file(path, "bpe v1\n1 2 256\n");
    try {
        bpe::Tokenizer tok;
        tok.load(path);
        check(tok.num_merges() == 1, "a valid single-merge file should load its one merge");
    } catch (const std::runtime_error&) {
        threw = true;
    }
    std::remove(path.c_str());
    check(!threw, "load should accept a well-formed model file");
}

void test_unicode_bytes_roundtrip() {
    bpe::Tokenizer tok;
    std::string text = "héllo wörld 日本語";  // multi-byte UTF-8 sequences
    tok.train(text, 256 + 10);
    auto ids = tok.encode(text);
    check(tok.decode(ids) == text, "UTF-8 text should roundtrip byte-exactly after training");
}

}  // namespace

int main() {
    test_roundtrip_untrained();
    test_training_reduces_token_count();
    test_save_and_load();
    test_load_rejects_corrupt_models();
    test_empty_input();
    test_unicode_bytes_roundtrip();

    if (failures == 0) {
        std::cout << "all tests passed\n";
        return 0;
    }
    std::cerr << failures << " test(s) failed\n";
    return 1;
}
