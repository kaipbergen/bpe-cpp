#include <cstdlib>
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
    test_empty_input();
    test_unicode_bytes_roundtrip();

    if (failures == 0) {
        std::cout << "all tests passed\n";
        return 0;
    }
    std::cerr << failures << " test(s) failed\n";
    return 1;
}
