#pragma once

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <fstream>
#include <map>
#include <sstream>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

namespace bpe {

// A pair of adjacent token ids, used as a key while counting merge
// candidates during training/encoding.
struct Pair {
    int first;
    int second;

    bool operator==(const Pair& other) const {
        return first == other.first && second == other.second;
    }
    bool operator<(const Pair& other) const {
        if (first != other.first) return first < other.first;
        return second < other.second;
    }
};

// Byte-level BPE tokenizer, modeled after the algorithm used by GPT-2 /
// minbpe, minus the regex pre-splitting step (see README roadmap).
//
// Token ids [0, 256) are reserved for raw bytes. Training learns additional
// ids by repeatedly merging the most frequent adjacent pair into a new id.
class Tokenizer {
public:
    Tokenizer() {
        for (int i = 0; i < 256; ++i) {
            vocab_[i] = std::string(1, static_cast<char>(i));
        }
    }

    // Learns `vocab_size - 256` merges from `text`. `vocab_size` must be
    // >= 256. Stops early if no more pairs can be merged.
    void train(const std::string& text, int vocab_size, bool verbose = false) {
        if (vocab_size < 256) {
            throw std::invalid_argument("vocab_size must be >= 256");
        }
        std::vector<int> ids(text.begin(), text.end());
        normalize_bytes(ids);

        const int num_merges = vocab_size - 256;
        merges_.clear();
        for (int i = 0; i < 256; ++i) vocab_[i] = std::string(1, static_cast<char>(i));

        for (int i = 0; i < num_merges; ++i) {
            auto stats = count_pairs(ids);
            if (stats.empty()) break;

            Pair best{};
            size_t best_count = 0;
            for (const auto& [pair, count] : stats) {
                if (count > best_count) {
                    best_count = count;
                    best = pair;
                }
            }
            if (best_count < 2) break;  // merging a pair that occurs once helps nobody

            int new_id = 256 + i;
            ids = merge(ids, best, new_id);
            merges_[best] = new_id;
            vocab_[new_id] = vocab_[best.first] + vocab_[best.second];

            if (verbose) {
                std::fprintf(stderr, "merge %d/%d: (%d, %d) -> %d (%zu occurrences)\n",
                             i + 1, num_merges, best.first, best.second, new_id, stats.at(best));
            }
        }
    }

    // Encodes `text` into a sequence of token ids using the learned merges.
    std::vector<int> encode(const std::string& text) const {
        std::vector<int> ids(text.begin(), text.end());
        normalize_bytes(ids);

        while (ids.size() >= 2) {
            auto stats = count_pairs(ids);

            Pair best{};
            int best_rank = -1;
            bool found = false;
            for (const auto& [pair, _] : stats) {
                auto it = merges_.find(pair);
                if (it == merges_.end()) continue;
                int rank = it->second;
                if (!found || rank < best_rank) {
                    found = true;
                    best_rank = rank;
                    best = pair;
                }
            }
            if (!found) break;
            ids = merge(ids, best, best_rank);
        }
        return ids;
    }

    // Reconstructs the original text (as UTF-8 bytes) from token ids.
    std::string decode(const std::vector<int>& ids) const {
        std::string out;
        for (int id : ids) {
            auto it = vocab_.find(id);
            if (it == vocab_.end()) {
                throw std::out_of_range("unknown token id: " + std::to_string(id));
            }
            out += it->second;
        }
        return out;
    }

    // Serializes merges to a simple text format: one `first second` pair
    // per line, in learned order. The vocab is rebuilt from this on load.
    void save(const std::string& path) const {
        std::ofstream out(path);
        if (!out) throw std::runtime_error("could not open file for writing: " + path);

        std::vector<std::pair<Pair, int>> ordered(merges_.begin(), merges_.end());
        std::sort(ordered.begin(), ordered.end(),
                  [](const auto& a, const auto& b) { return a.second < b.second; });

        out << "bpe v1\n";
        for (const auto& [pair, id] : ordered) {
            out << pair.first << ' ' << pair.second << ' ' << id << '\n';
        }
    }

    // Loads a model previously written by save(). Throws std::runtime_error
    // on anything that doesn't look like a clean "bpe v1" merge list: a
    // malformed line, a merge id that isn't the next consecutive id after
    // 256, or a pair that references a token id not yet defined. Without
    // these checks a corrupt or hand-edited file would silently produce a
    // garbage vocab instead of a clear error.
    void load(const std::string& path) {
        std::ifstream in(path);
        if (!in) throw std::runtime_error("could not open file for reading: " + path);

        std::string header;
        std::getline(in, header);
        if (header != "bpe v1") {
            throw std::runtime_error("unrecognized model file header: " + header);
        }

        merges_.clear();
        for (int i = 0; i < 256; ++i) vocab_[i] = std::string(1, static_cast<char>(i));

        int a, b, id;
        int expected_id = 256;
        while (in >> a >> b >> id) {
            if (id != expected_id) {
                throw std::runtime_error(
                    "corrupt model file: expected merge id " + std::to_string(expected_id) +
                    " but got " + std::to_string(id));
            }
            if (a < 0 || a >= id || b < 0 || b >= id) {
                throw std::runtime_error(
                    "corrupt model file: merge (" + std::to_string(a) + ", " + std::to_string(b) +
                    ") references a token id not yet defined at id " + std::to_string(id));
            }
            Pair p{a, b};
            merges_[p] = id;
            vocab_[id] = vocab_[a] + vocab_[b];
            ++expected_id;
        }
        if (in.fail() && !in.eof()) {
            throw std::runtime_error("corrupt model file: malformed merge line, expected 'a b id'");
        }
    }

    size_t vocab_size() const { return vocab_.size(); }
    size_t num_merges() const { return merges_.size(); }

private:
    static void normalize_bytes(std::vector<int>& ids) {
        for (int& id : ids) id &= 0xFF;
    }

    static std::map<Pair, size_t> count_pairs(const std::vector<int>& ids) {
        std::map<Pair, size_t> stats;
        for (size_t i = 0; i + 1 < ids.size(); ++i) {
            stats[Pair{ids[i], ids[i + 1]}]++;
        }
        return stats;
    }

    static std::vector<int> merge(const std::vector<int>& ids, Pair pair, int new_id) {
        std::vector<int> out;
        out.reserve(ids.size());
        size_t i = 0;
        while (i < ids.size()) {
            if (i + 1 < ids.size() && ids[i] == pair.first && ids[i + 1] == pair.second) {
                out.push_back(new_id);
                i += 2;
            } else {
                out.push_back(ids[i]);
                i += 1;
            }
        }
        return out;
    }

    std::map<Pair, int> merges_;
    std::unordered_map<int, std::string> vocab_;
};

}  // namespace bpe
