#include <fstream>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>

#include "bpe/tokenizer.hpp"

namespace {

std::string read_file(const std::string& path) {
    std::ifstream in(path, std::ios::binary);
    if (!in) throw std::runtime_error("could not open file: " + path);
    std::ostringstream ss;
    ss << in.rdbuf();
    return ss.str();
}

void print_usage() {
    std::cerr <<
        "usage:\n"
        "  bpe train  --input <text file> --vocab-size <N> --model <out.model> [--verbose]\n"
        "  bpe encode --model <model file> --input <text file> [--output <ids file>]\n"
        "  bpe decode --model <model file> --input <ids file>  [--output <text file>]\n";
}

std::string get_flag(const std::vector<std::string>& args, const std::string& name) {
    for (size_t i = 0; i < args.size(); ++i) {
        if (args[i] == name && i + 1 < args.size()) return args[i + 1];
    }
    return "";
}

bool has_flag(const std::vector<std::string>& args, const std::string& name) {
    for (const auto& a : args) if (a == name) return true;
    return false;
}

int cmd_train(const std::vector<std::string>& args) {
    std::string input = get_flag(args, "--input");
    std::string model = get_flag(args, "--model");
    std::string vocab_size_str = get_flag(args, "--vocab-size");
    if (input.empty() || model.empty() || vocab_size_str.empty()) {
        print_usage();
        return 1;
    }
    int vocab_size = std::stoi(vocab_size_str);
    bool verbose = has_flag(args, "--verbose");

    std::string text = read_file(input);
    bpe::Tokenizer tok;
    tok.train(text, vocab_size, verbose);
    tok.save(model);

    std::cout << "trained " << tok.num_merges() << " merges, vocab size "
              << tok.vocab_size() << " -> " << model << "\n";
    return 0;
}

int cmd_encode(const std::vector<std::string>& args) {
    std::string model = get_flag(args, "--model");
    std::string input = get_flag(args, "--input");
    std::string output = get_flag(args, "--output");
    if (model.empty() || input.empty()) {
        print_usage();
        return 1;
    }

    bpe::Tokenizer tok;
    tok.load(model);
    std::string text = read_file(input);
    std::vector<int> ids = tok.encode(text);

    std::ostringstream ss;
    for (size_t i = 0; i < ids.size(); ++i) {
        if (i) ss << ' ';
        ss << ids[i];
    }

    if (output.empty()) {
        std::cout << ss.str() << "\n";
    } else {
        std::ofstream out(output);
        out << ss.str() << "\n";
    }
    std::cerr << "encoded " << text.size() << " bytes -> " << ids.size() << " tokens\n";
    return 0;
}

int cmd_decode(const std::vector<std::string>& args) {
    std::string model = get_flag(args, "--model");
    std::string input = get_flag(args, "--input");
    std::string output = get_flag(args, "--output");
    if (model.empty() || input.empty()) {
        print_usage();
        return 1;
    }

    bpe::Tokenizer tok;
    tok.load(model);
    std::string ids_text = read_file(input);
    std::istringstream iss(ids_text);
    std::vector<int> ids;
    int id;
    while (iss >> id) ids.push_back(id);

    std::string text = tok.decode(ids);
    if (output.empty()) {
        std::cout << text;
    } else {
        std::ofstream out(output, std::ios::binary);
        out << text;
    }
    return 0;
}

}  // namespace

int main(int argc, char** argv) {
    if (argc < 2) {
        print_usage();
        return 1;
    }
    std::string cmd = argv[1];
    std::vector<std::string> args(argv + 2, argv + argc);

    try {
        if (cmd == "train") return cmd_train(args);
        if (cmd == "encode") return cmd_encode(args);
        if (cmd == "decode") return cmd_decode(args);
    } catch (const std::exception& e) {
        std::cerr << "error: " << e.what() << "\n";
        return 1;
    }

    print_usage();
    return 1;
}
