
#include <algorithm>
#include <array>
#include <chrono>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

using Count = std::uint64_t;
namespace fs = std::filesystem;

constexpr int CATEGORY_COUNT = 4;

const std::array<std::string, CATEGORY_COUNT> CATEGORIES = {
    "Criminal", "Civil", "Family", "UNKNOWN"
};

struct WordStats {
    Count tf = 0;
    Count df = 0;

    std::array<Count, CATEGORY_COUNT> category_tf{};
    std::array<Count, CATEGORY_COUNT> category_df{};
};

struct Statistics {
    std::unordered_map<std::string, WordStats> words;

    Count documents = 0;
    Count total_tokens = 0;
    Count empty_after_filter = 0;

    std::array<Count, CATEGORY_COUNT> category_docs{};
    std::array<Count, CATEGORY_COUNT> category_tokens{};
};

const std::unordered_set<std::string>& stopwords() {
    static const std::unordered_set<std::string> words = {
        "a", "an", "and", "are", "as", "at", "be", "been",
        "being", "but", "by", "can", "could", "did", "do",
        "does", "for", "from", "had", "has", "have", "he",
        "her", "him", "his", "how", "if", "in", "into",
        "is", "it", "its", "may", "might", "more", "most",
        "must", "no", "not", "of", "on", "or", "our",
        "shall", "she", "should", "so", "such", "than",
        "that", "the", "their", "them", "there", "these",
        "they", "this", "those", "to", "was", "we", "were",
        "what", "when", "where", "which", "who", "will",
        "with", "would", "you", "your"
    };

    return words;
}

int get_category(const std::string& value) {
    for (int i = 0; i < CATEGORY_COUNT - 1; ++i) {
        if (value == CATEGORIES[i]) {
            return i;
        }
    }

    return CATEGORY_COUNT - 1;
}

void add_token(
    const std::string& token,
    std::unordered_map<std::string, Count>& document_words
) {
    if (token.size() < 2) {
        return;
    }

    if (token == "entity" ||
        token == "section" ||
        token == "act") {
        return;
    }

    if (stopwords().count(token)) {
        return;
    }

    ++document_words[token];
}

void process_document(
    const std::string& text,
    int category,
    Statistics& stats
) {
    std::unordered_map<std::string, Count> document_words;

    std::string token;
    Count document_tokens = 0;

    auto finish_token = [&]() {
        if (!token.empty()) {
            std::size_t old_size = document_words.size();

            add_token(token, document_words);

            if (document_words.size() > old_size ||
                document_words.find(token) != document_words.end()) {
                // Token acceptance is accounted for below.
            }

            token.clear();
        }
    };

    for (unsigned char ch : text) {
        if (ch >= 'A' && ch <= 'Z') {
            token.push_back(static_cast<char>(ch - 'A' + 'a'));
        }
        else if (ch >= 'a' && ch <= 'z') {
            token.push_back(static_cast<char>(ch));
        }
        else {
            finish_token();
        }
    }

    finish_token();

    for (const auto& entry : document_words) {
        document_tokens += entry.second;
    }

    ++stats.documents;
    ++stats.category_docs[category];

    stats.total_tokens += document_tokens;
    stats.category_tokens[category] += document_tokens;

    if (document_tokens == 0) {
        ++stats.empty_after_filter;
    }

    for (const auto& entry : document_words) {
        const std::string& word = entry.first;
        Count frequency = entry.second;

        WordStats& current = stats.words[word];

        current.tf += frequency;
        current.df++;

        current.category_tf[category] += frequency;
        current.category_df[category]++;
    }
}

void write_results(
    const Statistics& stats,
    const fs::path& output_dir,
    double elapsed
) {
    fs::create_directories(output_dir);

    // General statistics
    {
        std::ofstream out(output_dir / "summary.csv");

        if (!out) {
            throw std::runtime_error("Cannot write summary.csv");
        }

        out << "metric,value\n";
        out << "documents," << stats.documents << '\n';
        out << "total_tokens," << stats.total_tokens << '\n';
        out << "unique_words," << stats.words.size() << '\n';
        out << "empty_after_filter," << stats.empty_after_filter << '\n';
        out << "elapsed_seconds"
            << std::fixed << std::setprecision(6)
            << elapsed << '\n';
    }

    // Category statistics
    {
        std::ofstream out(output_dir / "category_summary.csv");

        if (!out) {
            throw std::runtime_error("Cannot write category_summary.csv");
        }

        out << "category,documents,tokens\n";

        for (int i = 0; i < CATEGORY_COUNT; ++i) {
            out << CATEGORIES[i] << ','
                << stats.category_docs[i] << ','
                << stats.category_tokens[i] << '\n';
        }
    }

    using Entry = std::pair<std::string, const WordStats*>;

    std::vector<Entry> words;

    for (const auto& item : stats.words) {
        words.emplace_back(item.first, &item.second);
    }

    // Frequency table, alphabetical order
    std::sort(words.begin(), words.end(),
        [](const Entry& a, const Entry& b) {
            return a.first < b.first;
        });

    {
        std::ofstream out(output_dir / "word_frequency.csv");

        if (!out) {
            throw std::runtime_error("Cannot write word_frequency.csv");
        }

        out << "word,tf,df";

        for (const auto& category : CATEGORIES) {
            out << ",tf_" << category << ",df_" << category;
        }

        out << '\n';

        for (const auto& item : words) {
            const WordStats& s = *item.second;

            out << item.first << ',' << s.tf << ',' << s.df;

            for (int i = 0; i < CATEGORY_COUNT; ++i) {
                out << ',' << s.category_tf[i]
                    << ',' << s.category_df[i];
            }

            out << '\n';
        }
    }

    // Top words
    {
        std::ofstream out(output_dir / "top_words.csv");

        if (!out) {
            throw std::runtime_error("Cannot write top_words.csv");
        }

        out << "scope,rank,word,tf,df\n";

        auto write_top = [&](int category, int limit) {
            std::vector<Entry> sorted = words;

            std::sort(sorted.begin(), sorted.end(),
                [category](const Entry& a, const Entry& b) {
                    const WordStats& x = *a.second;
                    const WordStats& y = *b.second;

                    Count x_tf = category < 0
                        ? x.tf : x.category_tf[category];
                    Count y_tf = category < 0
                        ? y.tf : y.category_tf[category];

                    Count x_df = category < 0
                        ? x.df : x.category_df[category];
                    Count y_df = category < 0
                        ? y.df : y.category_df[category];

                    if (x_tf != y_tf) return x_tf > y_tf;
                    if (x_df != y_df) return x_df > y_df;

                    return a.first < b.first;
                });

            std::string scope = category < 0
                ? "ALL" : CATEGORIES[category];

            int count = 0;

            for (const auto& item : sorted) {
                if (count >= limit) break;

                const WordStats& s = *item.second;

                Count tf = category < 0
                    ? s.tf : s.category_tf[category];

                Count df = category < 0
                    ? s.df : s.category_df[category];

                if (tf == 0) continue;

                out << scope << ','
                    << ++count << ','
                    << item.first << ','
                    << tf << ','
                    << df << '\n';
            }
        };

        write_top(-1, 50);

        for (int i = 0; i < CATEGORY_COUNT; ++i) {
            write_top(i, 20);
        }
    }
}

int main(int argc, char** argv) {
    if (argc < 3) {
        std::cerr
            << "Usage: sequential OUTPUT_DIR INPUT.tsv [INPUT.tsv ...]\n";
        return 1;
    }

    try {
        fs::path output_dir = argv[1];

        Statistics stats;

        auto start = std::chrono::steady_clock::now();

        for (int file_index = 2; file_index < argc; ++file_index) {
            fs::path input_path = argv[file_index];

            std::ifstream input(input_path);

            if (!input) {
                throw std::runtime_error(
                    "Cannot open: " + input_path.string()
                );
            }

            std::string line;

            while (std::getline(input, line)) {
                if (line.empty()) continue;

                std::size_t first = line.find('\t');

                if (first == std::string::npos) {
                    throw std::runtime_error("Invalid TSV row");
                }

                std::size_t second = line.find('\t', first + 1);

                if (second == std::string::npos) {
                    throw std::runtime_error("Invalid TSV row");
                }

                std::string category = line.substr(
                    first + 1, second - first - 1
                );

                std::string text = line.substr(second + 1);

                process_document(
                    text,
                    get_category(category),
                    stats
                );
            }
        }

        auto end = std::chrono::steady_clock::now();

        double elapsed =
            std::chrono::duration<double>(end - start).count();

        write_results(stats, output_dir, elapsed);

        std::cout << "SEQUENTIAL COMPLETED\n";
        std::cout << "Documents: " << stats.documents << '\n';
        std::cout << "Tokens: " << stats.total_tokens << '\n';
        std::cout << "Unique words: " << stats.words.size() << '\n';
        std::cout << "Time: " << std::fixed
                  << std::setprecision(6)
                  << elapsed << " seconds\n";
        std::cout << "Output: " << output_dir << '\n';
    }
    catch (const std::exception& e) {
        std::cerr << "ERROR: " << e.what() << '\n';
        return 1;
    }

    return 0;
}
