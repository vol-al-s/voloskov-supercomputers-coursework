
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

#ifdef USE_OPENMP
#include <omp.h>
#endif

using Count = std::uint64_t;
namespace fs = std::filesystem;

constexpr int CATEGORY_COUNT = 4;
constexpr std::size_t BATCH_SIZE = 4096;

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

struct Record {
    int category;
    std::string text;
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

void process_document(
    const std::string& text,
    int category,
    Statistics& stats
) {
    // Локальный словарь одного документа нужен для правильного DF.
    std::unordered_map<std::string, Count> document_words;

    std::string token;

    auto finish_token = [&]() {
        if (token.size() >= 2 &&
            token != "entity" &&
            token != "section" &&
            token != "act" &&
            stopwords().count(token) == 0) {

            ++document_words[token];
        }

        token.clear();
    };

    // Нормализация и выделение английских слов.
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

    ++stats.documents;
    ++stats.category_docs[category];

    if (document_words.empty()) {
        ++stats.empty_after_filter;
    }

    for (const auto& entry : document_words) {
        const std::string& word = entry.first;
        Count frequency = entry.second;

        stats.total_tokens += frequency;
        stats.category_tokens[category] += frequency;

        WordStats& current = stats.words[word];

        current.tf += frequency;
        ++current.df;

        current.category_tf[category] += frequency;
        ++current.category_df[category];
    }
}

void merge_statistics(
    Statistics& destination,
    const Statistics& source
) {
    destination.documents += source.documents;
    destination.total_tokens += source.total_tokens;
    destination.empty_after_filter += source.empty_after_filter;

    for (int i = 0; i < CATEGORY_COUNT; ++i) {
        destination.category_docs[i] += source.category_docs[i];
        destination.category_tokens[i] += source.category_tokens[i];
    }

    for (const auto& entry : source.words) {
        WordStats& dst = destination.words[entry.first];
        const WordStats& src = entry.second;

        dst.tf += src.tf;
        dst.df += src.df;

        for (int i = 0; i < CATEGORY_COUNT; ++i) {
            dst.category_tf[i] += src.category_tf[i];
            dst.category_df[i] += src.category_df[i];
        }
    }
}

void process_batch(
    const std::vector<Record>& batch,
    std::vector<Statistics>& local_stats,
    int thread_count
) {
#ifdef USE_OPENMP
    #pragma omp parallel for schedule(dynamic, 8) num_threads(thread_count)
    for (long long i = 0;
         i < static_cast<long long>(batch.size()); ++i) {

        int tid = omp_get_thread_num();

        process_document(
            batch[static_cast<std::size_t>(i)].text,
            batch[static_cast<std::size_t>(i)].category,
            local_stats[tid]
        );
    }
#else
    (void)thread_count;

    for (const Record& record : batch) {
        process_document(
            record.text,
            record.category,
            local_stats[0]
        );
    }
#endif
}

void write_results(
    const Statistics& stats,
    const fs::path& output_dir,
    double elapsed
) {
    fs::create_directories(output_dir);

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
        out << "elapsed_seconds,"
            << std::fixed << std::setprecision(6)
            << elapsed << '\n';
    }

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
    words.reserve(stats.words.size());

    for (const auto& item : stats.words) {
        words.emplace_back(item.first, &item.second);
    }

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
            << "Usage: program OUTPUT_DIR INPUT.tsv [INPUT.tsv ...]\n";
        return 1;
    }

    try {
        fs::path output_dir = argv[1];

        int thread_count = 1;

#ifdef USE_OPENMP
        omp_set_dynamic(0);
        thread_count = omp_get_max_threads();
#endif

        std::vector<Statistics> local_stats(
            static_cast<std::size_t>(thread_count)
        );

        std::vector<Record> batch;
        batch.reserve(BATCH_SIZE);

        auto start = std::chrono::steady_clock::now();

        Count input_documents = 0;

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
                std::size_t second = line.find('\t', first + 1);

                if (first == std::string::npos ||
                    second == std::string::npos) {
                    throw std::runtime_error("Invalid TSV row");
                }

                std::string category = line.substr(
                    first + 1, second - first - 1
                );

                std::string text = line.substr(second + 1);

                batch.push_back({
                    get_category(category),
                    std::move(text)
                });

                ++input_documents;

                if (batch.size() >= BATCH_SIZE) {
                    process_batch(batch, local_stats, thread_count);
                    batch.clear();
                }
            }
        }

        if (!batch.empty()) {
            process_batch(batch, local_stats, thread_count);
            batch.clear();
        }

        Statistics total_stats;

        for (const Statistics& local : local_stats) {
            merge_statistics(total_stats, local);
        }

        auto end = std::chrono::steady_clock::now();

        double elapsed =
            std::chrono::duration<double>(end - start).count();

        if (total_stats.documents != input_documents) {
            throw std::runtime_error("Document count mismatch");
        }

        write_results(total_stats, output_dir, elapsed);

        std::cout << "PROCESSING COMPLETED\n";
        std::cout << "Mode: "
#ifdef USE_OPENMP
                  << "OpenMP\n";
#else
                  << "Sequential\n";
#endif
        std::cout << "Threads: " << thread_count << '\n';
        std::cout << "Documents: " << total_stats.documents << '\n';
        std::cout << "Tokens: " << total_stats.total_tokens << '\n';
        std::cout << "Unique words: " << total_stats.words.size() << '\n';
        std::cout << "Empty after filtering: "
                  << total_stats.empty_after_filter << '\n';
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
