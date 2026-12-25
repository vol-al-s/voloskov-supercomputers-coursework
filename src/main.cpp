#include <sstream>
#include <climits>
#include <utility>

#ifdef USE_MPI
#include <mpi.h>
#endif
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

    if (thread_count > 1) {

        #pragma omp parallel for schedule(static) num_threads(thread_count)
        for (long long i = 0;
             i < static_cast<long long>(batch.size()); ++i) {

            int tid = omp_get_thread_num();

            process_document(
                batch[static_cast<std::size_t>(i)].text,
                batch[static_cast<std::size_t>(i)].category,
                local_stats[tid]
            );
        }

    } else {

        // При одном потоке избегаем накладных расходов OpenMP.
        for (const Record& record : batch) {
            process_document(
                record.text,
                record.category,
                local_stats[0]
            );
        }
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

#ifdef USE_MPI

// Преобразование локального частотного словаря в текстовый буфер.
std::string serialize_word_stats(const Statistics& stats) {
    std::ostringstream out;

    for (const auto& entry : stats.words) {
        const WordStats& s = entry.second;

        out << entry.first << '\t'
            << s.tf << '\t'
            << s.df;

        for (int i = 0; i < CATEGORY_COUNT; ++i) {
            out << '\t' << s.category_tf[i]
                << '\t' << s.category_df[i];
        }

        out << '\n';
    }

    return out.str();
}

// Объединение частотных словарей, полученных от MPI-процессов.
void merge_serialized_words(
    Statistics& destination,
    const char* data,
    int length
) {
    std::istringstream input(
        std::string(data, static_cast<std::size_t>(length))
    );

    std::string line;

    while (std::getline(input, line)) {
        std::istringstream row(line);

        std::string word;
        WordStats source;

        if (!(row >> word >> source.tf >> source.df)) {
            continue;
        }

        for (int i = 0; i < CATEGORY_COUNT; ++i) {
            if (!(row >> source.category_tf[i]
                      >> source.category_df[i])) {
                throw std::runtime_error(
                    "Invalid serialized MPI statistics"
                );
            }
        }

        WordStats& target = destination.words[word];

        target.tf += source.tf;
        target.df += source.df;

        for (int i = 0; i < CATEGORY_COUNT; ++i) {
            target.category_tf[i] += source.category_tf[i];
            target.category_df[i] += source.category_df[i];
        }
    }
}

#endif


int main(int argc, char** argv) {

#ifdef USE_MPI
    MPI_Init(&argc, &argv);

    int rank = 0;
    int world_size = 1;

    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &world_size);
#else
    int rank = 0;
    int world_size = 1;
#endif

    try {
        if (argc < 3) {
            if (rank == 0) {
                std::cerr
                    << "Usage: program OUTPUT_DIR INPUT.tsv [INPUT.tsv ...]\n";
            }

#ifdef USE_MPI
            MPI_Finalize();
#endif
            return 1;
        }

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

        // Распределение файлов между MPI-процессами.
        int input_count = argc - 2;

        int first_file =
            2 + (input_count * rank) / world_size;

        int last_file =
            2 + (input_count * (rank + 1)) / world_size;

#ifdef USE_MPI
        MPI_Barrier(MPI_COMM_WORLD);
#endif

        auto start = std::chrono::steady_clock::now();

        // Каждый процесс обрабатывает только назначенные ему файлы.
        for (int file_index = first_file;
             file_index < last_file;
             ++file_index) {

            fs::path input_path = argv[file_index];

            std::ifstream input(input_path);

            if (!input) {
                throw std::runtime_error(
                    "Cannot open: " + input_path.string()
                );
            }

            std::string line;

            while (std::getline(input, line)) {
                if (line.empty()) {
                    continue;
                }

                std::size_t first = line.find('\t');

                if (first == std::string::npos) {
                    throw std::runtime_error("Invalid TSV row");
                }

                std::size_t second =
                    line.find('\t', first + 1);

                if (second == std::string::npos) {
                    throw std::runtime_error("Invalid TSV row");
                }

                std::string category = line.substr(
                    first + 1,
                    second - first - 1
                );

                std::string text = line.substr(second + 1);

                batch.push_back({
                    get_category(category),
                    std::move(text)
                });

                if (batch.size() >= BATCH_SIZE) {
                    process_batch(
                        batch,
                        local_stats,
                        thread_count
                    );

                    batch.clear();
                }
            }
        }

        if (!batch.empty()) {
            process_batch(batch, local_stats, thread_count);
        }

        // Сначала объединяем потоки внутри текущего MPI-процесса.
        Statistics local_total;

        for (const Statistics& item : local_stats) {
            merge_statistics(local_total, item);
        }

#ifdef USE_MPI

        char processor[MPI_MAX_PROCESSOR_NAME];
        int processor_length = 0;

        MPI_Get_processor_name(
            processor,
            &processor_length
        );

        std::cout
            << "MPI rank " << rank
            << " on " << processor
            << " processed documents: "
            << local_total.documents
            << std::endl;

        // Сериализуем локальный словарь для передачи процессу 0.
        std::string serialized =
            serialize_word_stats(local_total);

        if (serialized.size() >
            static_cast<std::size_t>(INT_MAX)) {
            throw std::runtime_error(
                "MPI serialization buffer is too large"
            );
        }

        int local_bytes =
            static_cast<int>(serialized.size());

        std::vector<int> receive_counts(
            rank == 0 ? world_size : 0
        );

        MPI_Gather(
            &local_bytes, 1, MPI_INT,
            rank == 0 ? receive_counts.data() : nullptr,
            1, MPI_INT,
            0, MPI_COMM_WORLD
        );

        std::vector<int> displacements;
        std::vector<char> gathered;

        if (rank == 0) {
            displacements.resize(world_size);

            long long total_bytes = 0;

            for (int i = 0; i < world_size; ++i) {
                if (total_bytes > INT_MAX) {
                    throw std::runtime_error(
                        "Combined MPI buffer is too large"
                    );
                }

                displacements[i] =
                    static_cast<int>(total_bytes);

                total_bytes += receive_counts[i];
            }

            if (total_bytes > INT_MAX) {
                throw std::runtime_error(
                    "Combined MPI buffer exceeds INT_MAX"
                );
            }

            gathered.resize(
                static_cast<std::size_t>(total_bytes)
            );
        }

        MPI_Gatherv(
            serialized.empty() ? nullptr : serialized.data(),
            local_bytes,
            MPI_CHAR,

            rank == 0 && !gathered.empty()
                ? gathered.data() : nullptr,

            rank == 0 ? receive_counts.data() : nullptr,
            rank == 0 ? displacements.data() : nullptr,

            MPI_CHAR,
            0,
            MPI_COMM_WORLD
        );

        // Передаём числовые показатели через MPI_Reduce.
        constexpr int META_SIZE = 3 + 2 * CATEGORY_COUNT;

        std::array<Count, META_SIZE> local_meta{};
        std::array<Count, META_SIZE> global_meta{};

        local_meta[0] = local_total.documents;
        local_meta[1] = local_total.total_tokens;
        local_meta[2] = local_total.empty_after_filter;

        for (int i = 0; i < CATEGORY_COUNT; ++i) {
            local_meta[3 + i] =
                local_total.category_docs[i];

            local_meta[3 + CATEGORY_COUNT + i] =
                local_total.category_tokens[i];
        }

        MPI_Reduce(
            local_meta.data(),
            rank == 0 ? global_meta.data() : nullptr,
            META_SIZE,
            MPI_UINT64_T,
            MPI_SUM,
            0,
            MPI_COMM_WORLD
        );

        Statistics global_stats;
        double elapsed = 0.0;

        if (rank == 0) {
            global_stats.documents = global_meta[0];
            global_stats.total_tokens = global_meta[1];
            global_stats.empty_after_filter = global_meta[2];

            for (int i = 0; i < CATEGORY_COUNT; ++i) {
                global_stats.category_docs[i] =
                    global_meta[3 + i];

                global_stats.category_tokens[i] =
                    global_meta[3 + CATEGORY_COUNT + i];
            }

            // Объединяем словари всех MPI-процессов.
            for (int i = 0; i < world_size; ++i) {
                if (receive_counts[i] > 0) {
                    merge_serialized_words(
                        global_stats,
                        gathered.data() + displacements[i],
                        receive_counts[i]
                    );
                }
            }
        }

        MPI_Barrier(MPI_COMM_WORLD);

        auto end = std::chrono::steady_clock::now();

        double local_elapsed =
            std::chrono::duration<double>(end - start).count();

        // Общее время определяет самый медленный процесс.
        MPI_Reduce(
            &local_elapsed,
            &elapsed,
            1,
            MPI_DOUBLE,
            MPI_MAX,
            0,
            MPI_COMM_WORLD
        );

        if (rank == 0) {
            write_results(global_stats, output_dir, elapsed);

            std::cout << "\nPROCESSING COMPLETED\n";
#ifdef USE_OPENMP
            std::cout << "Mode: Hybrid MPI + OpenMP\n";
#else
            std::cout << "Mode: MPI\n";
#endif
            std::cout << "MPI processes: " << world_size << '\n';
            std::cout << "Threads per process: "
                      << thread_count << '\n';

            std::cout << "Documents: "
                      << global_stats.documents << '\n';

            std::cout << "Tokens: "
                      << global_stats.total_tokens << '\n';

            std::cout << "Unique words: "
                      << global_stats.words.size() << '\n';

            std::cout << "Empty after filtering: "
                      << global_stats.empty_after_filter << '\n';

            std::cout << "Time: " << std::fixed
                      << std::setprecision(6)
                      << elapsed << " seconds\n";

            std::cout << "Output: " << output_dir << '\n';
        }

#else

        // Последовательный вариант без MPI.
        Statistics total_stats;

        for (const Statistics& item : local_stats) {
            merge_statistics(total_stats, item);
        }

        auto end = std::chrono::steady_clock::now();

        double elapsed =
            std::chrono::duration<double>(end - start).count();

        write_results(total_stats, output_dir, elapsed);

        std::cout << "PROCESSING COMPLETED\n";

#ifdef USE_OPENMP
        std::cout << "Mode: OpenMP\n";
#else
        std::cout << "Mode: Sequential\n";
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

#endif

    }
    catch (const std::exception& e) {
        std::cerr << "Rank " << rank
                  << " ERROR: " << e.what() << '\n';

#ifdef USE_MPI
        MPI_Abort(MPI_COMM_WORLD, 1);
#endif
        return 1;
    }

#ifdef USE_MPI
    MPI_Finalize();
#endif

    return 0;
}
