// PDC Term Project - Topic 1: Parallel Matrix Multiplication
// OpenMP (agar enabled ho), warna std::thread. Visual Studio mein sirf Run dabayein.

#ifdef _OPENMP
#include <omp.h>
#endif
#ifdef _WIN32
#include <direct.h>
#else
#include <sys/stat.h>
#endif

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <random>
#include <string>
#include <thread>
#include <vector>

// Debug mode mein bhi optimized code bane
#ifdef _MSC_VER
#pragma runtime_checks("", off)
#pragma optimize("gt", on)
#endif

using Matrix = std::vector<double>;
using Clock = std::chrono::steady_clock;

// Loop ko threads mein baantta hai
template <class Body>
static void parallel_for(int count, int threads, bool dynamic_schedule, Body body) {
#ifdef _OPENMP
    if (dynamic_schedule) {
#pragma omp parallel for schedule(dynamic, 1) num_threads(threads)
        for (int i = 0; i < count; ++i) body(i);
    }
    else {
#pragma omp parallel for schedule(static) num_threads(threads)
        for (int i = 0; i < count; ++i) body(i);
    }
#else
    std::atomic<int> next(0);
    std::vector<std::thread> pool;
    for (int t = 0; t < threads; ++t) {
        pool.emplace_back([&, t]() {
            if (dynamic_schedule) {
                for (int i = next++; i < count; i = next++) body(i);
            }
            else {
                const int begin = static_cast<int>(static_cast<long long>(count) * t / threads);
                const int end = static_cast<int>(static_cast<long long>(count) * (t + 1) / threads);
                for (int i = begin; i < end; ++i) body(i);
            }
        });
    }
    for (auto& th : pool) th.join();
#endif
}

// C ke ek block ki multiplication
static void kernel(const double* A, const double* B, double* C, int n,
    int i0, int i1, int k0, int k1, int j0, int j1) {
    for (int i = i0; i < i1; ++i) {
        double* crow = C + static_cast<size_t>(i) * n;
        for (int k = k0; k < k1; ++k) {
            const double a = A[static_cast<size_t>(i) * n + k];
            const double* brow = B + static_cast<size_t>(k) * n;
            for (int j = j0; j < j1; ++j)
                crow[j] += a * brow[j];
        }
    }
}

static void multiply_seq(const Matrix& A, const Matrix& B, Matrix& C, int n) {
    std::fill(C.begin(), C.end(), 0.0);
    kernel(A.data(), B.data(), C.data(), n, 0, n, 0, n, 0, n);
}

static void multiply_row(const Matrix& A, const Matrix& B, Matrix& C, int n,
    int threads, bool dynamic_schedule) {
    std::fill(C.begin(), C.end(), 0.0);
    const double* a = A.data();
    const double* b = B.data();
    double* c = C.data();
    parallel_for(n, threads, dynamic_schedule, [=](int i) {
        kernel(a, b, c, n, i, i + 1, 0, n, 0, n);
    });
}

static void multiply_tiled(const Matrix& A, const Matrix& B, Matrix& C, int n,
    int threads, int tile) {
    std::fill(C.begin(), C.end(), 0.0);
    const double* a = A.data();
    const double* b = B.data();
    double* c = C.data();
    const int blocks = (n + tile - 1) / tile;
    parallel_for(blocks, threads, false, [=](int bi) {
        const int i0 = bi * tile, i1 = std::min(i0 + tile, n);
        for (int k0 = 0; k0 < n; k0 += tile)
            for (int j0 = 0; j0 < n; j0 += tile)
                kernel(a, b, c, n, i0, i1, k0, std::min(k0 + tile, n),
                    j0, std::min(j0 + tile, n));
    });
}

template <class Function>
static double median_time(Function&& fn, int reps) {
    std::vector<double> times;
    fn(); // warm-up
    for (int r = 0; r < reps; ++r) {
        const auto start = Clock::now();
        fn();
        times.push_back(std::chrono::duration<double>(Clock::now() - start).count());
    }
    std::sort(times.begin(), times.end());
    const size_t m = times.size() / 2;
    return times.size() % 2 ? times[m] : (times[m - 1] + times[m]) / 2.0;
}

static bool correct(const Matrix& ref, const Matrix& actual) {
    if (ref.size() != actual.size()) return false;
    for (size_t i = 0; i < ref.size(); ++i)
        if (std::fabs(ref[i] - actual[i]) > 1e-9) return false;
    return true;
}

struct Row {
    int n, threads;
    std::string method;
    double seq, parallel, speedup, efficiency, gflops;
    bool pass;
};

static Row benchmark(int n, int threads, int reps, const std::string& method,
    const Matrix& A, const Matrix& B, const Matrix& reference,
    double seq_time, int tile) {
    Matrix C(static_cast<size_t>(n) * n);
    auto run = [&]() {
        if (method == "row_static") multiply_row(A, B, C, n, threads, false);
        else if (method == "row_dynamic") multiply_row(A, B, C, n, threads, true);
        else multiply_tiled(A, B, C, n, threads, tile);
    };
    const double t = median_time(run, reps);
    const double speedup = seq_time / t;
    return { n, threads, method, seq_time, t, speedup, speedup / threads,
        (2.0 * n * n * n) / t / 1e9, correct(reference, C) };
}

static void write_row(std::ostream& out, const Row& r) {
    out << r.n << ',' << r.threads << ',' << r.method << ','
        << std::fixed << std::setprecision(6) << r.seq << ',' << r.parallel << ','
        << std::setprecision(4) << r.speedup << ',' << r.efficiency << ','
        << r.gflops << ',' << (r.pass ? "PASS" : "FAIL") << '\n';
}

static void print_section_header(int n) {
    const std::string line(74, '=');
    std::cout << "\n\n" << line << '\n'
        << "                     MATRIX SIZE: " << n << " x " << n << '\n'
        << line << '\n'
        << std::left << std::setw(16) << "Method" << std::right
        << std::setw(10) << "Threads" << std::setw(13) << "Time (s)"
        << std::setw(13) << "Speedup" << std::setw(13) << "Efficiency"
        << std::setw(13) << "GFLOPS" << std::setw(10) << "Status" << '\n'
        << std::string(74, '-') << std::endl;
}

static void print_result(const Row& r) {
    std::cout << std::left << std::setw(16) << r.method << std::right
        << std::setw(10) << r.threads << std::fixed << std::setprecision(4)
        << std::setw(13) << r.parallel << std::setw(13) << r.speedup
        << std::setw(13) << r.efficiency << std::setw(13) << r.gflops
        << std::setw(10) << (r.pass ? "PASS" : "FAIL") << std::endl;
}

static void make_results_folder() {
#ifdef _WIN32
    _mkdir("results");
#else
    mkdir("results", 0755);
#endif
}

static void fill_random(Matrix& A, Matrix& B) {
    std::mt19937_64 rng(42);
    std::uniform_real_distribution<double> dist(-1.0, 1.0);
    for (double& x : A) x = dist(rng);
    for (double& x : B) x = dist(rng);
}

static int run_all(int reps, int tile) {
    const std::vector<int> sizes{ 512, 1024, 1536 };
    const std::vector<int> thread_counts{ 1, 2, 4, 8 };
    const std::vector<std::string> methods{ "row_static", "row_dynamic", "tiled_static" };

    make_results_folder();
    std::ofstream csv("results/benchmark_results.csv");
    if (!csv) {
        std::cerr << "Cannot write results/benchmark_results.csv\n";
        return 1;
    }
    csv << "N,threads,method,t_seq,t_par,speedup,efficiency,gflops,correct\n";

#ifdef _OPENMP
    const char* backend = "OpenMP";
#else
    const char* backend = "std::thread";
#endif
    bool all_pass = true;
    for (int n : sizes) {
        const size_t count = static_cast<size_t>(n) * n;
        Matrix A(count), B(count), reference(count);
        fill_random(A, B);
        print_section_header(n);

        const double seq_time = median_time(
            [&] { multiply_seq(A, B, reference, n); }, reps);

        for (const auto& method : methods)
            for (int t : thread_counts) {
                const Row r = benchmark(n, t, reps, method, A, B, reference, seq_time, tile);
                print_result(r);
                write_row(csv, r);
                all_pass = all_pass && r.pass;
            }
    }

    std::ofstream machine("results/machine.txt");
    machine << "logical_processors=" << std::thread::hardware_concurrency() << '\n'
        << "parallel_backend=" << backend << '\n';
#ifdef _MSC_VER
    machine << "compiler=MSVC version " << _MSC_VER << '\n';
#else
    machine << "compiler=" << __VERSION__ << '\n';
#endif
    machine << "note=Record your own CPU model and operating system.\n";

    const std::string line(74, '=');
    std::cout << "\n\n" << line << '\n'
        << "                         BENCHMARK SUMMARY\n"
        << line << '\n'
        << "Matrix sizes tested  : " << sizes.size() << '\n'
        << "Thread counts tested : 1, 2, 4, 8\n"
        << "Methods tested       : " << methods.size() << '\n'
        << "Total configurations : "
        << sizes.size() * thread_counts.size() * methods.size() << '\n'
        << "Correctness          : " << (all_pass ? "ALL PASS" : "FAILURES FOUND") << '\n'
        << "CSV saved at         : results/benchmark_results.csv\n"
        << line << '\n';

    return all_pass ? 0 : 2;
}

int main(int argc, char** argv) {
    // Run button: koi argument nahi, to sab benchmarks chalao
    if (argc < 2) {
        return run_all(5, 32);
    }

    const std::string mode = argv[1];

    if (mode == "all") {
        int reps = 5, tile = 32;
        for (int i = 2; i < argc; ++i) {
            const std::string arg = argv[i];
            if (arg.rfind("--tile=", 0) == 0) tile = std::max(4, std::atoi(arg.c_str() + 7));
            else reps = std::max(1, std::atoi(argv[i]));
        }
        return run_all(reps, tile);
    }

    if (mode == "single" && argc >= 5) {
        const int n = std::atoi(argv[2]);
        const int threads = std::atoi(argv[3]);
        const std::string method = argv[4];
        const int reps = argc >= 6 ? std::max(1, std::atoi(argv[5])) : 5;
        const int tile = argc >= 7 ? std::max(4, std::atoi(argv[6])) : 32;

        if (n <= 0 || threads <= 0 ||
            (method != "row_static" && method != "row_dynamic" && method != "tiled_static")) {
            std::cerr << "Invalid arguments.\n";
            return 1;
        }

        const size_t count = static_cast<size_t>(n) * n;
        Matrix A(count), B(count), S(count);
        fill_random(A, B);
        const double ts = median_time([&] { multiply_seq(A, B, S, n); }, reps);
        const Row r = benchmark(n, threads, reps, method, A, B, S, ts, tile);
        print_section_header(n);
        print_result(r);
        return r.pass ? 0 : 2;
    }

    std::cout << "Usage:\n"
        << "  matmul all [reps=5] [--tile=32]\n"
        << "  matmul single <N> <threads> <row_static|row_dynamic|tiled_static> [reps] [tile]\n";
    return mode == "--help" ? 0 : 1;
}
