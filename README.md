# Parallel Matrix Multiplication Using OpenMP

## Project Overview

This project implements parallel matrix multiplication using C++ and OpenMP. The main purpose is to compare the execution time of sequential and parallel matrix multiplication and study how performance changes when the number of threads increases.

Three parallel methods are implemented and evaluated:

- **Row Static Scheduling**
- **Row Dynamic Scheduling**
- **Tiled Static Scheduling**

The project also measures speedup, efficiency, and GFLOPS to evaluate performance.

## Technologies Used

- C++17
- OpenMP
- Microsoft Visual Studio
- Python 3
- Matplotlib
- CSV for storing benchmark results

## Project Structure

```text
PDC_Project_MatMul/
│
├── src/
│   └── matmul.cpp
│
├── scripts/
│   └── plot_results.py
│
├── results/
│   ├── benchmark_results.csv
│   ├── machine.txt
│   ├── speedup_N512.png
│   ├── speedup_N1024.png
│   ├── speedup_N1536.png
│   ├── efficiency_N512.png
│   ├── efficiency_N1024.png
│   ├── efficiency_N1536.png
│   └── execution_time_comparison.png
│
├── PDC_Matrix_Multiplication.sln
├── PDC_Matrix_Multiplication.vcxproj
└── README.md
```

## How to Run the Project

1. Open `PDC_Matrix_Multiplication.sln` in Microsoft Visual Studio.
2. Select **Release** configuration.
3. Select **x64** platform.
4. Make sure OpenMP is enabled in the project settings.
5. Build the project.
6. Run the program.
7. The program performs matrix multiplication using different methods and thread counts.
8. Benchmark results are saved in the `results` folder.

## Experimental Setup

The experiments were performed on a Windows 10 system using Microsoft Visual Studio and OpenMP.

The following matrix sizes were tested:

- 512 × 512
- 1024 × 1024
- 1536 × 1536

Each parallel method was tested with:

- 1 thread
- 2 threads
- 4 threads
- 8 threads

The execution time was measured using the median of five repetitions.

## Performance Metrics

The following metrics were used:

- **Execution Time:** Time taken to complete matrix multiplication.
- **Speedup:** Ratio of sequential execution time to parallel execution time.
- **Efficiency:** Speedup divided by the number of threads.
- **GFLOPS:** Number of floating-point operations performed per second.

All parallel results were checked against the sequential result to verify correctness.

## Results

The benchmark generated 36 configurations covering all three methods, three matrix sizes, and four thread counts.

All 36 configurations passed the correctness check.

The highest measured speedup was **2.1504×**, achieved by the Tiled Static method using 8 threads on a 1536 × 1536 matrix.

Performance graphs are available in the `results` folder.

## Notes

- The project uses OpenMP for shared-memory parallel processing.
- Matrix elements are stored in row-major order.
- The project focuses on CPU-based parallel execution.
- No GPU or MPI implementation is used.