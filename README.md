# Triangle Parallelization Final Project 
## ECE 6730 Intro to Parallel Programming

The main program is in main_simd.c, compiled for both seqential and SIMD paths. 

### Compile with:
    SIMD:    gcc -O3 -march=native -mprefer-vector-width=512 main_simd.c -o main_simd -fopenmp -lm
    Scalar:  gcc -O3 -march=native -DUSE_SCALAR main_simd.c -o main_scalar -fopenmp -lm

### Run with:
    SIMD:    OMP_NUM_THREADS=64 OMP_PROC_BIND=close OMP_PLACES=cores ./main_simd [object file] [rot X] [rot Y] [rot Z]
    Scalar:  ./main_sscalar [object file] [rot X] [rot Y] [rot Z]

See main_simd.c comments for details. 

Also includes fixed_main.c and unmodified_main.c which contain the original code with bugfixes and the original code without modification. 

The .ply files used in the project are in the Images directory.

The report is Parallel_Computing_Project_Final_Report.pdf. 

lab5-tri.pdf is included for the original specifications. 
