cmake_minimum_required(VERSION 3.14)
project(embedded_vital_signs_dsp_c C)

set(CMAKE_C_STANDARD 99)
set(CMAKE_C_STANDARD_REQUIRED ON)

add_library(vital_dsp STATIC
    c_core/vital_dsp.c
    c_core/vital_dsp.h
)
target_include_directories(vital_dsp PUBLIC c_core)

add_executable(vital_bench c_core/main_bench.c)
target_link_libraries(vital_bench PRIVATE vital_dsp)
# Notice: NO -lm linked anywhere! Pure zero-libm ANSI C99.
