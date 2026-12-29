cmake_minimum_required(VERSION 3.14)
project(embedded_vital_signs_dsp_c C)

set(CMAKE_C_STANDARD 99)
set(CMAKE_C_STANDARD_REQUIRED ON)

add_library(vital_dsp STATIC
    c_core/vital_dsp.c
    c_core/vital_dsp.h
    c_core/vital_fixed.c
    c_core/vital_fixed.h
)
target_include_directories(vital_dsp PUBLIC c_core)

# Production benchmark executable: strictly ZERO -lm linkage!
add_executable(vital_bench c_core/main_bench.c)
target_link_libraries(vital_bench PRIVATE vital_dsp)

# Unit test suite (links libm ONLY inside test harness to verify vs <math.h>)
enable_testing()
add_executable(test_vital_dsp tests/test_vital_dsp.c)
target_link_libraries(test_vital_dsp PRIVATE vital_dsp)
if(UNIX)
    target_link_libraries(test_vital_dsp PRIVATE m)
endif()
add_test(NAME VitalDspUnitTests COMMAND test_vital_dsp)
