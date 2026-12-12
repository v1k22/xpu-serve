cmake_minimum_required(VERSION 3.22)
project(xpu-serve VERSION 0.4.0 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
  set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()

# The SYCL backend (the main GPU backend) builds whenever the compiler is oneAPI's icpx.
if(CMAKE_CXX_COMPILER_ID STREQUAL "IntelLLVM")
  set(xs_sycl_default ON)
else()
  set(xs_sycl_default OFF)
endif()
option(XS_WITH_SYCL "Build the SYCL backend (needs the oneAPI DPC++ compiler, icpx, and oneMKL)" ${xs_sycl_default})
set(XS_SYCL_TARGETS "" CACHE STRING "-fsycl-targets for the SYCL backend, e.g. intel_gpu_bmg_g21 (empty: JIT)")
option(XS_BUILD_TESTS "Build unit tests" ON)
option(XS_BUILD_KERNEL_LAB "Build Kernel Lab live xpu-serve reference runners" OFF)
option(XS_WERROR "Treat warnings as errors" OFF)

find_package(Threads REQUIRED)
# TLS for downloads from the Hugging Face Hub (--hf), and its SHA-256.
find_package(OpenSSL 3.0 REQUIRED)

if(CMAKE_CXX_COMPILER_ID STREQUAL "IntelLLVM")
  add_compile_options(-fp-model=precise)  # icpx defaults to fast math
endif()

if(XS_WITH_SYCL)
  if(NOT CMAKE_CXX_COMPILER_ID STREQUAL "IntelLLVM")
    message(FATAL_ERROR "XS_WITH_SYCL needs the oneAPI DPC++ compiler: configure with -DCMAKE_CXX_COMPILER=icpx")
  endif()
  set(MKL_INTERFACE lp64)
  set(MKL_THREADING sequential)
  find_package(MKL CONFIG REQUIRED)
endif()

# Warnings for our own code only (third_party is compiled through its own targets).
add_library(xs_warnings INTERFACE)
target_compile_options(xs_warnings INTERFACE -Wall -Wextra -Wpedantic -Wshadow -Wnon-virtual-dtor
                                             -Wno-missing-field-initializers)
if(XS_WERROR)
  target_compile_options(xs_warnings INTERFACE -Werror)
endif()

add_subdirectory(third_party)
add_subdirectory(src)

if(XS_BUILD_TESTS)
  enable_testing()
  add_subdirectory(tests)
endif()

if(XS_BUILD_KERNEL_LAB AND XS_WITH_SYCL)
  add_subdirectory(tools/kernel_lab)
endif()

message(STATUS "xpu-serve ${PROJECT_VERSION}: SYCL backend = ${XS_WITH_SYCL}, tests = ${XS_BUILD_TESTS}")
