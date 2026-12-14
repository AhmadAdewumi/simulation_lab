cmake_minimum_required(VERSION 3.20)

project(simulation_lab
    VERSION 0.1.0
    DESCRIPTION "C++ and CUDA laboratory for physics simulation and graphics related stuffs"
    LANGUAGES CXX
)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

include(CTest)

option(SIMULATION_LAB_BUILD_TESTS "Build simulation_lab tests" ON)
option(SIMULATION_LAB_ENABLE_CUDA "Enable CUDA implementations" OFF)

if(SIMULATION_LAB_ENABLE_CUDA)
    enable_language(CUDA)
    find_package(CUDAToolkit REQUIRED)

    set(CMAKE_CUDA_STANDARD 17)
    set(CMAKE_CUDA_STANDARD_REQUIRED ON)
endif()

add_subdirectory(projects/nbody)