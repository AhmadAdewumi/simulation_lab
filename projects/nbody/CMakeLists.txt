
add_library(nbody_core
    src/simulation.cpp
    src/gravity.cpp
    src/integrator.cpp
    src/simulation_engine.cpp
    src/diagnostics.cpp
)

target_include_directories(nbody_core
    PUBLIC
        ${CMAKE_CURRENT_SOURCE_DIR}/include
)


if(SIMULATION_LAB_ENABLE_CUDA)
    target_sources(nbody_core
        PRIVATE
            src/cuda/gravity.cu
    )

    target_link_libraries(nbody_core
        PRIVATE
            CUDA::cudart
    )

    set_target_properties(nbody_core PROPERTIES
        CUDA_STANDARD 17
        CUDA_STANDARD_REQUIRED ON
    )
endif()


add_executable(nbody_sim
    src/main.cpp
)

target_link_libraries(nbody_sim
    PRIVATE
        nbody_core
)

if(BUILD_TESTING)
    enable_testing()

    find_package(GTest QUIET)

    if(GTest_FOUND)
        add_executable(nbody_tests
            tests/test_simulation.cpp
        )

        target_link_libraries(nbody_tests
            PRIVATE
                nbody_core
                GTest::gtest_main
        )

        include(GoogleTest)
        gtest_discover_tests(nbody_tests)
    else()
        message(WARNING
            "GoogleTest not found. N-body tests will not be built."
        )
    endif()
endif()
