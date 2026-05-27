cmake_minimum_required(VERSION 3.25)
project(risk_engine_cpp CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

include(FetchContent)

FetchContent_Declare(
    fast_float
    GIT_REPOSITORY https://github.com/fastfloat/fast_float.git
    GIT_TAG        v6.1.1
)
FetchContent_MakeAvailable(fast_float)

find_package(pybind11 CONFIG REQUIRED)

# LAPACK for dpotrf (Cholesky) and dsyev (eigendecomposition).
# On macOS the Accelerate framework satisfies both; on Linux use the system LAPACK.
if(APPLE)
    set(LAPACK_LIBRARIES "-framework Accelerate")
else()
    find_package(LAPACK REQUIRED)
endif()

pybind11_add_module(preprocessing
    src/bindings.cpp
    src/return_parser.cpp
    src/ledoit_wolf.cpp
    src/higham_psd.cpp
    src/cholesky_pinned.cpp
)

target_include_directories(preprocessing PRIVATE include)
target_link_libraries(preprocessing PRIVATE fast_float ${LAPACK_LIBRARIES})

install(TARGETS preprocessing DESTINATION risk_engine)
