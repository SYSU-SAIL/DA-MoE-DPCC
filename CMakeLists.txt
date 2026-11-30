cmake_minimum_required(VERSION 3.18)
project(DA_MoE LANGUAGES C CXX)

set(CMAKE_CXX_STANDARD 14)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

find_package(Python 3.10 REQUIRED COMPONENTS Interpreter Development.Module)
set(PYBIND11_FINDPYTHON ON)
find_package(pybind11 2.13 CONFIG REQUIRED)
find_package(Threads REQUIRED)
find_path(EIGEN3_INCLUDE_DIR NAMES unsupported/Eigen/CXX11/Tensor PATH_SUFFIXES eigen3 REQUIRED)

pybind11_add_module(DEC_PCCX_PY MODULE NO_EXTRAS
    native/bindings.cpp
    native/PybindIO.cpp
    native/EncodeAPI.cpp
    native/DecodeAPI.cpp
    native/OctContext.cpp
    native/OctDecontext.cpp
    native/OctreeSerializer.cpp
    native/OctreeDeserializer.cpp
    native/common/PointCloudMortonTable.cpp
    native/common/TComPointCloud.cpp
    native/common/lz4.c
)
target_include_directories(DEC_PCCX_PY PRIVATE native/common "${EIGEN3_INCLUDE_DIR}")
target_compile_definitions(DEC_PCCX_PY PRIVATE EIGEN_USE_THREADS)
target_link_libraries(DEC_PCCX_PY PRIVATE Threads::Threads)
