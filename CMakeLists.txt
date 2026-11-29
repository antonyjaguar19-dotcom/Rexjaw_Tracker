cmake_minimum_required(VERSION 3.20)
project(rexjaw_core LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

find_package(Python 3.11 COMPONENTS Interpreter Development.Module REQUIRED)
find_package(pybind11 CONFIG REQUIRED)

pybind11_add_module(_core
    cpp/src/bindings.cpp
    cpp/src/camera.cpp
    cpp/src/image.cpp
)
target_include_directories(_core PRIVATE cpp/include)

if(MSVC)
    target_compile_options(_core PRIVATE /W4 /O2)
else()
    target_compile_options(_core PRIVATE -Wall -Wextra -O3)
endif()
