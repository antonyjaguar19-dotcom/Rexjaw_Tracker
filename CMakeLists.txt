cmake_minimum_required(VERSION 3.20)
project(rexjaw_core LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

find_package(Python 3.11 COMPONENTS Interpreter Development.Module REQUIRED)
find_package(pybind11 CONFIG REQUIRED)

function(rexjaw_options target)
    target_include_directories(${target} PRIVATE ${CMAKE_SOURCE_DIR}/cpp/include)
    if(MSVC)
        target_compile_options(${target} PRIVATE /W4 /O2 /openmp)
    else()
        target_compile_options(${target} PRIVATE -Wall -Wextra -O3)
    endif()
endfunction()

# Shared core module.
pybind11_add_module(_core
    cpp/src/bindings.cpp
    cpp/src/camera.cpp
    cpp/src/image.cpp
)
rexjaw_options(_core)

# One extension module per feature team: cpp/modules/<name>/*.cpp builds
# rexjaw._<name>. Teams add their own folder; nobody edits this file.
file(GLOB REXJAW_MODULE_DIRS LIST_DIRECTORIES true ${CMAKE_SOURCE_DIR}/cpp/modules/*)
foreach(dir ${REXJAW_MODULE_DIRS})
    if(IS_DIRECTORY ${dir})
        get_filename_component(mod ${dir} NAME)
        file(GLOB_RECURSE srcs CONFIGURE_DEPENDS ${dir}/*.cpp)
        if(srcs)
            pybind11_add_module(_${mod} ${srcs})
            rexjaw_options(_${mod})
            target_include_directories(_${mod} PRIVATE ${dir})
        endif()
    endif()
endforeach()
