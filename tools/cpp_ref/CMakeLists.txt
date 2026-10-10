# C++ reference harness for the Python port.
# Builds ONLY against the official, unmodified ETTCM headers.
#
#   cmake -S tools/cpp_ref -B build_cpp_ref -DCMAKE_BUILD_TYPE=Release
#   cmake --build build_cpp_ref -j
#
# ETTCM_DIR defaults to ../ETTCM next to this repo (~/ettcm-project/ETTCM).
cmake_minimum_required(VERSION 3.16.3)
project(ettcm_cpp_ref LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()

set(ETTCM_DIR "${CMAKE_CURRENT_SOURCE_DIR}/../../../ETTCM" CACHE PATH
    "Official ETTCM checkout (neuromorphic-paris/ETTCM)")
if(NOT EXISTS "${ETTCM_DIR}/include/ETTCM/motion_model.hpp")
  message(FATAL_ERROR "ETTCM_DIR=${ETTCM_DIR} does not contain include/ETTCM/motion_model.hpp")
endif()

include(FetchContent)
FetchContent_Declare(pontella GIT_REPOSITORY https://github.com/neuromorphic-paris/pontella GIT_TAG master)
FetchContent_Declare(sepia GIT_REPOSITORY https://github.com/neuromorphic-paris/sepia GIT_TAG master)
FetchContent_GetProperties(pontella)
if(NOT pontella_POPULATED)
  FetchContent_Populate(pontella)
endif()
FetchContent_GetProperties(sepia)
if(NOT sepia_POPULATED)
  FetchContent_Populate(sepia)
endif()

find_package(Eigen3 3.3 REQUIRED NO_MODULE)
find_package(OpenCV REQUIRED)

# Same default as the official build (ETTCM_FAST_EXP ON).
option(ETTCM_FAST_EXP "Use the official fast exp approximation" ON)

add_library(ettcm_official INTERFACE)
target_include_directories(ettcm_official INTERFACE
  ${ETTCM_DIR}/include ${ETTCM_DIR}/src
  ${pontella_SOURCE_DIR}/source ${sepia_SOURCE_DIR}/source ${OpenCV_INCLUDE_DIRS})
target_link_libraries(ettcm_official INTERFACE Eigen3::Eigen pthread ${OpenCV_LIBS})
target_compile_definitions(ettcm_official INTERFACE ETTCM_OPENCV_FOUND)
if(ETTCM_FAST_EXP)
  target_compile_definitions(ettcm_official INTERFACE ETTCM_FAST_EXP)
endif()

# Official-style REE executable for the Driving model (the official repo only
# builds scaling / translation / six_dof).
add_executable(global_divergence_driving global_divergence_driving.cpp)
target_link_libraries(global_divergence_driving ettcm_official)

# Dumps motion-model matrices and per-event estimator traces.
add_executable(cpp_ref cpp_ref.cpp)
target_link_libraries(cpp_ref ettcm_official)
