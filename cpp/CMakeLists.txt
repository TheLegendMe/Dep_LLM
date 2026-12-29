cmake_minimum_required(VERSION 3.20)
project(edgevision_cpp LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()

add_library(ev_core STATIC
  src/preprocess.cpp
  src/postprocess.cpp
  src/backend_stub.cpp
)
target_include_directories(ev_core PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)

# 接入 ONNX Runtime 后端(可选):
#   cmake -B build -DEV_ENABLE_ONNX=ON -DONNXRUNTIME_DIR=/path/to/onnxruntime-linux-x64
option(EV_ENABLE_ONNX "Build ONNX Runtime backend" OFF)
if(EV_ENABLE_ONNX)
  find_path(ORT_INCLUDE_DIR onnxruntime_cxx_api.h
            HINTS ${ONNXRUNTIME_DIR}/include $ENV{ONNXRUNTIME_DIR}/include)
  find_library(ORT_LIBRARY onnxruntime
               HINTS ${ONNXRUNTIME_DIR}/lib $ENV{ONNXRUNTIME_DIR}/lib)
  if(ORT_INCLUDE_DIR AND ORT_LIBRARY)
    target_sources(ev_core PRIVATE src/onnx_backend.cpp)
    target_compile_definitions(ev_core PUBLIC EV_ENABLE_ONNX)
    target_include_directories(ev_core PUBLIC ${ORT_INCLUDE_DIR})
    target_link_libraries(ev_core PUBLIC ${ORT_LIBRARY})
    message(STATUS "ONNX Runtime backend enabled: ${ORT_LIBRARY}")
  else()
    message(WARNING "ONNX Runtime not found, backend disabled")
  endif()
endif()

add_executable(edgevision_cli src/main.cpp)
target_link_libraries(edgevision_cli PRIVATE ev_core)
