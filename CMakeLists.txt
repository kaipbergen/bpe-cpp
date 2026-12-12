cmake_minimum_required(VERSION 3.14)
project(bpe_cpp CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()

add_library(bpe INTERFACE)
target_include_directories(bpe INTERFACE ${CMAKE_CURRENT_SOURCE_DIR}/include)

add_executable(bpe_cli src/main.cpp)
target_link_libraries(bpe_cli PRIVATE bpe)
set_target_properties(bpe_cli PROPERTIES OUTPUT_NAME bpe)

enable_testing()
add_executable(bpe_tests tests/test_tokenizer.cpp)
target_link_libraries(bpe_tests PRIVATE bpe)
add_test(NAME bpe_tests COMMAND bpe_tests)
