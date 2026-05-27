
cmake_minimum_required(VERSION 3.10)
project(BackgroundBlur LANGUAGES CXX)
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
find_package(OpenCV REQUIRED)
find_package(Threads REQUIRED)
add_executable(BackgroundBlur main.cpp)
target_link_libraries(BackgroundBlur ${OpenCV_LIBS} Threads::Threads)

