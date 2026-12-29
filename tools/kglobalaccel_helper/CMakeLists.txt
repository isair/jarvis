cmake_minimum_required(VERSION 3.22)
project(jarvis_kglobalaccel_helper LANGUAGES CXX)

find_package(Qt6 REQUIRED COMPONENTS Core)
find_package(KF6 REQUIRED COMPONENTS GlobalAccel)

add_executable(jarvis_kglobalaccel_helper main.cpp)
target_link_libraries(jarvis_kglobalaccel_helper PRIVATE Qt6::Core KF6::GlobalAccel)
