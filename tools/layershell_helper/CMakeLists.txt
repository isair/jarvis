# SPDX-FileCopyrightText: 2026 Jarvis contributors
# SPDX-License-Identifier: GPL-3.0-or-later

cmake_minimum_required(VERSION 3.16)
project(jarvis_layershell_helper LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

find_package(Qt6 REQUIRED COMPONENTS Core Gui)

find_package(LayerShellQt CONFIG QUIET)
if(NOT TARGET LayerShellQt::Interface)
  find_package(LayerShellQt6 CONFIG QUIET)
endif()
if(NOT TARGET LayerShellQt::Interface)
  message(FATAL_ERROR
    "LayerShellQt development files are required. Install the LayerShellQt "
    "development package for your distribution, then rebuild.")
endif()

add_library(jarvis_layershell SHARED layershell_helper.cpp)
target_link_libraries(jarvis_layershell PRIVATE Qt6::Gui LayerShellQt::Interface)

# Optional input-region helper (true click-through on Wayland).
# Requires QtWaylandClient private headers and wayland-client; the build script
# falls back to g++ if CMake cannot provide the private include paths.
find_package(PkgConfig REQUIRED)
pkg_check_modules(WAYLAND_CLIENT QUIET wayland-client)
if(WAYLAND_CLIENT_FOUND)
    add_library(jarvis_layershell_input SHARED layershell_input_region.cpp)
    target_link_libraries(jarvis_layershell_input PRIVATE
        Qt6::Gui Qt6::WaylandClient LayerShellQt::Interface ${WAYLAND_CLIENT_LIBRARIES})
    target_include_directories(jarvis_layershell_input PRIVATE
        ${WAYLAND_CLIENT_INCLUDE_DIRS}
        ${CMAKE_CURRENT_SOURCE_DIR}/../../../build/layershell_helper/input)
    set_target_properties(jarvis_layershell_input PROPERTIES
        OUTPUT_NAME jarvis_layershell
        LIBRARY_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/input")
endif()

set_target_properties(jarvis_layershell PROPERTIES
  OUTPUT_NAME jarvis_layershell
  LIBRARY_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}"
  VERSION 1.0.0
  SOVERSION 1
)
