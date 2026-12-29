cmake_minimum_required(VERSION 3.24)
project(jarvis_reactor_effect LANGUAGES CXX)

# KWin 6.8 headers require C++20 (operator<=> / defaulted comparisons).
set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(BUILD_SHARED_LIBS ON)

option(JARVIS_KWIN_FORCE_MANUAL
    "Build the minimal module fallback (no embedded Qt plugin metadata)" OFF)

find_package(ECM 6.0 QUIET)
if(NOT JARVIS_KWIN_FORCE_MANUAL AND ECM_FOUND)
    # Full KDE/KWin build: KWin looks for C++ effects in Qt's plugin directory
    # (<qt plugin dir>/kwin/effects/plugins), not in a KPackage contents/code.
    list(APPEND CMAKE_MODULE_PATH ${ECM_MODULE_PATH})
    include(KDEInstallDirs)
    set(KDE_INSTALL_PLUGINDIR "${KDE_INSTALL_LIBDIR}/qt6/plugins")
    find_package(Qt6 6.6 REQUIRED COMPONENTS Core Gui Widgets DBus)
    find_package(KF6CoreAddons REQUIRED)
    find_package(KWin 6.8 REQUIRED)
    # AUTOMOC must see the KWIN_EFFECT_FACTORY macros so it generates the Qt
    # plugin metadata (.note.qt.metadata) and the factory registration.
    set(CMAKE_AUTOMOC ON)
    set(CMAKE_AUTOMOC_MACRO_NAMES
        ${CMAKE_AUTOMOC_MACRO_NAMES}
        KWIN_EFFECT_FACTORY
        KWIN_EFFECT_FACTORY_SUPPORTED
        KWIN_EFFECT_FACTORY_ENABLED
        KWIN_EFFECT_FACTORY_SUPPORTED_ENABLED
    )
    set(CMAKE_LIBRARY_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/plugins)
    kcoreaddons_add_plugin(jarvis_reactor_effect
        SOURCES jarvis_reactor_effect.cpp metadata.json
        INSTALL_NAMESPACE "kwin/effects/plugins")
    target_compile_definitions(jarvis_reactor_effect PRIVATE JARVIS_KWIN_AUTOMOC)
    set_target_properties(jarvis_reactor_effect PROPERTIES
        PREFIX ""
        OUTPUT_NAME "jarvis-reactor")
    set(_jarvis_plugin_target jarvis_reactor_effect)
    target_link_libraries(${_jarvis_plugin_target} PRIVATE
        KWin::kwin Qt6::Core Qt6::Gui Qt6::Qml KF6::CoreAddons KF6::ConfigCore)
else()
    # Manual/smoke-test fallback: build a normal Qt module with the KWin
    # headers/library directly. It has no AUTOMOC/metadata generation and no
    # embedded .note.qt.metadata/factory; the install script warns that it is
    # not KWin-loadable. The full path above is required for the real plugin.
    find_package(Qt6 REQUIRED COMPONENTS Core Gui Qml)
    find_package(KF6CoreAddons REQUIRED)
    find_package(KF6Config REQUIRED)
    find_path(KWIN_ROOT_INCLUDE_DIR kwin/effect/effect.h
        PATHS /usr/include /run/host/usr/include)
    find_path(KWIN_PLATFORM_INCLUDE_DIR effect/effect.h
        PATHS /usr/include/kwin /run/host/usr/include/kwin)
    find_library(KWIN_LIBRARY NAMES kwin
        PATHS /usr/lib /usr/lib64 /run/host/usr/lib /run/host/usr/lib64)
    if(NOT KWIN_ROOT_INCLUDE_DIR OR NOT KWIN_PLATFORM_INCLUDE_DIR OR NOT KWIN_LIBRARY)
        message(FATAL_ERROR "KWin development files not found; install kwin and kf6-kcoreaddons development packages")
    endif()
    add_library(jarvis_reactor_effect MODULE jarvis_reactor_effect.cpp)
    target_compile_definitions(jarvis_reactor_effect PRIVATE
        KPLUGINFACTORY_PLUGIN_CLASS_INTERNAL_NAME=jarvis_reactor_effect_factory)
    target_include_directories(jarvis_reactor_effect PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}
        ${KWIN_ROOT_INCLUDE_DIR}
        ${KWIN_PLATFORM_INCLUDE_DIR})
    target_link_libraries(jarvis_reactor_effect PRIVATE
        ${KWIN_LIBRARY} Qt6::Core Qt6::Gui Qt6::Qml
        KF6::CoreAddons KF6::ConfigCore)
    set_target_properties(jarvis_reactor_effect PROPERTIES
        PREFIX "" OUTPUT_NAME "jarvis-reactor")
    set(_jarvis_plugin_target jarvis_reactor_effect)
endif()

# The full build embeds metadata.json through KWIN_EFFECT_FACTORY; keep a
# copy next to the binary for packaging/reference. The embedded copy is what
# KWin loads. The manual fallback does not embed metadata.
configure_file(metadata.json ${CMAKE_CURRENT_BINARY_DIR}/metadata.json @ONLY)
