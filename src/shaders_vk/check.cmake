# Optional: "check-vk-shaders" fails when a committed SPIR-V header is out of date.
find_package(Python3 COMPONENTS Interpreter)
if (Python3_Interpreter_FOUND)
    add_custom_target(check-vk-shaders
        COMMAND Python3::Interpreter ${CMAKE_CURRENT_LIST_DIR}/build_shaders.py check VERBATIM)
endif()
