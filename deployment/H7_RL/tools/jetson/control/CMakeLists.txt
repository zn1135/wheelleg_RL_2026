cmake_minimum_required(VERSION 3.16)
project(jetson_control LANGUAGES CXX)

set(ROOT "${CMAKE_CURRENT_LIST_DIR}/../../..")
file(GLOB_RECURSE HEADERS CONFIGURE_DEPENDS "${ROOT}/imcalib/*.h")
foreach(header IN LISTS HEADERS)
    get_filename_component(directory "${header}" DIRECTORY)
    list(APPEND INCLUDE_DIRS "${directory}")
endforeach()
list(REMOVE_DUPLICATES INCLUDE_DIRS)

file(GLOB PORTABLE_CONTROL CONFIGURE_DEPENDS
    "${ROOT}/imcalib/Algorithm/lqr/*.c"
    "${ROOT}/imcalib/Algorithm/rl/*.c"
    "${ROOT}/imcalib/Algorithm/compensation/*.c")

set(SHARED_SOURCES
    ${PORTABLE_CONTROL}
    "${ROOT}/imcalib/config/machine_config.c"
    "${ROOT}/imcalib/Algorithm/estimation/Attitude_Algorithm.c"
    "${ROOT}/imcalib/Algorithm/estimation/pitch_world.c"
    "${ROOT}/imcalib/Algorithm/estimation/leg_solver.c"
    "${ROOT}/imcalib/common/arm_sin_f32.c"
    "${ROOT}/imcalib/common/arm_cos_f32.c"
    "${ROOT}/imcalib/common/arm_sin_table_f32.c"
    "${ROOT}/imcalib/common/pid.c"
    "${ROOT}/imcalib/common/simple-function.c"
    "${ROOT}/imcalib/task/service/rc_command.c")
set_source_files_properties(${SHARED_SOURCES} PROPERTIES LANGUAGE CXX)
add_library(jetson_feedback STATIC feedback.cpp control_input.cpp rl_control.cpp ${SHARED_SOURCES})
target_include_directories(jetson_feedback PUBLIC ${INCLUDE_DIRS} PRIVATE
    "${ROOT}/Drivers/CMSIS/Include" "${ROOT}/Drivers/CMSIS/DSP/Include")
target_compile_features(jetson_feedback PUBLIC cxx_std_20)
target_compile_options(jetson_feedback PRIVATE -ffp-contract=off)
target_compile_definitions(jetson_feedback PRIVATE __PROGRAM_START=_start)
add_executable(jetson_rl_replay rl_replay.cpp)
target_link_libraries(jetson_rl_replay PRIVATE jetson_feedback)
add_executable(jetson_rl_pd_check rl_pd_check.cpp)
target_link_libraries(jetson_rl_pd_check PRIVATE jetson_feedback)

option(JETSON_CONTROL_TENSORRT "Build the TensorRT policy adapter" OFF)
if(JETSON_CONTROL_TENSORRT)
    find_package(CUDAToolkit REQUIRED)
    find_path(TENSORRT_INCLUDE NvInfer.h PATH_SUFFIXES aarch64-linux-gnu REQUIRED)
    find_library(TENSORRT_LIBRARY nvinfer REQUIRED)
    find_library(ONNX_LIBRARY nvonnxparser REQUIRED)
    set(INFERENCE_DIR "${ROOT}/RL_Jetson_Nona/rl-ynzz_33/policy6838-stage/deployment/jetson_rl/src")
    add_library(jetson_policy STATIC tensorrt_policy.cpp "${INFERENCE_DIR}/inference.cpp")
    target_include_directories(jetson_policy PRIVATE "${INFERENCE_DIR}" "${TENSORRT_INCLUDE}")
    # Compatibility symbol used only by the older observation helper in policy.hpp.
    target_compile_definitions(jetson_policy PRIVATE JRL_TRACKING=16u JRL_CONTRACT=1767902u)
    target_link_libraries(jetson_policy PUBLIC jetson_feedback PRIVATE
        "${TENSORRT_LIBRARY}" "${ONNX_LIBRARY}" CUDA::cudart)
    add_executable(jetson_policy_check policy_check.cpp)
    target_link_libraries(jetson_policy_check PRIVATE jetson_policy)
    add_executable(jetson_rl_shadow rl_shadow.cpp)
    target_link_libraries(jetson_rl_shadow PRIVATE jetson_policy)
    find_package(Threads REQUIRED)
    add_executable(jetson_rl_with_shadow "${INFERENCE_DIR}/main.cpp" shadow_worker.cpp)
    target_include_directories(jetson_rl_with_shadow PRIVATE
        "${INFERENCE_DIR}/../../H7_RL_ros/imcalib/common" "${CMAKE_CURRENT_LIST_DIR}")
    # Worker uses the active H7 protocol, while the daemon uses its deployment protocol.
    set_source_files_properties(shadow_worker.cpp PROPERTIES COMPILE_OPTIONS
        "-I${ROOT}/imcalib/common/inc")
    target_compile_definitions(jetson_rl_with_shadow PRIVATE JRL_WITH_CONTROL_SHADOW)
    target_link_libraries(jetson_rl_with_shadow PRIVATE jetson_policy Threads::Threads)
endif()
