# Written by Leon Tolksdorf, 2025. Please refer to: 

# @article{RiskEstimation,
#   title   = {Risk Estimation For Automated Driving},
#   author  = {Tolksdorf, Leon and and Bauernfeind, Jonas and Tejada, Arturo and Birkner, Christian and van de Wouw, Nathan},
#   journal = {arXiv preprint},
#   year    = {2025}
# }

cmake_minimum_required(VERSION 3.16 FATAL_ERROR)
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

project(_risk_function)

set(${PROJECT_NAME}.out CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

add_library(${PROJECT_NAME} SHARED 
    side_functions.cpp
    risk_function_core.cpp
    collision_and_severity.cpp
    python_wrapper.cpp
    parse_test_cases.cpp
    Monte_Carlo_sampling.cpp
)
include_directories(include)

target_link_libraries(${PROJECT_NAME}
    PUBLIC
    casadi)

target_include_directories(${PROJECT_NAME} PRIVATE include)

add_executable(testbench_ablation_study.out testbench_ablation_study.cpp)
add_executable(testbench_severity_cases.out testbench_severity_cases.cpp)
add_executable(testbench_single_eval.out testbench_single_eval.cpp)
add_executable(testbench_timing.out testbench_timing.cpp)
add_executable(testbench_timing_risk_init.out testbench_timing_risk_init.cpp)

target_link_libraries(testbench_ablation_study.out ${PROJECT_NAME})
target_link_libraries(testbench_severity_cases.out ${PROJECT_NAME})
target_link_libraries(testbench_single_eval.out ${PROJECT_NAME})
target_link_libraries(testbench_timing.out ${PROJECT_NAME})
target_link_libraries(testbench_timing_risk_init.out ${PROJECT_NAME})


#uncomment if a testbench does have additional header files
#target_include_directories(testbench.out PRIVATE include)

set_target_properties(testbench_severity_cases.out PROPERTIES 
    BUILD_RPATH $ORIGIN
    INSTALL_RPATH $ORIGIN
)
set_target_properties(testbench_single_eval.out PROPERTIES 
    BUILD_RPATH $ORIGIN
    INSTALL_RPATH $ORIGIN
)