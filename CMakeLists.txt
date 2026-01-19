# Written by Leon Tolksdorf, 2025. Please refer to: 

# @article{RiskEstimation,
#   title   = {Risk Estimation For Automated Driving},
#   author  = {Tolksdorf, Leon and and Bauernfeind, Jonas and Tejada, Arturo and Birkner, Christian and van de Wouw, Nathan},
#   journal = {arXiv preprint},
#   year    = {2026}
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
    intersections.cpp
    python_wrapper.cpp
)

include_directories(include)

target_link_libraries(${PROJECT_NAME}
    PUBLIC
    casadi)

target_include_directories(${PROJECT_NAME} PRIVATE include)

add_executable(cpp_testbench.out cpp_testbench.cpp)

target_link_libraries(cpp_testbench.out ${PROJECT_NAME})

set_target_properties(cpp_testbench.out PROPERTIES 
    BUILD_RPATH $ORIGIN
    INSTALL_RPATH $ORIGIN
)
