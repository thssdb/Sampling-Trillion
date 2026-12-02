set(ALP_SOURCE_DIR "" CACHE PATH "Path to the CWIDA/ALP source tree at revision 31ca0ed11c93c99d3f5b5c30e01a3e1c3832d3ce")
if(NOT EXISTS "${ALP_SOURCE_DIR}/include/alp.hpp")
  message(FATAL_ERROR "Set ALP_SOURCE_DIR to the pinned upstream CWIDA/ALP source tree (see the repository README).")
endif()
find_package(Python3 REQUIRED COMPONENTS Interpreter)
set(alp_include "${CMAKE_CURRENT_BINARY_DIR}/binary32-include")
set(alp_kernels
  "${ALP_SOURCE_DIR}/src/fastlanes_ffor.cpp"
  "${ALP_SOURCE_DIR}/src/fastlanes_unffor.cpp"
  "${ALP_SOURCE_DIR}/src/fastlanes_generated_ffor.cpp"
  "${ALP_SOURCE_DIR}/src/fastlanes_generated_unffor.cpp"
)
file(GLOB_RECURSE alp_original_headers CONFIGURE_DEPENDS "${ALP_SOURCE_DIR}/include/*")
add_custom_command(OUTPUT "${alp_include}/alp_f32_build_id.hpp"
  COMMAND "${Python3_EXECUTABLE}" "${CMAKE_CURRENT_SOURCE_DIR}/alp_f32_headers.py"
          "${ALP_SOURCE_DIR}/include" "${alp_include}"
  DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/alp_f32_headers.py" ${alp_original_headers} ${alp_kernels}
  VERBATIM
)
add_library(fast-page-alp STATIC
  alp_window_pages.cpp ${alp_kernels} "${alp_include}/alp_f32_build_id.hpp"
)
set_target_properties(fast-page-alp PROPERTIES POSITION_INDEPENDENT_CODE ON)
target_compile_features(fast-page-alp PRIVATE cxx_std_20)
target_include_directories(fast-page-alp PRIVATE "${alp_include}")
target_compile_options(fast-page-alp PRIVATE -fno-strict-aliasing -ffp-contract=off)
if(FAST_PAGE_AVX2)
  target_compile_options(fast-page-alp PRIVATE -mavx2)
endif()
