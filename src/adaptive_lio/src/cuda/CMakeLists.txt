add_library(adaptive_lio.cuda STATIC
  cuda_kernels.cu
)

target_link_libraries(adaptive_lio.cuda PUBLIC CUDA::cudart)

target_include_directories(adaptive_lio.cuda PUBLIC
  ${CMAKE_CURRENT_SOURCE_DIR}/..
)

target_compile_options(adaptive_lio.cuda PRIVATE
  $<$<COMPILE_LANGUAGE:CUDA>:--expt-relaxed-constexpr>
)
