# Opt-in live xpu-serve reference runners for Kernel Lab (-DXS_BUILD_KERNEL_LAB=ON).
# Automatically creates `xs_klab_ref_<kernel_id>` for every kernel with a `ref_xpu_serve.cpp` adapter.
# These executables are strictly for trusted live baseline calibration; untrusted LLM candidates
# are NEVER linked against `xs_backend_sycl`.

file(GLOB klab_adapters CONFIGURE_DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/kernels/*/ref_xpu_serve.cpp")

foreach(adapter ${klab_adapters})
  get_filename_component(kdir "${adapter}" DIRECTORY)
  get_filename_component(kid "${kdir}" NAME)
  set(tgt "xs_klab_ref_${kid}")
  add_executable(${tgt} "${kdir}/harness.cpp" "${adapter}")
  target_include_directories(${tgt} PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/common" "${kdir}")
  target_compile_options(${tgt} PRIVATE -fsycl -O2)
  target_link_libraries(${tgt} PRIVATE xs_backend_sycl)
endforeach()
