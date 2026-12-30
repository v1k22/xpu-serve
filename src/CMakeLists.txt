# Each area is a static library whose sources are globbed from its directory, so adding a file never needs a
# CMakeLists edit. Public headers are included as "area/file.h" from src/.

function(xs_add_library name)
  cmake_parse_arguments(ARG "" "" "DIRS;DEPS" ${ARGN})
  set(srcs)
  foreach(d ${ARG_DIRS})
    file(GLOB_RECURSE found CONFIGURE_DEPENDS ${CMAKE_CURRENT_SOURCE_DIR}/${d}/*.cpp)
    list(APPEND srcs ${found})
  endforeach()
  if(srcs)
    add_library(${name} STATIC ${srcs})
    target_include_directories(${name} PUBLIC ${CMAKE_CURRENT_SOURCE_DIR})
    target_link_libraries(${name} PUBLIC ${ARG_DEPS} PRIVATE xs_warnings)
  else()
    add_library(${name} INTERFACE)
    target_include_directories(${name} INTERFACE ${CMAKE_CURRENT_SOURCE_DIR})
    target_link_libraries(${name} INTERFACE ${ARG_DEPS})
  endif()
endfunction()

# Core: utilities, host tensors, safetensors I/O, images, audio, the step graph, model code and the engine.
xs_add_library(xs_core DIRS util tensor io image audio graph quant models engine
               DEPS xs_json xs_stb_image xs_dr_libs xs_ggml_tables Threads::Threads ${CMAKE_DL_LIBS})
# The backend interface's own code (backend/backend.h), which every backend builds on.
target_sources(xs_core PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/backend/session.cpp)
# GPTQ's linear algebra and TinyASR's TDT joiner: a * b + c as one fused multiply-add, which their AVX-512/AVX2 paths
# are written for.
set_source_files_properties(quant/linalg.cpp models/tiny_asr/tiny_asr_decode.cpp
                            PROPERTIES COMPILE_OPTIONS "-ffp-contract=fast")

xs_add_library(xs_tokenizer DIRS tokenizer DEPS xs_core)

# Grammars over bytes, JSON Schema compiled into them, and the tokens of a vocabulary a grammar allows next.
xs_add_library(xs_grammar DIRS grammar DEPS xs_core)

set(xs_chat_deps xs_core xs_tokenizer)
if(TARGET xs_jinja)
  list(APPEND xs_chat_deps xs_jinja)
endif()
xs_add_library(xs_chat DIRS chat DEPS ${xs_chat_deps})

xs_add_library(xs_backend_cpu DIRS backend/cpu_ref DEPS xs_core)

# A model's layers split across devices: a session per device behind one Session, over any backend.
xs_add_library(xs_backend_split DIRS backend/split DEPS xs_core)

if(XS_WITH_SYCL)
  xs_add_library(xs_backend_sycl DIRS backend/sycl DEPS xs_core)
  set(xs_sycl_flags -fsycl)
  if(XS_SYCL_TARGETS)
    list(APPEND xs_sycl_flags -fsycl-targets=${XS_SYCL_TARGETS})
  endif()
  target_compile_options(xs_backend_sycl PRIVATE ${xs_sycl_flags})
  # Executables that link the backend need the SYCL device link step.
  target_link_options(xs_backend_sycl INTERFACE ${xs_sycl_flags})
  # The ESIMD kernels (attention/sycl_paged_attention.cpp) run with 256 registers a thread. Compiled ahead of time,
  # an ESIMD kernel does not get the grf_size<256> property it carries (oneAPI 2025.3 and 2026.2), so each target's
  # device link asks for it; that option leaves the SIMT kernels' register files as their properties set them. A JIT
  # build applies the property.
  if(XS_SYCL_TARGETS)
    string(REPLACE "," ";" xs_sycl_target_list "${XS_SYCL_TARGETS}")
    foreach(target ${xs_sycl_target_list})
      target_link_options(xs_backend_sycl INTERFACE "SHELL:-Xsycl-target-backend=${target} \"-options -doubleGRF\"")
    endforeach()
  endif()
  target_link_libraries(xs_backend_sycl PRIVATE MKL::MKL_SYCL::BLAS)
endif()

# Backend registry: the one place that knows which backends were compiled in.
add_library(xs_backends STATIC backend/registry.cpp)
target_include_directories(xs_backends PUBLIC ${CMAKE_CURRENT_SOURCE_DIR})
target_link_libraries(xs_backends PUBLIC xs_core xs_backend_cpu xs_backend_split PRIVATE xs_warnings)
if(XS_WITH_SYCL)
  target_link_libraries(xs_backends PUBLIC xs_backend_sycl)
  target_compile_definitions(xs_backends PRIVATE XS_HAVE_SYCL=1)
endif()

# The policy runtime: a robot policy, its tokenizer and its compiled programs on one device.
xs_add_library(xs_policy DIRS policy DEPS xs_core xs_backends xs_tokenizer)

# The decision runtime: a decision model, its tokenizer and chat template, and its compiled programs on one device.
xs_add_library(xs_decision DIRS decision DEPS xs_core xs_backends xs_tokenizer xs_chat)

# The embedding runtime: an embedding model's encoder compiled on one device, and the tokenizer for text.
xs_add_library(xs_embedding DIRS embedding DEPS xs_core xs_backends xs_tokenizer)

# The image runtime: a text-to-image pipeline's compiled programs (text encoder, denoiser, decoder) and its tokenizer.
xs_add_library(xs_imagegen DIRS imagegen DEPS xs_core xs_backends xs_tokenizer)

# The speech runtime: a text-to-speech model's compiled programs (backbone, code predictor, codec) and its tokenizer.
xs_add_library(xs_speech DIRS speech DEPS xs_core xs_backends xs_tokenizer)

xs_add_library(xs_server DIRS server DEPS xs_core xs_tokenizer xs_chat xs_grammar xs_policy xs_decision xs_embedding
               xs_imagegen xs_speech xs_httplib)

# `convert`: checkpoint -> pack; AWQ and GPTQ calibration runs the model on a backend and renders its built-in
# conversations through the model's chat template.
xs_add_library(xs_convert DIRS convert DEPS xs_core xs_backends xs_tokenizer xs_chat)

# `perplexity`: a language model's perplexity over a text, and its distance from a base run's (a pack against its
# checkpoint).
xs_add_library(xs_eval DIRS eval DEPS xs_core xs_backends)

# `--hf`: models downloaded from the Hugging Face Hub into its cache, GGUF files imported into packs.
xs_add_library(xs_hub DIRS hub DEPS xs_core xs_convert xs_httplib OpenSSL::Crypto)

# The InferenceService that ties model, backend, tokenizer and chat template together.
xs_add_library(xs_service DIRS service DEPS xs_core xs_backends xs_tokenizer xs_chat)

add_executable(xpu-serve cli/main.cpp)
file(GLOB xs_cli_extra CONFIGURE_DEPENDS ${CMAKE_CURRENT_SOURCE_DIR}/cli/*.cpp)
list(REMOVE_ITEM xs_cli_extra ${CMAKE_CURRENT_SOURCE_DIR}/cli/main.cpp)
target_sources(xpu-serve PRIVATE ${xs_cli_extra})
target_link_libraries(xpu-serve PRIVATE xs_service xs_server xs_convert xs_hub xs_policy xs_decision xs_embedding
                                        xs_speech xs_eval xs_warnings)
target_compile_definitions(xpu-serve PRIVATE XS_VERSION="${PROJECT_VERSION}")

# `cmake --install build --prefix <dir>` puts the binary in <dir>/bin. It finds the oneAPI runtime as the build-tree
# binary does: through the environment setvars.sh sets.
include(GNUInstallDirs)
install(TARGETS xpu-serve RUNTIME DESTINATION ${CMAKE_INSTALL_BINDIR})
