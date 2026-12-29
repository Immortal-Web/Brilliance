# engram_graft -- the DeepSeek-V4.1 Layer-1 Engram graft for Muse Glimmer 1.5, as a plugin home of its own.
#
# Like plugin/looper, this builds a second plugin home, <build>/radiance_home_engram
# (share\radiance-engram in a package), holding:
#
#   kernels/engram_graft.dll          the graft's three ops (eg_plugin.cpp): a device stage, the host
#                                     rows op (eg_core.cpp) and the device gate (eg_gate.hip);
#   architectures/museglimmer_ktq.dll museglimmer_ktq built from the same source with
#                                     MUSE_ENGRAM_GRAFT=1: its `engram-graft` / `engram-alpha` model
#                                     options and the graft between layer 0 and layer 1.
#
# Put first on the radiance-home search path (<engram home>;<stock home>), its museglimmer_ktq shadows
# the stock one by file name and engram_graft joins the kernel set (BRILLIANCE_SERVER_KERNELS must name
# it). Without MUSE_ENGRAM_GRAFT the architecture source compiles to its stock text; a server started
# without this home loads exactly the stock plugins. With the home but no `engram-graft` option the
# architecture issues the stock graph.
#
# The donor tokenizer is the engine's own (core/text), compiled into the plugin with the shim that
# stands in for the core's logging and file helpers (eg_shim.cpp), as tests/CMakeLists.txt's
# no-core tokenizer test does.
set(RAD_PLUGIN_OUT ${CMAKE_BINARY_DIR}/radiance_home_engram)
set(RAD_PLUGIN_INSTALL_HOME ${CMAKE_INSTALL_DATADIR}/radiance-engram)
file(MAKE_DIRECTORY ${RAD_PLUGIN_OUT}/kernels ${RAD_PLUGIN_OUT}/architectures)

set(EG_DIR ${CMAKE_CURRENT_SOURCE_DIR})
set(EG_ROOT ${CMAKE_CURRENT_SOURCE_DIR}/../..)
file(GLOB EG_TOKENIZER CONFIGURE_DEPENDS
     ${EG_ROOT}/core/text/tokenizer*.cpp ${EG_ROOT}/core/text/unicode_norm*.cpp)
set(EG_CORE_SRC ${EG_DIR}/eg_core.cpp ${EG_DIR}/eg_shim.cpp ${EG_TOKENIZER} ${EG_ROOT}/core/text/gguf.cpp)
set(EG_INCLUDES ${EG_ROOT}/core ${EG_ROOT}/vendor ${EG_DIR})
set(EG_LIBS rad_vendor_llama rad_json rad_simd)

if(RAD_HIP_FOUND)
  rad_plugin_gpu_targets(EG_GPU_TARGETS "^gfx")
endif()
if(NOT RAD_HIP_FOUND OR NOT EG_GPU_TARGETS)
  message(STATUS "engram_graft: no device build here -- the host rows only")
  rad_add_plugin(engram_graft kernels SOURCES ${EG_CORE_SRC} ${EG_DIR}/eg_plugin.cpp
                 INCLUDES ${EG_INCLUDES} LIBS ${EG_LIBS})
else()
  rad_add_plugin(engram_graft kernels SOURCES ${EG_CORE_SRC} ${EG_DIR}/eg_plugin.cpp
                 HIP_SOURCES ${EG_DIR}/eg_gate.hip GPU_TARGETS ${EG_GPU_TARGETS}
                 INCLUDES ${EG_INCLUDES} LIBS ${EG_LIBS})
  string(JOIN "," EG_BUILD_TARGET ${EG_GPU_TARGETS})
  target_compile_definitions(engram_graft PRIVATE EG_WITH_DEVICE=1 EG_BUILD_TARGET="${EG_BUILD_TARGET}")
endif()
target_compile_features(engram_graft PRIVATE cxx_std_20)
# The host twins round as the device does: no FMA contraction.
target_compile_options(engram_graft PRIVATE $<$<COMPILE_LANGUAGE:CXX>:-ffp-contract=off>)

# museglimmer_ktq with the graft compiled in: target museglimmer_ktq_engram, file museglimmer_ktq.dll, so it
# shadows the stock plugin from this home.
set(EG_MUSE ${EG_ROOT}/plugin/ktq/plugins/museglimmer_ktq)
rad_add_plugin(museglimmer_ktq_engram architectures
               SOURCES ${EG_MUSE}/museglimmer_ktq.cpp INCLUDES ${EG_MUSE} LIBS ktq_arch_common)
set_target_properties(museglimmer_ktq_engram PROPERTIES OUTPUT_NAME museglimmer_ktq)
target_compile_definitions(museglimmer_ktq_engram PRIVATE MUSE_ENGRAM_GRAFT=1)
add_custom_target(radiance_home_engram ALL DEPENDS engram_graft museglimmer_ktq_engram)

# Tests, built on demand only (EXCLUDE_FROM_ALL): `win\build.ps1 -Target eg_core_test,eg_gate_test`.
# eg_core_test checks the host half against the Python reference's vectors (engram-work/vec);
# eg_gate_test runs the device gate against them on the card.
add_executable(eg_core_test EXCLUDE_FROM_ALL ${EG_DIR}/tests/eg_core_test.cpp ${EG_CORE_SRC})
target_include_directories(eg_core_test PRIVATE ${EG_INCLUDES})
target_link_libraries(eg_core_test PRIVATE radiance::abi ${EG_LIBS})
target_compile_features(eg_core_test PRIVATE cxx_std_20)
target_compile_options(eg_core_test PRIVATE -ffp-contract=off)
set_target_properties(eg_core_test PROPERTIES RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/bin)

if(RAD_HIP_FOUND AND EG_GPU_TARGETS)
  add_executable(eg_gate_test EXCLUDE_FROM_ALL ${EG_DIR}/tests/eg_gate_test.cpp ${EG_DIR}/eg_gate.hip)
  set_source_files_properties(${EG_DIR}/eg_gate.hip PROPERTIES LANGUAGE HIP)
  target_include_directories(eg_gate_test PRIVATE ${EG_INCLUDES} "${RAD_HIP_INCLUDE}")
  target_link_libraries(eg_gate_test PRIVATE radiance::abi)
  target_compile_features(eg_gate_test PRIVATE cxx_std_20)
  target_compile_options(eg_gate_test PRIVATE $<$<COMPILE_LANGUAGE:CXX>:-ffp-contract=off>)
  rad_hipify(eg_gate_test ${EG_GPU_TARGETS})
  set_target_properties(eg_gate_test PROPERTIES RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/bin)
endif()
