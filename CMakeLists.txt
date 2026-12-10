cmake_minimum_required(VERSION 3.24)
project(ForgeUltimate LANGUAGES C CXX)
set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_POLICY_VERSION_MINIMUM 3.5)

include(FetchContent)

# Windows: static C runtime everywhere so shipped executables need no VC++ redistributable
set(CMAKE_MSVC_RUNTIME_LIBRARY "MultiThreaded$<$<CONFIG:Debug>:Debug>")
set(USE_STATIC_MSVC_RUNTIME_LIBRARY ON CACHE BOOL "" FORCE)
set(CURL_STATIC_CRT ON CACHE BOOL "" FORCE)
set(BUILD_SHARED_LIBS OFF CACHE BOOL "" FORCE)

# ============================================================================
# Third-Party Dependencies (100% Permissive: Apache-2.0 / MIT / BSL-1.0 / Zlib)
# ============================================================================
set(MANIFOLD_TEST OFF CACHE BOOL "" FORCE)
set(MANIFOLD_PYBIND OFF CACHE BOOL "" FORCE)
set(MANIFOLD_CBIND OFF CACHE BOOL "" FORCE)
set(MANIFOLD_CROSS_SECTION ON CACHE BOOL "" FORCE)
set(MANIFOLD_CROSS_SECTION_BACKEND clipper2 CACHE STRING "" FORCE)
set(MANIFOLD_PAR OFF CACHE BOOL "" FORCE)
set(MANIFOLD_EXPORT OFF CACHE BOOL "" FORCE)
FetchContent_Declare(manifold GIT_REPOSITORY https://github.com/elalish/manifold.git GIT_TAG 32271a1a999ce721ffaf5ab10e9746ceeb696547 GIT_SHALLOW FALSE)
FetchContent_Declare(json URL https://github.com/nlohmann/json/releases/download/v3.11.3/json.tar.xz DOWNLOAD_EXTRACT_TIMESTAMP TRUE)
FetchContent_Declare(cgltf GIT_REPOSITORY https://github.com/jkuhlmann/cgltf.git GIT_TAG bbeb5b0b070ddacddac6852fb72143eb68454937)

set(TARGET_UNIT_TESTS OFF CACHE BOOL "" FORCE)
set(TARGET_HELLO_WORLD OFF CACHE BOOL "" FORCE)
set(TARGET_PERFORMANCE_TEST OFF CACHE BOOL "" FORCE)
set(TARGET_SAMPLES OFF CACHE BOOL "" FORCE)
set(TARGET_VIEWER OFF CACHE BOOL "" FORCE)
set(OVERRIDE_CXX_FLAGS OFF CACHE BOOL "" FORCE)
set(INTERPROCEDURAL_OPTIMIZATION OFF CACHE BOOL "" FORCE)
set(USE_ASSERTS OFF CACHE BOOL "" FORCE)
set(CPP_RTTI_ENABLED ON CACHE BOOL "" FORCE)
set(CPP_EXCEPTIONS_ENABLED ON CACHE BOOL "" FORCE)
set(ENABLE_OBJECT_STREAM OFF CACHE BOOL "" FORCE)
set(DEBUG_RENDERER_IN_DEBUG_AND_RELEASE OFF CACHE BOOL "" FORCE)
set(PROFILER_IN_DEBUG_AND_RELEASE OFF CACHE BOOL "" FORCE)
FetchContent_Declare(jolt GIT_REPOSITORY https://github.com/jrouwe/JoltPhysics.git GIT_TAG a63aa3b8e24cf95f3fab2613f9a3015b164ef62c SOURCE_SUBDIR Build GIT_SHALLOW TRUE)

set(MESHOPT_BUILD_DEMO OFF CACHE BOOL "" FORCE)
set(MESHOPT_BUILD_GLTFPACK OFF CACHE BOOL "" FORCE)
set(MESHOPT_BUILD_SHARED_LIBS OFF CACHE BOOL "" FORCE)
FetchContent_Declare(meshoptimizer GIT_REPOSITORY https://github.com/zeux/meshoptimizer.git GIT_TAG 4affad044571506a5724c9a6f15424f43e86f731 GIT_SHALLOW TRUE)

FetchContent_Declare(forge_ufbx
  URL "https://codeload.github.com/ufbx/ufbx/tar.gz/26a482ae66871d7de36eb722aa060bce95bce274"
  URL_HASH SHA256=18d5a7849378e3fe247b0df67cf845cb593c73172cbac0de99b5aba130542667
  DOWNLOAD_EXTRACT_TIMESTAMP TRUE
  SOURCE_SUBDIR no-upstream-cmake)
FetchContent_Declare(xatlas GIT_REPOSITORY https://github.com/jpcy/xatlas.git GIT_TAG f700c7790aaa030e794b52ba7791a05c085faf0c)

FetchContent_MakeAvailable(manifold json cgltf jolt meshoptimizer forge_ufbx xatlas)

if(NOT APPLE)
  FetchContent_Declare(stb GIT_REPOSITORY https://github.com/nothings/stb.git GIT_TAG f58f558c120e9b32c217290b80bad1a0729fbb2c)
  FetchContent_MakeAvailable(stb)
endif()

find_package(CURL QUIET)
if(NOT CURL_FOUND)
  set(BUILD_CURL_EXE OFF CACHE BOOL "" FORCE)
  set(CURL_USE_SCHANNEL ON CACHE BOOL "" FORCE)
  set(CURL_USE_LIBPSL OFF CACHE BOOL "" FORCE)
  set(CURL_USE_LIBSSH2 OFF CACHE BOOL "" FORCE)
  set(BUILD_TESTING OFF CACHE BOOL "" FORCE)
  set(CURL_ZLIB OFF CACHE BOOL "" FORCE)
  set(CURL_BROTLI OFF CACHE BOOL "" FORCE)
  set(CURL_ZSTD OFF CACHE BOOL "" FORCE)
  set(USE_NGHTTP2 OFF CACHE BOOL "" FORCE)
  set(USE_LIBIDN2 OFF CACHE BOOL "" FORCE)
  FetchContent_Declare(curl URL https://github.com/curl/curl/releases/download/curl-8_11_1/curl-8.11.1.tar.xz DOWNLOAD_EXTRACT_TIMESTAMP TRUE)
  FetchContent_MakeAvailable(curl)
endif()

find_package(ZLIB QUIET)
if(NOT ZLIB_FOUND)
  set(ZLIB_BUILD_EXAMPLES OFF CACHE BOOL "" FORCE)
  FetchContent_Declare(zlib URL https://github.com/madler/zlib/releases/download/v1.3.1/zlib-1.3.1.tar.xz DOWNLOAD_EXTRACT_TIMESTAMP TRUE)
  FetchContent_MakeAvailable(zlib)
  if(NOT TARGET ZLIB::ZLIB)
    add_library(ZLIB::ZLIB ALIAS zlibstatic)
    target_include_directories(zlibstatic INTERFACE ${zlib_SOURCE_DIR} ${zlib_BINARY_DIR})
  endif()
endif()

add_library(xatlas_lib STATIC "${xatlas_SOURCE_DIR}/source/xatlas/xatlas.cpp")
target_include_directories(xatlas_lib PUBLIC "${xatlas_SOURCE_DIR}/source/xatlas")
target_compile_options(xatlas_lib PRIVATE $<$<NOT:$<CXX_COMPILER_ID:MSVC>>:-Wno-unused-parameter -Wno-sign-compare>)

add_library(forge_ufbx_reader STATIC "${forge_ufbx_SOURCE_DIR}/ufbx.c")
target_include_directories(forge_ufbx_reader PUBLIC "${forge_ufbx_SOURCE_DIR}")

# ============================================================================
# Compiler Warnings & GPU Backends (Metal on Apple, CUDA on Win/Linux)
# ============================================================================
if(MSVC)
  set(FORGE_WARN $<$<COMPILE_LANGUAGE:CXX>:/W3>)
  add_compile_options($<$<COMPILE_LANGUAGE:CXX>:/bigobj> $<$<COMPILE_LANGUAGE:CXX>:/utf-8> $<$<COMPILE_LANGUAGE:CXX>:/EHsc>
                      $<$<COMPILE_LANGUAGE:CXX>:/Zc:__cplusplus> $<$<COMPILE_LANGUAGE:CXX>:/permissive->
                      "$<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=/utf-8,/EHsc,/Zc:__cplusplus>")
  add_compile_definitions(_USE_MATH_DEFINES NOMINMAX _CRT_SECURE_NO_WARNINGS WIN32_LEAN_AND_MEAN)
else()
  set(FORGE_WARN $<$<COMPILE_LANGUAGE:CXX>:-Wall;-Wextra;-Wpedantic>)
endif()

# Open-source default: FORGE_OPTIX=OFF (uses Forge's zero-obligation software/CUDA BVH).
# Opt in with -DFORGE_OPTIX=ON if you accept NVIDIA's OptiX SDK commercial notice terms.
option(FORGE_OPTIX "Opt-in: fetch NVIDIA OptiX headers for RT-core CUDA ray tracing" OFF)

if(APPLE)
  enable_language(OBJCXX)
else()
  include(CheckLanguage)
  check_language(CUDA)
  if(CMAKE_CUDA_COMPILER)
    enable_language(CUDA)
    find_package(CUDAToolkit REQUIRED)
    set(FORGE_CUDA ON)
    set(FORGE_DEFAULT_CUDA_ARCHS "75;86;89")
    if(CMAKE_CUDA_COMPILER_VERSION VERSION_GREATER_EQUAL 12.8)
      set(FORGE_DEFAULT_CUDA_ARCHS "75;86;89;120")
    endif()
    set(FORGE_CUDA_ARCHS "${FORGE_DEFAULT_CUDA_ARCHS}" CACHE STRING "CUDA architectures for Forge GPU kernels")
    set(CMAKE_CUDA_STANDARD 20)
    message(STATUS "Forge CUDA backend enabled: ${CMAKE_CUDA_COMPILER} (archs ${FORGE_CUDA_ARCHS})")
  endif()
endif()

if(PROJECT_IS_TOP_LEVEL)
  enable_testing()
endif()

# ============================================================================
# Unified Public & Internal Include Paths Across the 7 Modular Domains
# ============================================================================
set(FORGE_PUBLIC_INCLUDES
  "${CMAKE_CURRENT_SOURCE_DIR}/core/include"
  "${CMAKE_CURRENT_SOURCE_DIR}/generation/include"
  "${CMAKE_CURRENT_SOURCE_DIR}/inspector/include"
  "${CMAKE_CURRENT_SOURCE_DIR}/topology/include"
  "${CMAKE_CURRENT_SOURCE_DIR}/rigging/include"
  "${CMAKE_CURRENT_SOURCE_DIR}/physics/include"
  "${CMAKE_CURRENT_SOURCE_DIR}/export/include"
)
set(FORGE_PRIVATE_INCLUDES
  "${CMAKE_CURRENT_SOURCE_DIR}/core/internal"
  "${cgltf_SOURCE_DIR}"
  "${forge_ufbx_SOURCE_DIR}"
)
if(NOT APPLE)
  list(APPEND FORGE_PRIVATE_INCLUDES "${stb_SOURCE_DIR}")
endif()

function(forge_configure_module target)
  target_compile_features(${target} PUBLIC cxx_std_20)
  target_include_directories(${target} PUBLIC ${FORGE_PUBLIC_INCLUDES} PRIVATE ${FORGE_PRIVATE_INCLUDES})
  target_compile_definitions(${target} PUBLIC FORGE_SOURCE_DIR="${CMAKE_CURRENT_SOURCE_DIR}")
  target_link_libraries(${target} PUBLIC
    manifold::manifold
    nlohmann_json::nlohmann_json
    Jolt
    meshoptimizer
    xatlas_lib
    CURL::libcurl
    ZLIB::ZLIB
    forge_ufbx_reader
  )
  target_compile_options(${target} PRIVATE ${FORGE_WARN})
endfunction()

# ----------------------------------------------------------------------------
# 1. core/ — Native C++20 Engine, GPU Backends (Metal/CUDA), Path Tracer & CLI
# ----------------------------------------------------------------------------
set(FORGE_CORE_SOURCES
  core/src/Core.cpp
  core/src/Semantic.cpp
  core/src/StdLib.cpp
  core/src/ForgeMesh.cpp
  core/src/ForgeMeshFile.cpp
  core/src/Recipe.cpp
  core/src/Language.cpp
  core/src/Bundle.cpp
  core/src/Registry.cpp
  core/src/Provider.cpp
  core/src/Materials.cpp
  core/src/VertexColor.cpp
  core/src/FieldGeometry.cpp
  core/src/SpectralAnalysis.cpp
  core/src/BioEntity.cpp
  core/src/CharacterVision.cpp
  core/src/ScatterAndSdfOps.cpp
  core/src/SculptGoals.cpp
  core/src/SculptLevelsHook.cpp
  core/src/StandIn.cpp
  core/src/ShadowLift.cpp
  core/src/GameWeight.cpp
  core/src/AnatomyGraft.cpp
  core/src/DepthHull.cpp
  core/src/AnatomyBase.cpp
  core/src/RigReady.cpp
  core/src/ReferenceMarkup.cpp
  core/src/ReferencePairRegistration.cpp
  core/src/ReferenceCheckpoints.cpp
  core/src/ReferencePairs.cpp
  core/src/ReferenceEdgeEvidence.cpp
  core/src/ReferenceLines.cpp
  core/src/ReferenceLandmarks.cpp
  core/src/ReferenceReview.cpp
  core/src/ReferenceEmboss.cpp
  core/src/ReferenceCritique.cpp
  core/src/ReferencePanel.cpp
  core/src/ReferenceHull.cpp
  core/src/ReferenceLoft.cpp
  core/src/ReferenceDetailPasses.cpp
  core/src/ReferenceGearPasses.cpp
  core/src/ReferenceSurfacePasses.cpp
  core/src/ReferenceVisibilityAudit.cpp
  core/src/ReferenceCloseUpGate.cpp
  core/src/ReferenceAutoPlan.cpp
  core/src/ReferenceWinding.cpp
  core/src/ReferenceCompleteness.cpp
  core/src/ReferenceRelief.cpp
  core/src/ReferenceGarment.cpp
  core/src/anatomy/AnatomyTypes.cpp
  core/src/anatomy/AnatomyRegistry.cpp
  core/src/anatomy/AnatomyCharts.cpp
  core/src/anatomy/AnatomyModel.cpp
  core/src/anatomy/ReferenceVolume.cpp
  core/src/anatomy/FanaMain.cpp
  core/src/gpu/PathTraceRender.cpp
  core/src/cli/SculptEnginesCLI.cpp
  core/src/cli/BlenderCLI.cpp
  core/src/cli/ReferenceReviewCLI.cpp
  core/src/cli/McpServer.cpp
)
if(APPLE)
  list(APPEND FORGE_CORE_SOURCES
    core/src/ReferenceTracer.cpp
    core/src/ReferencePairModel.mm
    core/src/ReferenceDepth.mm
    core/src/ReferenceDecompose.mm
    core/src/ReferenceReviewImages.mm
    core/src/ReferenceLightSweep.mm
    core/src/ReferenceGarmentCheck.mm
    core/src/anatomy/AnatomyGPU.mm
    core/src/gpu/ReferenceImages.mm
    core/src/gpu/MetalDevice.mm
    core/src/gpu/PathTraceMetal.mm
    core/src/gpu/Preview.mm
    core/src/gpu/Baker.mm
    core/src/gpu/Atmosphere.mm
    core/src/gpu/FrameCompare.mm
    core/src/gpu/Video.mm
  )
else()
  list(APPEND FORGE_CORE_SOURCES
    core/src/gpu/AnatomyGPUStub.cpp
    core/src/gpu/ReviewImagesStb.cpp
  )
  if(WIN32)
    list(APPEND FORGE_CORE_SOURCES core/src/gpu/VideoMF.cpp)
  else()
    list(APPEND FORGE_CORE_SOURCES core/src/gpu/VideoStub.cpp)
  endif()
  if(FORGE_CUDA)
    list(APPEND FORGE_CORE_SOURCES
      core/src/gpu/CudaDevice.cu
      core/src/gpu/PathTraceCuda.cu
    )
  else()
    list(APPEND FORGE_CORE_SOURCES
      core/src/gpu/EngineStub.cpp
      core/src/gpu/PathTraceGpuStub.cpp
    )
  endif()
endif()

add_library(forge_core_obj OBJECT ${FORGE_CORE_SOURCES})
forge_configure_module(forge_core_obj)
if(APPLE)
  set_target_properties(forge_core_obj PROPERTIES OBJCXX_STANDARD 20 OBJCXX_STANDARD_REQUIRED YES)
  set_source_files_properties(
    core/src/ReferencePairModel.mm core/src/ReferenceDepth.mm core/src/ReferenceDecompose.mm
    core/src/ReferenceLightSweep.mm core/src/ReferenceGarmentCheck.mm
    core/src/anatomy/AnatomyGPU.mm core/src/gpu/ReferenceImages.mm
    core/src/gpu/MetalDevice.mm core/src/gpu/PathTraceMetal.mm
    core/src/gpu/Preview.mm core/src/gpu/Baker.mm core/src/gpu/Atmosphere.mm
    core/src/gpu/FrameCompare.mm core/src/gpu/Video.mm
    PROPERTIES COMPILE_OPTIONS "-fobjc-arc")
elseif(FORGE_CUDA)
  set_target_properties(forge_core_obj PROPERTIES CUDA_ARCHITECTURES "${FORGE_CUDA_ARCHS}" CUDA_SEPARABLE_COMPILATION OFF)
  target_link_libraries(forge_core_obj PRIVATE CUDA::cudart_static CUDA::cublas)
  if(FORGE_OPTIX)
    FetchContent_Declare(optix GIT_REPOSITORY https://github.com/NVIDIA/optix-dev.git GIT_TAG v9.1.0 GIT_SHALLOW TRUE)
    FetchContent_MakeAvailable(optix)
    add_library(forge_optix_ptx OBJECT core/src/gpu/PathTraceOptixDevice.cu)
    set_target_properties(forge_optix_ptx PROPERTIES CUDA_PTX_COMPILATION ON CUDA_ARCHITECTURES 75-virtual)
    target_include_directories(forge_optix_ptx PRIVATE "${optix_SOURCE_DIR}/include" ${FORGE_PUBLIC_INCLUDES} ${FORGE_PRIVATE_INCLUDES})
    target_compile_options(forge_optix_ptx PRIVATE --use_fast_math)
    set(forge_ptx_cpp "${CMAKE_CURRENT_BINARY_DIR}/forge_optix_ptx_embed.cpp")
    add_custom_command(OUTPUT "${forge_ptx_cpp}"
      COMMAND ${CMAKE_COMMAND} "-DPTX=$<TARGET_OBJECTS:forge_optix_ptx>" "-DOUT=${forge_ptx_cpp}" -P "${CMAKE_CURRENT_SOURCE_DIR}/cmake/EmbedPtx.cmake"
      DEPENDS forge_optix_ptx $<TARGET_OBJECTS:forge_optix_ptx> "${CMAKE_CURRENT_SOURCE_DIR}/cmake/EmbedPtx.cmake" VERBATIM)
    target_sources(forge_core_obj PRIVATE core/src/gpu/PathTraceOptix.cpp "${forge_ptx_cpp}")
    target_include_directories(forge_core_obj PRIVATE "${optix_SOURCE_DIR}/include")
    target_compile_definitions(forge_core_obj PRIVATE FORGE_OPTIX=1)
  endif()
endif()

# ----------------------------------------------------------------------------
# 2. generation/ — Multi-View Reconstruction, FlexDualGrid & Voxel Sculpting
# ----------------------------------------------------------------------------
add_library(forge_generation_obj OBJECT
  generation/src/ImagePrep.cpp
  generation/src/Models.cpp
  generation/src/MarigoldNormals.cpp
  generation/src/ShapeFromImage.cpp
  generation/src/TiledShape.cpp
  generation/src/TrellisShape.cpp
  generation/src/FlexDualGrid.cpp
  generation/src/ForgeVoxel.cpp
  generation/src/SheetReconstruct.cpp
)
forge_configure_module(forge_generation_obj)

# ----------------------------------------------------------------------------
# 3. inspector/ — Mesh Analysis, 7-Gate Surface Integrity & Repair
# ----------------------------------------------------------------------------
add_library(forge_inspector_obj OBJECT
  inspector/src/ForgeInspector.cpp
  inspector/src/InspectorTier2.cpp
  inspector/src/SurfaceIntegrity.cpp
  inspector/src/SurfaceAudit.cpp
  inspector/src/SurfaceCheck.cpp
  inspector/src/SurfaceGeometryAudit.cpp
  inspector/src/MeshSelectCleanOps.cpp
  inspector/src/SeparateParts.cpp
)
forge_configure_module(forge_inspector_obj)

# ----------------------------------------------------------------------------
# 4. topology/ — Conservative Articulation Refinement, Retopology, UV & Baking
# ----------------------------------------------------------------------------
add_library(forge_topology_obj OBJECT
  topology/src/Stage3Refine.cpp
  topology/src/Stage3Kiln.cpp
  topology/src/Tessimate.cpp
  topology/src/FieldRemesh.cpp
  topology/src/DensityField.cpp
  topology/src/RemeshSubdivBevel.cpp
  topology/src/Multires.cpp
  topology/src/SculptLayers.cpp
  topology/src/BakeLevels.cpp
  topology/src/NormalsFit.cpp
  topology/src/UV.cpp
  topology/src/UVUnwrapPack.cpp
  topology/src/BakeNormalsTransfer.cpp
)
forge_configure_module(forge_topology_obj)

# ----------------------------------------------------------------------------
# 5. rigging/ — Skeletons, 7-Class Semantic Segmentation, Digits & Skinning
# ----------------------------------------------------------------------------
add_library(forge_rigging_obj OBJECT
  rigging/src/SemanticSegment.cpp
  rigging/src/RigConstraintsTemplates.cpp
  rigging/src/HeatWeightsOps.cpp
  rigging/src/DeformSmoothSkin.cpp
  rigging/src/SkinRelax.cpp
  rigging/src/Rigging.cpp
  rigging/src/CreatureRig.cpp
  rigging/src/LayerRig.cpp
  rigging/src/CreatureLayerRig.cpp
  rigging/src/Retarget.cpp
  rigging/src/Animate.cpp
  rigging/src/MotionClipsLayers.cpp
  rigging/src/PoseLimits.cpp
  rigging/src/PoseModel.cpp
  rigging/src/Morphs.cpp
  rigging/src/MotionMatch.cpp
  rigging/src/CrowdBake.cpp
)
forge_configure_module(forge_rigging_obj)

# ----------------------------------------------------------------------------
# 6. physics/ — Zero-Python C++20 ForgeNeDO Cloth Solver, XPBD, Hair & Jolt
# ----------------------------------------------------------------------------
add_library(forge_physics_obj OBJECT
  physics/src/NedoClothSolver.cpp
  physics/src/ClothHairSimBake.cpp
  physics/src/Physics.cpp
  physics/src/MotionPhysics.cpp
  physics/src/SecondarySim.cpp
  physics/src/Ragdoll.cpp
  physics/src/ClothClearance.cpp
  physics/src/ClothFray.cpp
  physics/src/ClothFrayGLB.cpp
  physics/src/ClothLayer.cpp
  physics/src/ClothReference.cpp
  physics/src/ClothReferenceCheck.cpp
  physics/src/ClothReferenceGLB.cpp
)
forge_configure_module(forge_physics_obj)

# ----------------------------------------------------------------------------
# 7. export/ — Unity, Unreal Engine, GLB & Binary FBX 7500 (ufbx-verified)
# ----------------------------------------------------------------------------
add_library(forge_export_obj OBJECT
  export/src/SceneIOFormats.cpp
  export/src/GLB.cpp
  export/src/FBX.cpp
  export/src/AnimationExport.cpp
  export/src/CharacterPackage.cpp
)
forge_configure_module(forge_export_obj)

# ----------------------------------------------------------------------------
# Unified Static Engine Library (`forge_engine`) + CLI Binary (`forge-ultimate`)
# ----------------------------------------------------------------------------
add_library(forge_engine STATIC
  $<TARGET_OBJECTS:forge_core_obj>
  $<TARGET_OBJECTS:forge_generation_obj>
  $<TARGET_OBJECTS:forge_inspector_obj>
  $<TARGET_OBJECTS:forge_topology_obj>
  $<TARGET_OBJECTS:forge_rigging_obj>
  $<TARGET_OBJECTS:forge_physics_obj>
  $<TARGET_OBJECTS:forge_export_obj>
)
target_include_directories(forge_engine PUBLIC ${FORGE_PUBLIC_INCLUDES})
target_compile_definitions(forge_engine PUBLIC FORGE_SOURCE_DIR="${CMAKE_CURRENT_SOURCE_DIR}")
target_link_libraries(forge_engine PUBLIC
  manifold::manifold
  nlohmann_json::nlohmann_json
  Jolt
  meshoptimizer
  xatlas_lib
  CURL::libcurl
  ZLIB::ZLIB
  forge_ufbx_reader
)
if(APPLE)
  target_link_libraries(forge_engine PUBLIC
    "-framework Foundation" "-framework Metal" "-framework MetalPerformanceShaders"
    "-framework CoreML" "-framework Vision" "-framework CoreGraphics" "-framework CoreText"
    "-framework ImageIO" "-framework CoreVideo" "-framework AVFoundation" "-framework CoreMedia"
    "-framework QuartzCore")
elseif(WIN32)
  target_link_libraries(forge_engine PUBLIC mfplat mfreadwrite mfuuid ole32)
  if(FORGE_CUDA)
    target_link_libraries(forge_engine PUBLIC CUDA::cudart_static CUDA::cublas)
    if(FORGE_OPTIX)
      target_link_libraries(forge_engine PUBLIC Cfgmgr32 Advapi32)
    endif()
  endif()
elseif(FORGE_CUDA)
  target_link_libraries(forge_engine PUBLIC CUDA::cudart_static CUDA::cublas)
endif()

add_executable(forge core/src/cli/Main.cpp)
set_target_properties(forge PROPERTIES OUTPUT_NAME forge-ultimate)
target_link_libraries(forge PRIVATE forge_engine)
target_compile_definitions(forge PRIVATE FORGE_REFERENCE_REVIEW=1 FORGE_ANATOMY=1)
if(APPLE)
  target_compile_definitions(forge PRIVATE FORGE_PREVIEW=1 FORGE_VIDEO=1)
endif()
if(UNIX)
  add_custom_command(TARGET forge POST_BUILD COMMAND ${CMAKE_COMMAND} -E create_symlink
    "$<TARGET_FILE_NAME:forge>" "$<TARGET_FILE_DIR:forge>/forge" VERBATIM)
else()
  add_custom_command(TARGET forge POST_BUILD COMMAND ${CMAKE_COMMAND} -E copy_if_different
    "$<TARGET_FILE:forge>" "$<TARGET_FILE_DIR:forge>/forge${CMAKE_EXECUTABLE_SUFFIX}" VERBATIM)
endif()

# ============================================================================
# Dataset-Free CTest Suite (runs cleanly on macOS, Windows & Linux CI)
# ============================================================================
if(PROJECT_IS_TOP_LEVEL)
  function(forge_add_test exe src test_name)
    add_executable(${exe} ${src})
    target_include_directories(${exe} PRIVATE ${FORGE_PRIVATE_INCLUDES})
    target_link_libraries(${exe} PRIVATE forge_engine)
    if(ARGN)
      add_test(NAME ${test_name} COMMAND ${exe} ${ARGN})
    else()
      add_test(NAME ${test_name} COMMAND ${exe})
    endif()
  endfunction()

  forge_add_test(forge_tests tests/CoreTests.cpp geometry_contract)
  forge_add_test(forge_surface_audit_tests tests/SurfaceAuditTests.cpp surface_uv_audit_contract)
  forge_add_test(forge_surface_geometry_tests tests/SurfaceGeometryAuditTests.cpp surface_geometry_audit_contract)
  forge_add_test(forge_reference_lines_tests tests/ReferenceLinesTests.cpp reference_line_evidence_contract)
  forge_add_test(forge_reference_markup_tests tests/ReferenceMarkupTests.cpp reference_markup_contract)
  forge_add_test(forge_reference_review_tests tests/ReferenceReviewTests.cpp reference_review_contract "${CMAKE_CURRENT_BINARY_DIR}/reference-review-contract")
  forge_add_test(forge_character_finish_tests tests/CharacterFinishTests.cpp character_finish_contract "${CMAKE_CURRENT_BINARY_DIR}/character-finish-contract")
  forge_add_test(forge_completeness_audit_tests tests/CompletenessAuditTests.cpp completeness_audit_contract "${CMAKE_CURRENT_BINARY_DIR}/completeness-audit-contract")
  forge_add_test(forge_blender_phase01_tests tests/BlenderPhase01Tests.cpp blender_phase01_contract "${CMAKE_CURRENT_BINARY_DIR}/blender-phase01-contract")
  forge_add_test(forge_blender_phase2_tests tests/BlenderPhase2Tests.cpp blender_phase2_contract "${CMAKE_CURRENT_BINARY_DIR}/blender-phase2-contract")
  forge_add_test(forge_blender_phase3_tests tests/BlenderPhase3Tests.cpp blender_phase3_contract "${CMAKE_CURRENT_BINARY_DIR}/blender-phase3-contract")
  forge_add_test(forge_blender_phase4_tests tests/BlenderPhase4Tests.cpp blender_phase4_contract "${CMAKE_CURRENT_BINARY_DIR}/blender-phase4-contract")
  forge_add_test(forge_mesh_file_tests tests/ForgeMeshFileTests.cpp forge_mesh_file_contract "${CMAKE_CURRENT_BINARY_DIR}/forge-mesh-file-contract")
  forge_add_test(forge_sculpt_engines_tests tests/SculptEnginesTests.cpp sculpt_engines_contract)
  forge_add_test(forge_stage3_refine_tests tests/Stage3RefineTests.cpp stage3_refine_contract "${CMAKE_CURRENT_BINARY_DIR}/stage3-refine-contract")
  forge_add_test(forge_stage3_kiln_tests tests/Stage3KilnTests.cpp stage3_kiln_contract)
  forge_add_test(forge_inspector_tests tests/ForgeInspectorTests.cpp forge_inspector_contract)
  forge_add_test(forge_voxel_tests tests/ForgeVoxelTests.cpp forge_voxel_contract "${CMAKE_CURRENT_BINARY_DIR}/forge-voxel-contract")
  forge_add_test(forge_levels_tests tests/LevelsTests.cpp levels_contract "${CMAKE_CURRENT_BINARY_DIR}/levels-contract")
  forge_add_test(forge_source_robustness_tests tests/SourceRobustnessTests.cpp source_robustness_contract)
  forge_add_test(forge_normals_fit_tests tests/NormalsFitTests.cpp normals_fit_contract)
  forge_add_test(forge_flex_dual_grid_tests tests/FlexDualGridTests.cpp flex_dual_grid_contract)
  forge_add_test(forge_cloth_fray_tests tests/ClothFrayTests.cpp cloth_fray_geometry_contract)
  forge_add_test(forge_cloth_clearance_tests tests/ClothClearanceTests.cpp cloth_clearance_contract)
  forge_add_test(forge_cloth_glb_tests tests/ClothReferenceGLBTests.cpp cloth_reference_glb_contract "${CMAKE_CURRENT_BINARY_DIR}/cloth-glb-contract")
  forge_add_test(forge_cloth_reference_tests tests/ClothReferenceTests.cpp cloth_reference_contract)
  forge_add_test(forge_cloth_layer_tests tests/ClothLayerTests.cpp cloth_layer_geometry_contract)
  forge_add_test(forge_language_tests tests/LanguageTests.cpp language_pipeline_contract)
  forge_add_test(forge_systems_tests tests/SystemsTests.cpp systems_physics_bundle_contract)
  forge_add_test(forge_animation_export_tests tests/AnimationExportTests.cpp animation_export_contract)
  forge_add_test(forge_motion_physics_tests tests/MotionPhysicsTests.cpp motion_physics_contract "${CMAKE_CURRENT_BINARY_DIR}/motion-physics-contract")
  forge_add_test(forge_animate_tests tests/AnimateTests.cpp animation_authoring_contract "${CMAKE_CURRENT_BINARY_DIR}/animate-contract" "${CMAKE_CURRENT_SOURCE_DIR}/models")
  forge_add_test(forge_mcp_server_tests tests/McpServerTests.cpp mcp_server_contract "$<TARGET_FILE:forge>" "${CMAKE_CURRENT_BINARY_DIR}/mcp-server-contract")

  add_test(NAME reference_proposal_contract COMMAND ${CMAKE_COMMAND}
    "-DFORGE=$<TARGET_FILE:forge>" "-DWORK=${CMAKE_CURRENT_BINARY_DIR}/reference-proposal-contract"
    -P "${CMAKE_CURRENT_SOURCE_DIR}/tests/ReferenceProposal.cmake")
  add_test(NAME agent_session_contract COMMAND ${CMAKE_COMMAND}
    "-DFORGE=$<TARGET_FILE:forge>" "-DWORK=${CMAKE_CURRENT_BINARY_DIR}/agent-session-contract"
    -P "${CMAKE_CURRENT_SOURCE_DIR}/tests/AgentSession.cmake")

  if(APPLE OR FORGE_CUDA)
    forge_add_test(forge_blender_phase5_tests tests/BlenderPhase5Tests.cpp blender_phase5_contract "${CMAKE_CURRENT_BINARY_DIR}/blender-phase5-contract")
    set_tests_properties(blender_phase5_contract PROPERTIES SKIP_RETURN_CODE 77 LABELS "gpu_rt")
  endif()

  if(APPLE)
    forge_add_test(forge_reference_decompose_tests tests/ReferenceDecomposeTests.cpp reference_decompose_contract "${CMAKE_CURRENT_BINARY_DIR}/reference-decompose-contract")
    forge_add_test(forge_reference_tracer_tests tests/ReferenceTracerTests.cpp reference_tracer_v2_contract "${CMAKE_CURRENT_BINARY_DIR}/reference-tracer-contract")
    forge_add_test(forge_reference_relief_tests tests/ReferenceReliefTests.cpp reference_relief_and_light_sweep_contract "${CMAKE_CURRENT_BINARY_DIR}/reference-relief-contract")
    set_tests_properties(reference_relief_and_light_sweep_contract PROPERTIES SKIP_RETURN_CODE 77 LABELS "gpu_rt")
    forge_add_test(forge_reference_garment_tests tests/ReferenceGarmentTests.cpp reference_garment_and_knee_lift_contract "${CMAKE_CURRENT_BINARY_DIR}/reference-garment-contract")
    set_tests_properties(reference_garment_and_knee_lift_contract PROPERTIES SKIP_RETURN_CODE 77 LABELS "gpu_rt")
    forge_add_test(forge_anatomy_gate_tests tests/AnatomyGateTests.cpp anatomy_math_gates_g0_g5)
    forge_add_test(forge_reference_volume_tests tests/ReferenceVolumeTests.cpp reference_volume_and_hinge_contract "${CMAKE_CURRENT_BINARY_DIR}/reference-contract")

    add_executable(forge_preview_tests tests/NativePreviewTests.mm)
    set_target_properties(forge_preview_tests PROPERTIES OBJCXX_STANDARD 20 OBJCXX_STANDARD_REQUIRED YES)
    target_compile_options(forge_preview_tests PRIVATE -fobjc-arc -Wno-deprecated-declarations)
    target_link_libraries(forge_preview_tests PRIVATE forge_engine)
    add_test(NAME native_gpu_video_contract COMMAND forge_preview_tests)
    set_tests_properties(native_gpu_video_contract PROPERTIES SKIP_RETURN_CODE 77 LABELS "gpu_rt")

    add_executable(forge_anatomy_gpu_tests tests/AnatomyGPUTests.mm)
    set_target_properties(forge_anatomy_gpu_tests PROPERTIES OBJCXX_STANDARD 20 OBJCXX_STANDARD_REQUIRED YES)
    target_compile_options(forge_anatomy_gpu_tests PRIVATE -fobjc-arc)
    target_link_libraries(forge_anatomy_gpu_tests PRIVATE forge_engine)
    add_test(NAME anatomy_gpu_video_g1_g6 COMMAND forge_anatomy_gpu_tests)

    add_test(NAME frame_compare_contract COMMAND ${CMAKE_COMMAND}
      "-DFORGE=$<TARGET_FILE:forge>" "-DWORK=${CMAKE_CURRENT_BINARY_DIR}/frame-compare-contract"
      -P "${CMAKE_CURRENT_SOURCE_DIR}/tests/FrameCompare.cmake")
    add_test(NAME sculpt_and_bake_cli_contract COMMAND ${CMAKE_COMMAND}
      "-DFORGE=$<TARGET_FILE:forge>" "-DWORK=${CMAKE_CURRENT_BINARY_DIR}/sculpt-bake-contract"
      -P "${CMAKE_CURRENT_SOURCE_DIR}/tests/SculptBakeCLI.cmake")
    set_tests_properties(sculpt_and_bake_cli_contract PROPERTIES
      SKIP_RETURN_CODE 77
      SKIP_REGULAR_EXPRESSION "SKIP: Metal hardware raytracing unavailable"
      LABELS "gpu_rt")
  endif()
endif()
