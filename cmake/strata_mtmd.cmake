# cmake/strata_mtmd.cmake - mtmd (llama.cpp's picture encoder library) built from one folder in the build tree: the
# submodule's tools/mtmd with frontend/mtmd's marked copies over it, and frontend/mtmd/models/inkling2v.cpp beside them
# (Inkling 2's encoder, back-ported from llama.cpp main #32217; UPSTREAM.md). One folder, so that every file of the
# library reads the same headers: a copied header next to the submodule's own files would give two definitions of
# projector_type and clip_model. The submodule is not patched; frontend/tests/upstream_copy_test.cpp checks each copy
# against its file, and this stops the configure step if mtmd's source list no longer names what the copies replace.
# Used by CMakeLists.txt (the front end) and tools/vision/CMakeLists.txt (strata-vision), after llama.cpp's directory
# has defined the mtmd target.
#
#   strata_mtmd_from_copies(<the submodule's tools/mtmd> <frontend/mtmd>)
function(strata_mtmd_from_copies upstream copies)
  if(NOT TARGET mtmd)
    message(FATAL_ERROR "strata_mtmd_from_copies: llama.cpp defined no mtmd target")
  endif()
  set(dst ${CMAKE_BINARY_DIR}/mtmd-strata)
  file(GLOB_RECURSE up_files RELATIVE ${upstream} CONFIGURE_DEPENDS ${upstream}/*.h ${upstream}/*.cpp)
  foreach(f ${up_files})
    configure_file(${upstream}/${f} ${dst}/${f} COPYONLY)
  endforeach()
  set(replaced clip-impl.h clip-model.h clip.cpp models/models.h mtmd.cpp mtmd-image.h mtmd-image.cpp)
  foreach(f ${replaced} models/inkling2v.cpp)
    configure_file(${copies}/${f} ${dst}/${f} COPYONLY)
  endforeach()
  get_target_property(sources mtmd SOURCES)
  # the compiled ones must still be listed (a header needs only to be in the folder, where the includes find it)
  foreach(f clip.cpp mtmd.cpp mtmd-image.cpp)
    if(NOT "${f}" IN_LIST sources)
      message(FATAL_ERROR "mtmd no longer lists ${f}, which frontend/mtmd replaces: redo frontend/mtmd for this pin")
    endif()
  endforeach()
  set(moved "")
  foreach(s ${sources})
    if(IS_ABSOLUTE "${s}" OR NOT EXISTS ${dst}/${s})
      message(FATAL_ERROR "mtmd lists ${s}, which the build-tree copy of tools/mtmd does not have: redo frontend/mtmd for this pin")
    endif()
    list(APPEND moved ${dst}/${s})
  endforeach()
  list(APPEND moved ${dst}/models/inkling2v.cpp)
  set_property(TARGET mtmd PROPERTY SOURCES ${moved})
  target_include_directories(mtmd BEFORE PRIVATE ${dst})
  message(STATUS "mtmd: built from ${dst} (the submodule's tools/mtmd with frontend/mtmd's copies: inkling2v)")
endfunction()
