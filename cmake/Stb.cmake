# Copyright 2026 RooflineAI GmbH
#
# Licensed under the Apache License v2.0 with LLVM Exceptions.
# See https://llvm.org/LICENSE.txt for license information.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
#
# Exposes stb_image.h from the third-party/stb submodule as a header-only
# target, as @stb//:stb_image does for Bazel (build_tools/bazel/stb). Its user
# compiles the implementation once (tools/llm/stb_image_impl.c).
if(TARGET stb::stb_image)
  return()
endif()

set(_STB_DIR "${CMAKE_CURRENT_LIST_DIR}/../third-party/stb")
if(NOT EXISTS "${_STB_DIR}/stb_image.h")
  message(FATAL_ERROR
    "third-party/stb is not checked out. Run build_tools/update_submodules.py.")
endif()

add_library(stb::stb_image INTERFACE IMPORTED)
set_target_properties(stb::stb_image PROPERTIES
  INTERFACE_INCLUDE_DIRECTORIES "${_STB_DIR}"
)
