// Copyright 2026 RooflineAI GmbH
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

// CTS executable format registration for the Hexagon HAL driver.
//
// Upstream drivers embed the CTS executables (hal/cts/testdata/*.mlir) into
// the test binaries, compiled at build time by an iree-compile built as a
// Bazel exec tool. For Hexagon that would be a second build of the whole
// compiler next to the packaged one. Instead, the executables are compiled
// with the packaged iree-compile before the tests run (compile_testdata.py)
// and read from disk here: <name>.bin from --hexagon_cts_executables_dir, by
// default the testdata directory next to the test binary.

#include <unistd.h>

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <fstream>
#include <iterator>
#include <map>
#include <memory>
#include <mutex>
#include <new>
#include <string>
#include <vector>

#include "iree/base/api.h"
#include "iree/base/tooling/flags.h"
#include "iree/hal/cts/util/registry.h"

IREE_FLAG(string, hexagon_cts_executables_dir, "",
          "Directory with the compiled CTS executables (<name>.bin). Defaults\n"
          "to the testdata directory next to the test binary.");

namespace iree::hal::cts {
namespace {

// The executables stay loaded for the lifetime of the process: the CTS keeps
// the returned spans without owning them.
struct LoadedExecutable {
  struct Free {
    void operator()(uint8_t *data) const {
      ::operator delete(data, std::align_val_t(kAlignment));
    }
  };
  static constexpr size_t kAlignment = 64;
  std::unique_ptr<uint8_t, Free> data;
  size_t size = 0;
};

std::string ExecutablesDir() {
  const char *flag_dir = FLAG_hexagon_cts_executables_dir;
  if (flag_dir && flag_dir[0])
    return flag_dir;
  std::vector<char> exe_path(4096);
  ssize_t length =
      readlink("/proc/self/exe", exe_path.data(), exe_path.size() - 1);
  if (length <= 0)
    return "testdata";
  std::string path(exe_path.data(), static_cast<size_t>(length));
  size_t slash = path.rfind('/');
  return (slash == std::string::npos ? std::string(".")
                                     : path.substr(0, slash)) +
         "/testdata";
}

iree_const_byte_span_t GetHexagonExecutableData(iree_string_view_t file_name) {
  static std::mutex mutex;
  static std::map<std::string, LoadedExecutable> loaded;
  std::lock_guard<std::mutex> lock(mutex);

  std::string name(file_name.data, file_name.size);
  auto it = loaded.find(name);
  if (it == loaded.end()) {
    std::string path = ExecutablesDir() + "/" + name;
    std::ifstream file(path, std::ios::binary);
    if (!file) {
      // The CTS only reports an empty span as a missing executable, so say
      // where it was looked for.
      fprintf(stderr, "hexagon CTS: cannot open executable %s\n", path.c_str());
      return iree_const_byte_span_empty();
    }
    std::vector<char> contents((std::istreambuf_iterator<char>(file)),
                               std::istreambuf_iterator<char>());
    LoadedExecutable executable;
    executable.size = contents.size();
    executable.data.reset(static_cast<uint8_t *>(
        ::operator new(contents.size() ? contents.size() : 1,
                       std::align_val_t(LoadedExecutable::kAlignment))));
    std::copy(contents.begin(), contents.end(), executable.data.get());
    it = loaded.emplace(name, std::move(executable)).first;
  }
  return iree_make_const_byte_span(it->second.data.get(), it->second.size);
}

// Registration at static init time, as the generated upstream testdata
// libraries do. The format is what the compiler's executable target sets and
// what the device answers for the "hal.executable.format" query.
bool hexagon_format_registered_ =
    (CtsRegistry::RegisterExecutableFormat(
         "hexagon",
         {"hexagon", "embedded-elf-hexagon", GetHexagonExecutableData}),
     true);

} // namespace
} // namespace iree::hal::cts
