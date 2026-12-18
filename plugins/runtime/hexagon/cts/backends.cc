// Copyright 2026 RooflineAI GmbH
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

// CTS backend registration for the Hexagon HAL driver.
//
// Registers a single "hexagon" backend that creates the Hexagon device the
// way iree-run-module --device=hexagon does: through the driver registry, with
// the options the driver module takes from the --hexagon_* flags.

#include "hexagon/registration/driver_module.h"
#include "iree/hal/api.h"
#include "iree/hal/cts/util/registry.h"

namespace iree::hal::cts {

static iree_status_t
CreateHexagonDevice(const iree_hal_device_create_params_t *create_params,
                    iree_hal_driver_t **out_driver,
                    iree_hal_device_t **out_device) {
  // Register the driver module with the global registry. Subsequent calls
  // return ALREADY_EXISTS; only true errors propagate.
  iree_status_t status = iree_hal_hexagon_driver_module_register(
      iree_hal_driver_registry_default());
  if (iree_status_is_already_exists(status)) {
    iree_status_free(status);
    status = iree_ok_status();
  }

  iree_hal_driver_t *driver = nullptr;
  if (iree_status_is_ok(status)) {
    status = iree_hal_driver_registry_try_create(
        iree_hal_driver_registry_default(), iree_make_cstring_view("hexagon"),
        iree_allocator_system(), &driver);
  }

  // As for `--device=hexagon`: by an empty path, which the driver maps to the
  // CDSP. Not iree_hal_driver_create_default_device(), which asks for
  // IREE_HAL_DEVICE_ID_DEFAULT (0), and the driver takes device IDs as DSP
  // domain IDs, where 0 is the ADSP.
  iree_hal_device_t *device = nullptr;
  if (iree_status_is_ok(status)) {
    status = iree_hal_driver_create_device_by_path(
        driver, iree_make_cstring_view("hexagon"), iree_string_view_empty(),
        /*param_count=*/0, /*params=*/nullptr, create_params,
        iree_allocator_system(), &device);
  }

  if (iree_status_is_ok(status)) {
    *out_driver = driver;
    *out_device = device;
  } else {
    iree_hal_device_release(device);
    iree_hal_driver_release(driver);
  }
  return status;
}

// Registration at static init time. The comma operator evaluates
// RegisterBackend() for its side effect and yields true for the bool.
//
// Of the tags, only "async_queue", "file_io" and "indirect" select test suites.
// The driver claims all three: semaphores wait asynchronously, files are
// emulated on top of the proactor (device.c import_file), and command buffers
// accept binding tables.
//
// TODO(hexagon): fill in unsupported_tests and expected_failures from the
// first runs on the device.
static bool hexagon_registered_ =
    (CtsRegistry::RegisterBackend({
         "hexagon",
         {"hexagon", CreateHexagonDevice,
          /*executable_format=*/nullptr,
          /*executable_data=*/nullptr, RecordingMode::kDirect,
          /*unsupported_tests=*/{},
          /*expected_failures=*/{}},
         {"async_queue", "file_io", "indirect"},
     }),
     true);

} // namespace iree::hal::cts
