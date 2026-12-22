// Copyright 2025 RooflineAI GmbH
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#ifndef IREE_HEXAGON_CODEGEN_CONVERSION_HEXAGONRUNTIMELINKING_H_
#define IREE_HEXAGON_CODEGEN_CONVERSION_HEXAGONRUNTIMELINKING_H_

#include "mlir/Dialect/LLVMIR/LLVMDialect.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/Operation.h"
#include "mlir/Support/LogicalResult.h"
#include "llvm/ADT/StringRef.h"
#include "llvm/ADT/StringSet.h"

namespace mlir::iree_compiler::hexagon::codegen {

// This is meant to be used as an attribute marker for a hal.executable.variant.
// It will be used during serialization to allow for undefined symbols.
inline constexpr llvm::StringLiteral kNativeRuntimeLinkVariantAttrName =
    "hexagon.native_runtime_linking";

inline constexpr llvm::StringLiteral kHmxAccClearFn =
    "iree_hexagon_hmx_acc_clear_f16";
inline constexpr llvm::StringLiteral kHmxAccSetupReadFn =
    "iree_hexagon_hmx_acc_setup_read_f16";
inline constexpr llvm::StringLiteral kHmxPackFn = "iree_hexagon_hmx_pack_f16";
inline constexpr llvm::StringLiteral kHmxUnpackF32Fn =
    "iree_hexagon_hmx_unpack_f16_to_f32";
inline constexpr llvm::StringLiteral kHmxUnpackF16Fn =
    "iree_hexagon_hmx_unpack_f16_to_f16";
inline constexpr llvm::StringLiteral kHmxMmaFn = "iree_hexagon_hmx_mma_f16";
inline constexpr llvm::StringLiteral kHmxAccReadFn =
    "iree_hexagon_hmx_acc_read_f16";

inline constexpr llvm::StringLiteral kHmxPackS8Fn = "iree_hexagon_hmx_pack_s8";
inline constexpr llvm::StringLiteral kHmxUnpackS32Fn =
    "iree_hexagon_hmx_unpack_s32_to_s32";
inline constexpr llvm::StringLiteral kHmxAccClearS8Fn =
    "iree_hexagon_hmx_acc_clear_s8";
inline constexpr llvm::StringLiteral kHmxMmaS8Fn = "iree_hexagon_hmx_mma_s8";
inline constexpr llvm::StringLiteral kHmxAccReadS32Fn =
    "iree_hexagon_hmx_acc_read_s32";

inline constexpr llvm::StringLiteral kHmxPackInPlaceFn =
    "iree_hexagon_hmx_pack_grid_in_place_f16";
inline constexpr llvm::StringLiteral kHmxUnpackInPlaceFn =
    "iree_hexagon_hmx_unpack_grid_in_place_f16";

// Allocates VTCM from the dispatch's partition:
//   void *(const hexagon_executable_dispatch_state_t *, size_t nbytes,
//          uint64_t alignment)
inline constexpr llvm::StringLiteral kVtcmAllocFnName =
    "hexagon_runtime_vtcm_alloc";
// Allocator of the coroutine frames of the async threads, in DDR:
//   void *(int64_t alignment, int64_t size) and void (void *)
inline constexpr llvm::StringLiteral kCoroAllocFnName =
    "hexagon_runtime_coro_alloc";
inline constexpr llvm::StringLiteral kCoroFreeFnName =
    "hexagon_runtime_coro_free";

const llvm::StringSet<> &getHexagonRuntimeSymbolNames();
const llvm::StringSet<> &getNativeRuntimeHelperAliasNames();
const llvm::StringSet<> &getCanonicalNativeRuntimeHelperNames();

inline bool isHexagonRuntimeSymbol(llvm::StringRef symbolName) {
  return getHexagonRuntimeSymbolNames().contains(symbolName);
}

inline bool isNativeRuntimeHelperAlias(llvm::StringRef symbolName) {
  return getNativeRuntimeHelperAliasNames().contains(symbolName);
}

inline bool isCanonicalNativeRuntimeHelper(llvm::StringRef symbolName) {
  return getCanonicalNativeRuntimeHelperNames().contains(symbolName);
}

llvm::StringRef getNativeRuntimeLinkedSymbolName(llvm::StringRef symbolName);

inline bool isNativeRuntimeLinkCandidate(llvm::StringRef symbolName) {
  return isHexagonRuntimeSymbol(symbolName) ||
         isNativeRuntimeHelperAlias(symbolName) ||
         isCanonicalNativeRuntimeHelper(symbolName);
}

// Marks a parent variant with the attribute above to indicate that it should
// allow undefined symbols during serialization
void markNativeRuntimeLinkingVariant(Operation *op);

// Rename the function to custom hexagon naming and tag it with the attribute
// above.
LogicalResult renameAndTagNativeRuntimeLinkedFunc(ModuleOp moduleOp,
                                                  LLVM::LLVMFuncOp funcOp);

// Verifies that every direct external call uses the static/native linking
// policy supported by the Hexagon plugin.
LogicalResult validateHexagonExternalCalls(ModuleOp moduleOp);

} // namespace mlir::iree_compiler::hexagon::codegen

#endif // IREE_HEXAGON_CODEGEN_CONVERSION_HEXAGONRUNTIMELINKING_H_
