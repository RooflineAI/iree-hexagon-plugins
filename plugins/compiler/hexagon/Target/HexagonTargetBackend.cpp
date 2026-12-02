// Copyright 2025 RooflineAI GmbH
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "hexagon/Target/HexagonTargetBackend.h"

#include "hexagon/CodeGen/IR/HexagonAttrs.h"
#include "hexagon/CodeGen/IR/HexagonDialect.h"
#include "hexagon/CodeGen/Pipelines/ConfigurationPipeline.h"
#include "hexagon/CodeGen/Pipelines/LinkingPipeline.h"
#include "hexagon/CodeGen/Pipelines/TranslationPipeline.h"
#include "hexagon/Dialect/HexKL/IR/HexKLDialect.h"
#include "hexagon/Dialect/HexagonMem/IR/HexagonMemDialect.h"
#include "hexagon/Target/HexagonExecutableSerialization.h"
#include "hexagon/Target/HexagonLLVMTarget.h"
#include "hexagon/Target/HexagonMegakernel.h"
#include "iree/compiler/Dialect/Encoding/IR/EncodingTypes.h"
#include "mlir/Dialect/Async/IR/Async.h"
#include "mlir/Dialect/LLVMIR/LLVMDialect.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/BuiltinAttributes.h"
#include "mlir/IR/DialectRegistry.h"
#include "mlir/Target/LLVMIR/Dialect/Builtin/BuiltinToLLVMIRTranslation.h"
#include "mlir/Target/LLVMIR/Dialect/LLVMIR/LLVMToLLVMIRTranslation.h"

#include <optional>
#include <string>

namespace mlir::iree_compiler::hexagon::target {
namespace IREE = mlir::iree_compiler::IREE;
namespace HAL = mlir::iree_compiler::IREE::HAL;

class HexagonTargetBackend final : public HAL::TargetBackend {
public:
  explicit HexagonTargetBackend(const HexagonOptions &options)
      : hexagonOptions(options) {}

  std::string getLegacyDefaultDeviceID() const override { return "hexagon"; }

  void getDefaultExecutableTargets(
      mlir::MLIRContext *context, llvm::StringRef deviceID,
      mlir::DictionaryAttr deviceConfigAttr,
      llvm::SmallVectorImpl<HAL::ExecutableTargetAttr> &executableTargetAttrs)
      const override {
    executableTargetAttrs.push_back(getExecutableTarget(context));
  }

  // This generates an attr that will be embedded in the IR and that
  // is used by some of the passes
  HAL::ExecutableTargetAttr
  getExecutableTarget(mlir::MLIRContext *context) const {
    mlir::Builder builder(context);

    llvm::SmallVector<mlir::NamedAttribute> configItems;
    createHexagonTarget(hexagonOptions)
        .storeToConfigAttrs(context, configItems);

    configItems.emplace_back(builder.getNamedAttr(
        "hexagon.version", builder.getStringAttr(hexagonOptions.version)));
    configItems.emplace_back(builder.getNamedAttr(
        IREE::Encoding::kEncodingResolverAttrName,
        IREE::Hexagon::EncodingResolverAttr::get(context, {})));

    // The first two attributes are only identifiers.
    // The second one interacts with the HAL. It follows the pattern
    // [loader]-[format]-[arch]. Check LLVMCPUTarget for the example this is
    // based on.
    // Might be changed in the future to qurt-elf-hexagon
    return builder.getAttr<HAL::ExecutableTargetAttr>(
        builder.getStringAttr("hexagon"),
        builder.getStringAttr("embedded-elf-hexagon"),
        builder.getDictionaryAttr(configItems));
  }

  void getDependentDialects(mlir::DialectRegistry &registry) const override {
    registry.insert<LLVM::LLVMDialect, IREE::Hexagon::IREEHexagonDialect,
                    mlir::async::AsyncDialect, mlir::hexkl::HexKLDialect,
                    mlir::hexagonmem::HexagonMemDialect>();
    registerBuiltinDialectTranslation(registry);
    registerLLVMDialectTranslation(registry);
  }

  // These are hooks into the HAL managed pipelines.
  void
  buildConfigurationPassPipeline(HAL::ExecutableTargetAttr targetAttr,
                                 mlir::OpPassManager &passManager) override {
    (void)targetAttr;
    mlir::iree_compiler::hexagon::codegen::
        buildHexagonConfigurationPassPipeline(passManager);
  }

  void buildTranslationPassPipeline(HAL::ExecutableTargetAttr targetAttr,
                                    mlir::OpPassManager &passManager) override {
    (void)targetAttr;
    mlir::iree_compiler::hexagon::codegen::buildHexagonTranslationPassPipeline(
        passManager);
  }

  void buildLinkingPassPipeline(mlir::OpPassManager &passManager) override {
    // Passing the backend name ensures the link pass actually gathers
    // Hexagon executables instead of skipping with an empty target filter.
    mlir::iree_compiler::hexagon::codegen::buildHexagonLinkingPassPipeline(
        passManager, std::make_optional<std::string>("hexagon"));
  }

  std::string
  refuseMergedCall(HAL::ExecutableExportOp exportOp) const override {
    return target::refuseMergedCall(exportOp);
  }

  std::string refuseMergedLevels(
      llvm::ArrayRef<llvm::SmallVector<HAL::ExecutableExportOp>> levels)
      const override {
    return target::refuseMergedLevels(levels);
  }

  std::optional<int64_t> mergedResidentBytes(
      llvm::ArrayRef<llvm::SmallVector<HAL::ExecutableExportOp>> levels,
      llvm::ArrayRef<llvm::SmallVector<bool>> inPlace,
      llvm::ArrayRef<bool> live,
      llvm::SmallVectorImpl<int64_t> *outLevelCaps = nullptr) const override {
    return target::mergedResidentBytes(levels, inPlace, live, outLevelCaps);
  }

  std::optional<HAL::MegakernelStaging>
  mergedStagedBinding(HAL::ExecutableExportOp exportOp) const override {
    return target::mergedStagedBinding(exportOp);
  }

  int64_t mergedResidentMinBytes() const override {
    // shortcut: a size between the measured cases (SmolLM2 decode's few-KB
    // vectors lost 0.2 ms in VTCM, GR00T's 157+ KB activations gained);
    // replace with a cost model of the DDR bytes saved against the setup.
    return hexagonOptions.megakernelResidentMinKiB << 10;
  }

  std::optional<int64_t> maxMergedConstantBytes() const override {
    return hexagonOptions.megakernelConstantMiB << 20;
  }

  mlir::LogicalResult
  emitMergedDispatch(HAL::ExecutableExportOp mergedOp,
                     mlir::OpBuilder &moduleBuilder,
                     llvm::ArrayRef<HAL::MegakernelCall> calls) const override {
    return target::emitMergedDispatch(mergedOp, moduleBuilder, calls);
  }

  mlir::LogicalResult
  serializeExecutable(const SerializationOptions &options,
                      HAL::ExecutableVariantOp variantOp,
                      mlir::OpBuilder &executableBuilder) override {
    return serializeHexagonExecutable(hexagonOptions, options, variantOp,
                                      executableBuilder);
  }

private:
  const HexagonOptions &hexagonOptions;
};

std::shared_ptr<HAL::TargetBackend>
createHexagonTargetBackend(const HexagonOptions &options) {
  return std::make_shared<HexagonTargetBackend>(options);
}

} // namespace mlir::iree_compiler::hexagon::target
