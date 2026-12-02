// Copyright 2026 RooflineAI GmbH
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#ifndef IREE_HEXAGON_CODEGEN_IR_HEXAGONATTRS
#define IREE_HEXAGON_CODEGEN_IR_HEXAGONATTRS

include "hexagon/CodeGen/IR/HexagonDialect.td"
include "hexagon/CodeGen/IR/HexagonEnums.td"
include "iree/compiler/Codegen/Dialect/Codegen/IR/IREECodegenInterfaces.td"
include "mlir/IR/AttrTypeBase.td"
include "mlir/IR/EnumAttr.td"

def IREEHexagon_LoweringConfigAttr :
    AttrDef<IREEHexagon_Dialect, "LoweringConfig", [
      DeclareAttrInterfaceMethods<IREECodegen_LoweringConfigAttrInterface, [
        "getWorkgroupTileSizes", "getTilingLevelSizes", "hasTilingLevel",
        "hasWorkgroupTilingLevel", "getNumTilingLevels",
        "getStaticTilingLevelSizes", "getTilingLevelAttr", "getVectorSizes"
      ]>
    ]> {
  let mnemonic = "lowering_config";
  let summary = "Fixed-width tiling configuration for Hexagon lowering";
  let description = [{
    Named tiling stages use nonnegative, fixed tile sizes; zero leaves a
    dimension untiled. All present stages describe the same iteration rank.
    Stages are distribution, cache_parallel, cache_reduction,
    vector_common_parallel, vector_reduction, vector_inner_parallel, vtcm and
    hmx.

    Distribution-stage presence identifies the root, even when all sizes are
    zero. Vector sizes merge the three vector stages along disjoint dimensions;
    overlapping nonzero dimensions have no merged vector shape.

      #iree_hexagon.lowering_config<distribution = [0, 0, 0],
        vector_common_parallel = [8, 32, 0], vector_reduction = [0, 0, 8]>

    The vtcm stage, set only on the root, is the dispatch-wide tile staged into
    VTCM. HexagonVTCMTilingPass consumes it and removes it from the tiled
    operations.

    The hmx stage tiles operations in the HMX pipeline into HMX-sized work. On
    the root matmul it tiles batch dimensions to one before HMX conversion; on
    the hmx.tensor_unpack created by the conversion it selects the number of
    HMX output tiles per iteration of the tile grid.

    Shared Codegen tiling-level attributes store the sizes, allowing generic
    interface consumers to keep using this configuration.
  }];
  let parameters = (ins AttrParameter<"DictionaryAttr", "Named tiling stages">:$config);
  let builders = [
    AttrBuilder<(ins "llvm::SmallVector<mlir::NamedAttribute>":$items)>,
  ];
  let extraClassDeclaration = [{
    static Attribute getTilingLevelAttr(MLIRContext *ctx,
                                       ArrayRef<int64_t> tileSizes);

    /// Returns this configuration without `level`, or a null attribute when
    /// no stage remains.
    LoweringConfigAttr withoutTilingLevel(TilingLevel level) const;
  }];
  let hasCustomAssemblyFormat = 1;
  let genVerifyDecl = 1;
}

//===----------------------------------------------------------------------===//
// Profiler zone type.
//===----------------------------------------------------------------------===//

def IREEHexagon_ProfilerZoneAttr :
    EnumAttr<IREEHexagon_Dialect, IREEHexagon_ProfilerZone, "profiler_zone"> {
  let assemblyFormat = "`<` $value `>`";
}

//===----------------------------------------------------------------------===//
// Lowering pipeline.
//===----------------------------------------------------------------------===//

def IREEHexagon_PipelineAttr : AttrDef<IREEHexagon_Dialect, "Pipeline", [
    DeclareAttrInterfaceMethods<IREECodegen_PipelineAttrInterface>]> {
  let mnemonic = "pipeline";
  let summary = "Hexagon lowering pipeline identifier.";
  let description = [{
    Identifies an Hexagon lowering pipeline. Pipeline construction is delegated
    to the builder callback registered by Hexagon codegen.
  }];
  let parameters = (ins
    EnumParameter<IREEHexagon_LoweringPipeline>:$value
  );
  let assemblyFormat = "`<` $value `>`";
}

//===----------------------------------------------------------------------===//
// Dispatch resources.
//===----------------------------------------------------------------------===//

def IREEHexagon_DispatchResourcesAttr :
    AttrDef<IREEHexagon_Dialect, "DispatchResources"> {
  let mnemonic = "dispatch_resources";
  let summary = "Hardware resources a dispatch needs on the DSP.";
  let description = [{
    Records the hardware units and the VTCM a dispatch uses, so the
    DSP part of the runtime can decide which dispatches may run concurrently.
    HexagonAnnotateDispatchResourcesPass measures them on the final IR before
    LLVM conversion and sets the attribute on the `hal.executable.export`;
    serialization encodes it into the Hexagon extension of the executable's
    dispatch attributes.

    `threads` is the maximum number of tasks the dispatch concurrently submits to the
    async thread pool (threads inside a VTCM tile), 1 if it runs
    no tasks, and `kUnboundedThreads` (INT64_MAX) if it cannot be bounded.

    `shared_vtcm_bytes` reserves a fixed shared prefix, separately from each
    worker's private allocations. `ordered_workgroups` enables waits for the
    completed prefix of linear workgroup IDs (x fastest); it requires threads=1.

    `persistent_vtcm_bytes` reserves a fixed prefix inside each worker's
    `vtcm_bytes` that survives entry calls. `pipelined_workgroups` invokes the
    entry once to prepare and once to execute, with one item of lookahead;
    it requires threads=1 and no HMX instructions on the worker.
    `persistent_slot_bytes` is the part of the persistent bytes each of the
    two slots takes, the first or the last, 0 if unknown; with
    `constant_prepare`, the prepare reads only what no dispatch writes, so a
    merged dispatch may run it before the calls ahead of it are done.

    `staged_binding` is the binding whose value the dispatch's producers
    copy as it is, from its byte 0, into the whole of its shared VTCM, -1 if
    none: a merged dispatch that keeps the value resident there makes the copy
    one onto itself. `staging_workgroups` is how many of the dispatch's first
    workgroups do nothing but that copy, 0 if not known: such a dispatch, in
    place, may run them before the calls ahead of it are done.

    `vtcm_bytes` bounds the peak private VTCM each workgroup allocates, 0 if it does not
    use VTCM, and `kUnboundedVTCMBytes` (INT64_MAX) if it cannot be bounded,
    so the dispatch must be treated as needing all of VTCM.

      #iree_hexagon.dispatch_resources<hvx = true, hmx = false,
                                       threads = 1, vtcm_bytes = 1048576>
  }];
  let parameters = (ins
    "bool":$hvx,
    "bool":$hmx,
    "int64_t":$threads,
    "int64_t":$vtcm_bytes,
    DefaultValuedParameter<"int64_t", "0">:$shared_vtcm_bytes,
    DefaultValuedParameter<"bool", "false">:$ordered_workgroups,
    DefaultValuedParameter<"int64_t", "0">:$persistent_vtcm_bytes,
    DefaultValuedParameter<"bool", "false">:$pipelined_workgroups,
    DefaultValuedParameter<"int64_t", "0">:$persistent_slot_bytes,
    DefaultValuedParameter<"bool", "false">:$constant_prepare,
    DefaultValuedParameter<"int64_t", "-1">:$staged_binding,
    DefaultValuedParameter<"int64_t", "0">:$staging_workgroups,
    DefaultValuedParameter<"int64_t", "0">:$input_slot_bytes,
    DefaultValuedParameter<"int64_t", "0">:$ring_release_hmx_count,
    DefaultValuedParameter<"int64_t", "-1">:$ring_leading_producers,
    DefaultValuedParameter<"int64_t", "0">:$ring_vtcm_offset,
    DefaultValuedParameter<"int64_t", "0">:$ring_vtcm_bytes
  );
  let assemblyFormat = [{
    `<` `hvx` `=` $hvx `,` `hmx` `=` $hmx `,`
    `threads` `=` $threads `,` `vtcm_bytes` `=` $vtcm_bytes
    (`,` `shared_vtcm_bytes` `=` $shared_vtcm_bytes^)?
    (`,` `ordered_workgroups` `=` $ordered_workgroups^)?
    (`,` `persistent_vtcm_bytes` `=` $persistent_vtcm_bytes^)?
    (`,` `pipelined_workgroups` `=` $pipelined_workgroups^)?
    (`,` `persistent_slot_bytes` `=` $persistent_slot_bytes^)?
    (`,` `constant_prepare` `=` $constant_prepare^)?
    (`,` `staged_binding` `=` $staged_binding^)?
    (`,` `staging_workgroups` `=` $staging_workgroups^)?
    (`,` `input_slot_bytes` `=` $input_slot_bytes^)?
    (`,` `ring_release_hmx_count` `=` $ring_release_hmx_count^)?
    (`,` `ring_leading_producers` `=` $ring_leading_producers^)?
    (`,` `ring_vtcm_offset` `=` $ring_vtcm_offset^)?
    (`,` `ring_vtcm_bytes` `=` $ring_vtcm_bytes^)? `>`
  }];
  let genVerifyDecl = 1;
  let extraClassDeclaration = [{
    /// Name under which the attribute is stored on the
    /// `hal.executable.export`.
    static constexpr StringLiteral getAttrName() {
      return StringLiteral("iree_hexagon.dispatch_resources");
    }

    /// `vtcm_bytes` of a dispatch whose VTCM use cannot be bounded.
    static constexpr int64_t kUnboundedVTCMBytes =
        std::numeric_limits<int64_t>::max();

    /// `threads` of a dispatch whose tasks in flight cannot be bounded.
    static constexpr int64_t kUnboundedThreads =
        std::numeric_limits<int64_t>::max();
  }];
}

//===----------------------------------------------------------------------===//
// Encoding resolver.
//===----------------------------------------------------------------------===//

def IREEHexagon_EncodingResolverAttr
    : AttrDef<IREEHexagon_Dialect, "EncodingResolver"> {
  let mnemonic = "encoding_resolver";
  let summary = "Packs the weights of HMX matmuls in early data tiling";
  let description = [{
    The encoding resolver of Hexagon targets. With
    `--iree-opt-early-data-tiling`, B of an f16 matmul the HMX schedule takes
    is packed into HMX's tile grid ahead of time; every other operand keeps
    its layout. The layout interfaces are external models, in
    CodeGen/Encoding/HexagonEncodingExternalModels.cpp.
  }];
  let assemblyFormat = "`<` struct(params) `>`";
  let parameters =
      (ins OptionalParameter<"DictionaryAttr",
                             "Executable target configuration, "
                             "used in a pass scope only.">:$configuration);
}

#endif // IREE_HEXAGON_CODEGEN_IR_HEXAGONATTRS
