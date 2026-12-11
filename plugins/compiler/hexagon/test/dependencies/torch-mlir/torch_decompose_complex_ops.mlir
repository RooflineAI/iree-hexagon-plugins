// RUN: iree-opt --split-input-file --pass-pipeline='builtin.module(func.func(torch-decompose-complex-ops))' %s | FileCheck %s

// Torch input decompositions fixed by patches/torch-mlir/. Delete each case
// once its patch is upstream and dropped from patches/torch-mlir/.

// An f16 layer norm accumulates in f32, as PyTorch's kernels do. In f16, the
// sum behind mean(x) overflows for a row of 1024 values around 100, and the
// whole row becomes NaN. The result is rounded to f16 once, at the end.

// CHECK-LABEL: func.func @native_layer_norm_f16(
// CHECK-SAME:      %[[INPUT:.*]]: !torch.vtensor<[4,1024],f16>
// CHECK:         %[[X:.*]] = torch.aten.to.dtype %[[INPUT]], {{.*}} -> !torch.vtensor<[4,1024],f32>
// CHECK:         %[[SUM:.*]] = torch.aten.sum.dim_IntList %[[X]], {{.*}} : !torch.vtensor<[4,1024],f32>, {{.*}} -> !torch.vtensor<[4,1],f32>
// CHECK:         %[[OUT:.*]] = torch.aten.to.dtype {{.*}} : !torch.vtensor<[4,1024],f32>, {{.*}} -> !torch.vtensor<[4,1024],f16>
// CHECK:         return %[[OUT]]
func.func @native_layer_norm_f16(%input: !torch.vtensor<[4,1024],f16>, %weight: !torch.vtensor<[1024],f16>, %bias: !torch.vtensor<[1024],f16>, %eps: !torch.float) -> (!torch.vtensor<[4,1024],f16>, !torch.vtensor<[4,1],f32>, !torch.vtensor<[4,1],f32>) {
  %int1024 = torch.constant.int 1024
  %shape = torch.prim.ListConstruct %int1024 : (!torch.int) -> !torch.list<int>
  %result, %mean, %rstd = torch.aten.native_layer_norm %input, %shape, %weight, %bias, %eps : !torch.vtensor<[4,1024],f16>, !torch.list<int>, !torch.vtensor<[1024],f16>, !torch.vtensor<[1024],f16>, !torch.float -> !torch.vtensor<[4,1024],f16>, !torch.vtensor<[4,1],f32>, !torch.vtensor<[4,1],f32>
  return %result, %mean, %rstd : !torch.vtensor<[4,1024],f16>, !torch.vtensor<[4,1],f32>, !torch.vtensor<[4,1],f32>
}

// -----

// A bool mask index (`x[mask]`, e.g. Qwen3-VL's deepstack
// `h[visual_pos_masks, :]`) selects the positions where the mask is true. The
// mask's dimensions are flattened into one and the mask becomes the integer
// indices of its true elements: a single index tensor. Left alone, the mask
// reached index.Tensor_hacked_twin as if it held indices.

// CHECK-LABEL: func.func @index_bool_mask_rank2(
// CHECK-SAME:      %[[INPUT:.*]]: !torch.vtensor<[1,16,64],f16>, %[[MASK:.*]]: !torch.vtensor<[1,16],i1>
// CHECK:         %[[FLAT:.*]] = torch.aten.view %[[INPUT]], {{.*}} -> !torch.vtensor<[16,64],f16>
// CHECK:         %[[FLATMASK:.*]] = torch.aten.view %[[MASK]], {{.*}} -> !torch.vtensor<[16],i1>
// CHECK:         %[[IDX:.*]] = torch.aten.view {{.*}} -> !torch.vtensor<[?],si64>
// CHECK:         %[[LIST:.*]] = torch.prim.ListConstruct %[[IDX]] : (!torch.vtensor<[?],si64>) -> !torch.list<vtensor>
// CHECK:         torch.aten.index.Tensor_hacked_twin %[[FLAT]], %[[LIST]] : !torch.vtensor<[16,64],f16>, !torch.list<vtensor> -> !torch.vtensor<[?,64],f16>
func.func @index_bool_mask_rank2(%input: !torch.vtensor<[1,16,64],f16>, %mask: !torch.vtensor<[1,16],i1>) -> !torch.vtensor<[?,64],f16> {
  %indices = torch.prim.ListConstruct %mask : (!torch.vtensor<[1,16],i1>) -> !torch.list<optional<vtensor>>
  %0 = torch.aten.index.Tensor %input, %indices : !torch.vtensor<[1,16,64],f16>, !torch.list<optional<vtensor>> -> !torch.vtensor<[?,64],f16>
  return %0 : !torch.vtensor<[?,64],f16>
}
