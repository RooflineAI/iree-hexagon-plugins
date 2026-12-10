# Hexagon MLIR patches

| Patch | Reason |
| --- | --- |
| [Diagnose scalar staging](hexagon_mlir_warn_scalar_staging.patch) | Report the enclosing dispatch and both buffer types when a DDR/VTCM transfer lowers to the scalar copy function. |
| [Share DMA copy legality](hexagon_mlir_share_dma_copy_legality.patch) | Let tiling evaluate the same source and destination memref types as HexmemCpyToDMA. |

Carry these changes until upstreamed or incorporated into the pinned fork.
