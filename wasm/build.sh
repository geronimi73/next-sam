#!/bin/sh
set -e
cd "$(dirname "$0")"
emcc sam2.c -o ../public/sam2.wasm \
  -O3 -msimd128 -fno-math-errno -fno-trapping-math \
  --no-entry -sSTANDALONE_WASM \
  -sALLOW_MEMORY_GROWTH=1 -sMAXIMUM_MEMORY=4GB \
  -sEXPORTED_FUNCTIONS=_sam_malloc,_sam_free,_sam_init,_sam_encode,_sam_decode
ls -lh ../public/sam2.wasm
