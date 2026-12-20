# Client-side image segmentation with SAM2
This is a Next.js application that performs image segmentation using Meta's Segment Anything Model V2 (SAM2) with custom WebGPU (WGSL) shaders and a standalone WebAssembly (SIMD128) fallback. All processing runs on the client side.

Demo at [sam2-seven.vercel.app](https://sam2-seven.vercel.app/)

https://github.com/user-attachments/assets/0d3b9f3b-2ab1-4627-9662-fca1a7cc2289

# Features
* Utilizes [Meta's SAM2 model](https://ai.meta.com/blog/segment-anything-2/) (`sam2_hiera_tiny`) for image encoding and mask decoding
* Custom WebGPU compute shaders (`app/sam2-webgpu.js`) and a standalone WASM (`wasm/sam2.c` → `public/sam2.wasm`, 65 KB) 
* Single ~60 MB flat FP16 weights file (`sam2_hiera_tiny_fp16.bin`, hosted on [g-ronimo/sam2-tiny](https://huggingface.co/g-ronimo/sam2-tiny))
* Client-side model caching via IndexedDB
* Automatic image encoding as soon as an image loads or changes
* Upload or load from URL, Include/Exclude mode toggle, and PNG crop download

# Installation
Clone the repository:

```
git clone https://github.com/geronimi73/next-sam
cd next-sam
npm install
npm run dev
```

Open your browser and visit http://localhost:3000

Optional rebuild steps:
* Regenerate weights: `python3 scripts/export_sam2.py`
* Rebuild the WASM fallback (requires Emscripten): `./wasm/build.sh`

# Acknowledgements
* [Meta's Segment Anything Model 2](https://ai.meta.com/blog/segment-anything-2/)
* [@raedle](https://github.com/raedle) for adding [positive/negative clicks](https://github.com/geronimi73/next-sam/pull/1)
* [Shadcn/ui components](https://ui.shadcn.com/)
* https://github.com/ibaiGorordo/ONNX-SAM2-Segment-Anything
* https://github.com/lucasgelfond/webgpu-sam2
* https://github.com/microsoft/onnxruntime-inference-examples
