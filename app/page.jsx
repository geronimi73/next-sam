"use client";

import React, {
  useState,
  useEffect,
  useRef,
  createContext,
  useCallback,
} from "react";
import { Analytics } from "@vercel/analytics/next";
import { cn } from "@/lib/utils";

// UI
import {
  Card,
  CardContent,
  CardDescription,
  CardFooter,
  CardHeader,
  CardTitle,
} from "@/components/ui/card";
import InputDialog from "@/components/ui/inputdialog";
import HeaderLinks from "@/components/ui/header-links.jsx";
import { Button } from "@/components/ui/button";
import {
  LoaderCircle,
  ImageUp,
  ImageDown,
  Fan,
  Plus,
  Minus,
  RotateCcw,
} from "lucide-react";

// Image manipulations
import {
  resizeCanvas,
  mergeMasks,
  maskImageCanvas,
  resizeAndPadBox,
  canvasToFloat32Array,
  float32ArrayToCanvas,
  sliceTensor,
  maskCanvasToFloat32Array
} from "@/lib/imageutils";

const IMAGE_SIZE = { w: 1024, h: 1024 };
const MASK_SIZE = { w: 256, h: 256 };
const MAX_CANVAS_DIM = 2048;

export default function Home() {
  // state
  const [device, setDevice] = useState(null);
  const [modelReady, setModelReady] = useState(false);
  const [loading, setLoading] = useState(false);
  const [imageEncoded, setImageEncoded] = useState(false);
  const [status, setStatus] = useState("");
  const [clickMode, setClickMode] = useState(1); // 1 = include, 0 = exclude

  // web worker, image and mask
  const samWorker = useRef(null);
  const [image, setImage] = useState(null); // canvas
  const [mask, setMask] = useState(null); // canvas
  const [prevMaskArray, setPrevMaskArray] = useState(null); // Float32Array
  const [imageURL, setImageURL] = useState(
    "https://upload.wikimedia.org/wikipedia/commons/3/38/Flamingos_Laguna_Colorada.jpg"
  );
  const canvasEl = useRef(null);
  const fileInputEl = useRef(null);
  const pointsRef = useRef([]);
  const uploadUrlRef = useRef(null);

  const [stats, setStats] = useState(null);

  // input dialog for custom URLs
  const [inputDialogOpen, setInputDialogOpen] = useState(false);
  const inputDialogDefaultURL = "https://upload.wikimedia.org/wikipedia/commons/9/96/Pro_Air_Martin_404_N255S.jpg"

  // Start decoding, prompt with normalized mouse/touch coords
  const imageClick = (event) => {
    if (!imageEncoded || loading) return;

    event.preventDefault();

    const canvas = canvasEl.current;
    const rect = canvas.getBoundingClientRect();
    const x = ((event.clientX - rect.left) / rect.width) * IMAGE_SIZE.w;
    const y = ((event.clientY - rect.top) / rect.height) * IMAGE_SIZE.h;
    const point = {
      x: Math.max(0, Math.min(IMAGE_SIZE.w, x)),
      y: Math.max(0, Math.min(IMAGE_SIZE.h, y)),
      label: event.button === 2 ? 0 : clickMode,
    };
    pointsRef.current.push(point);

    // do we have a mask already? ie. a refinement click?
    if (prevMaskArray) {
      const maskShape = [1, 1, MASK_SIZE.w, MASK_SIZE.h]

      samWorker.current.postMessage({
        type: "decodeMask",
        data: {
          points: pointsRef.current,
          maskArray: prevMaskArray,
          maskShape: maskShape,
        }
      });      
    } else {
      samWorker.current.postMessage({
        type: "decodeMask",
        data: {
          points: pointsRef.current,
          maskArray: null,
          maskShape: null,
        }
      });      
    }

    setLoading(true);
    setStatus("Decoding");
  };

  // Decoding finished -> parse result and update mask
  const handleDecodingResults = (decodingResults) => {
    // SAM2 returns 3 masks along with IoU scores -> select best one
    const { masks, dims, iouPredictions } = decodingResults;
    const [, , width, height] = dims;
    let bestMaskIdx = 0;
    for (let i = 1; i < iouPredictions.length; i++) {
      if (iouPredictions[i] > iouPredictions[bestMaskIdx]) bestMaskIdx = i;
    }
    const bestMaskArray = sliceTensor({ data: masks, dims }, bestMaskIdx);
    let bestMaskCanvas = float32ArrayToCanvas(bestMaskArray, width, height);
    bestMaskCanvas = resizeCanvas(bestMaskCanvas, IMAGE_SIZE);

    setMask(bestMaskCanvas);
    setPrevMaskArray(bestMaskArray);
  };

  // Handle web worker messages
  const onWorkerMessage = (event) => {
    const { type, data } = event.data;

    if (type == "pong") {
      const { success, device } = data;

      if (success) {
        setDevice(device);
        setModelReady(true);
        setLoading(false);
        setStatus("Loading image");
      } else {
        setLoading(false);
        setStatus("Error (check JS console)");
      }
    } else if (type == "downloadInProgress" || type == "loadingInProgress") {
      setLoading(true);
      setStatus("Loading model");
    } else if (type == "encodeImageDone") {
      // alert(data.durationMs)
      setImageEncoded(true);
      setLoading(false);
      setStatus("Ready. Click on image");
    } else if (type == "decodeMaskResult") {
      handleDecodingResults(data);
      setLoading(false);
      setStatus("Ready. Click on image");
    } else if (type == "stats") {
      setStats(data);
    } else if (type == "error") {
      setLoading(false);
      setStatus(`Error: ${data?.message || "unknown"}`);
    }
  };

  // Crop image with mask (use Blob instead of large base64 data URL for mobile memory)
  const cropClick = () => {
    if (!image || !mask) return;
    maskImageCanvas(image, mask).toBlob((blob) => {
      if (!blob) return;
      const url = URL.createObjectURL(blob);
      const link = document.createElement("a");
      link.href = url;
      link.download = "crop.png";
      document.body.appendChild(link);
      link.click();
      document.body.removeChild(link);
      setTimeout(() => URL.revokeObjectURL(url), 1000);
    }, "image/png");
  };

  // Clear current selection points/mask without re-encoding
  const clearSelection = () => {
    pointsRef.current = [];
    setMask(null);
    setPrevMaskArray(null);
  };

  // Reset all the image-based state: points, mask, offscreen canvases ..
  const resetState = () => {
    pointsRef.current = [];
    setImage(null);
    setMask(null);
    setPrevMaskArray(null);
    setImageEncoded(false);
  };

  // New image: From File
  const handleFileUpload = (e) => {
    const file = e.target.files?.[0];
    if (!file) return;
    if (uploadUrlRef.current) URL.revokeObjectURL(uploadUrlRef.current);
    const dataURL = window.URL.createObjectURL(file);
    uploadUrlRef.current = dataURL;

    resetState();
    setLoading(true);
    setStatus("Loading image");
    setImageURL(dataURL);
    e.target.value = "";
  };

  // New image: From URL
  const handleUrl = (urlText) => {
    if (uploadUrlRef.current) {
      URL.revokeObjectURL(uploadUrlRef.current);
      uploadUrlRef.current = null;
    }
    resetState();
    setLoading(true);
    setStatus("Loading image");
    setImageURL(urlText);
  };

  function handleRequestStats() {
    samWorker.current.postMessage({ type: "stats" });
  }

  // Load web worker
  useEffect(() => {
    if (!samWorker.current) {
      samWorker.current = new Worker(new URL("./worker.js", import.meta.url), {
        type: "module",
      });
      samWorker.current.addEventListener("message", onWorkerMessage);
      const forceBackend = new URLSearchParams(window.location.search).get("backend");
      samWorker.current.postMessage({ type: "ping", data: { forceBackend } });

      setLoading(true);
    }
  }, [onWorkerMessage, handleDecodingResults]);

  // Load image, pad to square (capped at 2048px to prevent mobile camera OOM)
  useEffect(() => {
    if (!imageURL) return;
    let cancelled = false;
    const img = new Image();
    img.crossOrigin = "anonymous";
    img.src = imageURL;
    img.onload = function () {
      if (cancelled) return;
      const largestDim = Math.max(img.naturalWidth, img.naturalHeight);
      const targetDim = Math.min(largestDim, MAX_CANVAS_DIM);
      const box = resizeAndPadBox(
        { h: img.naturalHeight, w: img.naturalWidth },
        { h: targetDim, w: targetDim }
      );

      const canvas = document.createElement("canvas");
      canvas.width = targetDim;
      canvas.height = targetDim;

      canvas
        .getContext("2d")
        .drawImage(
          img,
          0,
          0,
          img.naturalWidth,
          img.naturalHeight,
          box.x,
          box.y,
          box.w,
          box.h
        );
      setImage(canvas);
    };
    img.onerror = function () {
      if (cancelled) return;
      setLoading(false);
      setStatus("Failed to load image");
    };
    return () => {
      cancelled = true;
    };
  }, [imageURL]);

  // Revoke any uploaded blob URL on unmount
  useEffect(() => {
    return () => {
      if (uploadUrlRef.current) URL.revokeObjectURL(uploadUrlRef.current);
    };
  }, []);

  // Auto-encode whenever model is ready and image loads/changes
  useEffect(() => {
    if (!modelReady || !image || !samWorker.current) return;
    const payload = canvasToFloat32Array(resizeCanvas(image, IMAGE_SIZE));
    samWorker.current.postMessage(
      { type: "encodeImage", data: payload },
      [payload.float32Array.buffer]
    );
    setImageEncoded(false);
    setLoading(true);
    setStatus("Encoding");
  }, [modelReady, image]);

  // Redraw display canvas whenever image or mask changes (includes point markers)
  useEffect(() => {
    const canvas = canvasEl.current;
    if (!canvas) return;
    const ctx = canvas.getContext("2d");
    ctx.clearRect(0, 0, canvas.width, canvas.height);
    if (!image) return;

    ctx.drawImage(
      image,
      0,
      0,
      image.width,
      image.height,
      0,
      0,
      canvas.width,
      canvas.height
    );
    if (mask) {
      ctx.globalAlpha = 0.7;
      ctx.drawImage(
        mask,
        0,
        0,
        mask.width,
        mask.height,
        0,
        0,
        canvas.width,
        canvas.height
      );
      ctx.globalAlpha = 1;
    }
    for (const pt of pointsRef.current) {
      const px = (pt.x / IMAGE_SIZE.w) * canvas.width;
      const py = (pt.y / IMAGE_SIZE.h) * canvas.height;
      ctx.beginPath();
      ctx.arc(px, py, 6, 0, Math.PI * 2);
      ctx.fillStyle = pt.label === 1 ? "#22c55e" : "#ef4444";
      ctx.fill();
      ctx.lineWidth = 2;
      ctx.strokeStyle = "#ffffff";
      ctx.stroke();
    }
  }, [mask, image]);

  return (
    <div className="flex flex-col items-center justify-center min-h-screen bg-background p-2 sm:p-4">
      <Card className="w-full max-w-2xl">
        <HeaderLinks
          githubUrl="https://github.com/geronimi73/next-sam"
          blogUrl="https://geronimo-labs.com/blog/"
        />
        <CardHeader className="p-4 sm:p-6">
          <CardTitle>
            <div className="flex flex-col gap-2">
              <p className="text-lg sm:text-xl leading-tight">
                Clientside Image Segmentation with WebGPU / WASM and Meta's SAM2
              </p>
              <p
                className={cn(
                  "flex gap-1.5 items-center text-sm font-medium",
                  device ? "visible" : "invisible"
                )}
              >
                <Fan
                  color="#000"
                  className="w-4 h-4 sm:w-5 sm:h-5 animate-[spin_2.5s_linear_infinite] direction-reverse shrink-0"
                />
                Running on {device}
              </p>
            </div>
          </CardTitle>
          <CardDescription className="text-sm text-muted-foreground space-y-1 pt-1">
            <p>
              Cut out any object from a photo — entirely in your browser, nothing is uploaded to a server.
              The model runs locally using custom WebGPU shaders (with a standalone WebAssembly fallback)
              and Meta's{" "}
              <a
                href="https://ai.meta.com/sam2"
                target="_blank"
                rel="noopener noreferrer"
                className="underline hover:text-foreground"
              >
                SAM2
              </a>.
            </p>
            <p>
              <strong>How to use:</strong> Upload an image or paste a URL → tap or click objects to include, switch to <em>Exclude</em> (or right-click on desktop) to remove areas → download the crop.
            </p>
          </CardDescription>
        </CardHeader>
        <CardContent className="p-4 pt-0 sm:p-6 sm:pt-0">
          <div className="w-full max-w-[512px] mx-auto flex flex-col gap-2.5">
            <div className="flex flex-col-reverse sm:flex-row sm:items-center sm:justify-between gap-2">
              <div className="flex items-center justify-between sm:justify-start gap-1.5">
                <div className="inline-flex items-center rounded-md bg-muted p-0.5" role="group" aria-label="Selection mode">
                  <button
                    type="button"
                    className={cn(
                      "inline-flex items-center gap-1 h-7 px-2.5 text-xs font-medium rounded-sm transition-colors disabled:opacity-50",
                      clickMode === 1
                        ? "bg-background text-foreground shadow-sm"
                        : "text-muted-foreground hover:text-foreground"
                    )}
                    onClick={() => setClickMode(1)}
                    disabled={!imageEncoded}
                  >
                    <Plus className="w-3.5 h-3.5 text-green-600" /> Include
                  </button>
                  <button
                    type="button"
                    className={cn(
                      "inline-flex items-center gap-1 h-7 px-2.5 text-xs font-medium rounded-sm transition-colors disabled:opacity-50",
                      clickMode === 0
                        ? "bg-background text-foreground shadow-sm"
                        : "text-muted-foreground hover:text-foreground"
                    )}
                    onClick={() => setClickMode(0)}
                    disabled={!imageEncoded}
                  >
                    <Minus className="w-3.5 h-3.5 text-red-500" /> Exclude
                  </button>
                </div>
                <Button
                  size="sm"
                  variant="ghost"
                  className="h-8 px-2 text-xs text-muted-foreground"
                  onClick={clearSelection}
                  disabled={mask == null && pointsRef.current.length === 0}
                >
                  <RotateCcw className="w-3.5 h-3.5" /> Clear
                </Button>
              </div>
              <div className="grid grid-cols-3 sm:flex items-center gap-1.5">
                <Button
                  size="sm"
                  variant="outline"
                  className="h-8 px-2.5 text-xs"
                  onClick={() => { fileInputEl.current.click(); }}
                  disabled={loading}
                >
                  <ImageUp className="w-3.5 h-3.5" /> Upload
                </Button>
                <Button
                  size="sm"
                  variant="outline"
                  className="h-8 px-2.5 text-xs"
                  onClick={() => { setInputDialogOpen(true); }}
                  disabled={loading}
                >
                  <ImageUp className="w-3.5 h-3.5" /> URL
                </Button>
                <Button
                  size="sm"
                  variant="default"
                  className="h-8 px-2.5 text-xs"
                  onClick={cropClick}
                  disabled={mask == null}
                >
                  <ImageDown className="w-3.5 h-3.5" /> Crop
                </Button>
              </div>
            </div>
            <canvas
              ref={canvasEl}
              width={512}
              height={512}
              className="w-full aspect-square rounded-md border touch-manipulation select-none cursor-crosshair"
              onClick={imageClick}
              onContextMenu={(event) => {
                event.preventDefault();
                imageClick(event);
              }}
            />
            <div className="flex items-center justify-between gap-2 pt-0.5">
              <div className="flex items-center gap-1.5 text-xs font-medium text-muted-foreground min-h-[20px]">
                {loading && <LoaderCircle className="animate-spin w-3.5 h-3.5 shrink-0" />}
                <span>{status}</span>
              </div>
              <Button
                onClick={handleRequestStats}
                variant="ghost"
                size="sm"
                className="h-7 px-2 text-xs text-muted-foreground"
              >
                Stats
              </Button>
            </div>
            {stats != null && (
              <pre className="p-3 border rounded-md bg-muted text-xs overflow-x-auto">
                {JSON.stringify(stats, null, 2)}
              </pre>
            )}
          </div>
        </CardContent>
      </Card>
      <InputDialog 
        open={inputDialogOpen} 
        setOpen={setInputDialogOpen} 
        submitCallback={handleUrl}
        defaultURL={inputDialogDefaultURL}
        />
      <input 
        ref={fileInputEl} 
        hidden="True" 
        accept="image/*" 
        type='file' 
        onInput={handleFileUpload} 
        />
      <Analytics />
      <footer className="mt-8 pb-2 text-center text-xs text-muted-foreground">
        Powered by{" "}
        <a
          href="https://github.com/facebookresearch/sam2"
          target="_blank"
          rel="noopener noreferrer"
          className="underline hover:text-foreground"
        >
          SAM2
        </a>{" "}
        by Meta, licensed{" "}
        <a
          href="https://github.com/facebookresearch/sam2/blob/main/LICENSE"
          target="_blank"
          rel="license noreferrer"
          className="underline hover:text-foreground"
        >
          Apache 2.0
        </a>
        . Built by{" "}
        <a
          href="https://geronimo-labs.com"
          target="_blank"
          rel="noopener"
          className="underline hover:text-foreground"
        >
          Geronimo Labs
        </a>
        .
      </footer>
    </div>
  );
}
