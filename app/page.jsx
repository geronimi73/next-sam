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
  Crop,
  ImageUp,
  ImageDown,
  LoaderPinwheel,
  Fan,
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

export default function Home() {
  // state
  const [device, setDevice] = useState(null);
  const [modelReady, setModelReady] = useState(false);
  const [loading, setLoading] = useState(false);
  const [imageEncoded, setImageEncoded] = useState(false);
  const [status, setStatus] = useState("");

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

  const [stats, setStats] = useState(null);

  // input dialog for custom URLs
  const [inputDialogOpen, setInputDialogOpen] = useState(false);
  const inputDialogDefaultURL = "https://upload.wikimedia.org/wikipedia/commons/9/96/Pro_Air_Martin_404_N255S.jpg"

  // Start decoding, prompt with mouse coords
  const imageClick = (event) => {
    if (!imageEncoded || loading) return;

    event.preventDefault();
    console.log(event.button);

    const canvas = canvasEl.current;
    const rect = event.target.getBoundingClientRect();

    // input image will be resized to 1024x1024 -> normalize mouse pos to 1024x1024
    const point = {
      x: ((event.clientX - rect.left) / canvas.width) * IMAGE_SIZE.w,
      y: ((event.clientY - rect.top) / canvas.height) * IMAGE_SIZE.h,
      label: event.button === 0 ? 1 : 0,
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
    }
  };

  // Crop image with mask
  const cropClick = (event) => {
    const link = document.createElement("a");
    link.href = maskImageCanvas(image, mask).toDataURL();
    link.download = "crop.png";

    document.body.appendChild(link);
    link.click();
    document.body.removeChild(link);
  };

  // Reset all the image-based state: points, mask, offscreen canvases .. 
  const resetState = () => {
    pointsRef.current = [];
    setImage(null);
    setMask(null);
    setPrevMaskArray(null);
    setImageEncoded(false);
  }

  // New image: From File
  const handleFileUpload = (e) => {
    const file = e.target.files?.[0];
    if (!file) return;
    const dataURL = window.URL.createObjectURL(file);

    resetState();
    setStatus("Loading image");
    setImageURL(dataURL);
    e.target.value = "";
  }

  // New image: From URL 
  const handleUrl = (urlText) => {
    resetState();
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

  // Load image, pad to square and store in offscreen canvas
  useEffect(() => {
    if (!imageURL) return;
    let cancelled = false;
    const img = new Image();
    img.crossOrigin = "anonymous";
    img.src = imageURL;
    img.onload = function () {
      if (cancelled) return;
      const largestDim =
        img.naturalWidth > img.naturalHeight
          ? img.naturalWidth
          : img.naturalHeight;
      const box = resizeAndPadBox(
        { h: img.naturalHeight, w: img.naturalWidth },
        { h: largestDim, w: largestDim }
      );

      const canvas = document.createElement("canvas");
      canvas.width = largestDim;
      canvas.height = largestDim;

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
    return () => {
      cancelled = true;
    };
  }, [imageURL]);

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

  // Offscreen canvas changed, draw it
  useEffect(() => {
    if (image) {
      const canvas = canvasEl.current;
      const ctx = canvas.getContext("2d");
      ctx.clearRect(0, 0, canvas.width, canvas.height);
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
    }
  }, [image]);

  // Mask changed, draw original image and mask on top with some alpha
  useEffect(() => {
    if (mask) {
      const canvas = canvasEl.current;
      const ctx = canvas.getContext("2d");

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
  }, [mask, image]);

  return (
    <div className="flex flex-col items-center justify-center min-h-screen bg-background p-4">
      <Card className="w-full max-w-2xl">
        <HeaderLinks
          githubUrl="https://github.com/geronimi73/next-sam"
          blogUrl="https://geronimo-labs.com/blog/"
        />
        <CardHeader>
          <CardTitle>
            <div className="flex flex-col gap-2">
              <p>
                Clientside Image Segmentation with WebGPU / WASM and Meta's SAM2
              </p>
              <p
                className={cn(
                  "flex gap-1 items-center",
                  device ? "visible" : "invisible"
                )}
              >
                <Fan
                  color="#000"
                  className="w-6 h-6 animate-[spin_2.5s_linear_infinite] direction-reverse"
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
              <strong>How to use:</strong> Upload an image or paste a URL → left-click objects to select, right-click to deselect → download the crop.
            </p>
          </CardDescription>
        </CardHeader>
        <CardContent>
          <div className="flex flex-col gap-4">
            <div className="flex justify-between gap-4">
              <div className="flex items-center gap-2 text-sm font-medium text-muted-foreground">
                {loading && <LoaderCircle className="animate-spin w-5 h-5" />}
                <span>{status}</span>
              </div>
              <div className="flex gap-1">
                <Button 
                  onClick={()=>{fileInputEl.current.click()}} 
                  variant="secondary" 
                  disabled={loading}>
                  <ImageUp/> Upload
                </Button>
                <Button
                    onClick={()=>{setInputDialogOpen(true)}}
                    variant="secondary"
                    disabled={loading}
                  >
                  <ImageUp/> From URL
                </Button>
                <Button 
                  onClick={cropClick} 
                  disabled={mask==null}
                  variant="secondary">
                  <ImageDown/> Crop
                </Button>
              </div>
            </div>
            <div className="flex justify-center">
              <canvas
                ref={canvasEl}
                width={512}
                height={512}
                onClick={imageClick}
                onContextMenu={(event) => {
                  event.preventDefault();
                  imageClick(event);
                }}
              />
            </div>
          </div>
        </CardContent>
        <div className="flex flex-col p-4 gap-2">
          <Button onClick={handleRequestStats} variant="secondary">
            Print stats
          </Button>
          <pre className="p-4 border-gray-600 bg-gray-100">
            {stats != null && JSON.stringify(stats, null, 2)}
          </pre>
        </div>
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
