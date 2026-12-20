import { SAM2 } from "./SAM2";

const sam = new SAM2();

const stats = {
  device: "unknown",
  downloadModelsTime: [],
  encodeImageTimes: [],
  decodeTimes: [],
};

self.onmessage = async (e) => {
  const { type, data } = e.data;

  if (type === "ping") {
    self.postMessage({ type: "downloadInProgress" });
    const startTime = performance.now();
    await sam.downloadModels();
    stats.downloadModelsTime.push(performance.now() - startTime);

    self.postMessage({ type: "loadingInProgress" });
    const report = await sam.createSessions(data?.forceBackend);
    stats.device = report.device;

    self.postMessage({ type: "pong", data: report });
    self.postMessage({ type: "stats", data: stats });
  } else if (type === "encodeImage") {
    try {
      const startTime = performance.now();
      await sam.encodeImage(data.float32Array);
      const durationMs = performance.now() - startTime;
      stats.encodeImageTimes.push(durationMs);

      self.postMessage({
        type: "encodeImageDone",
        data: { durationMs },
      });
      self.postMessage({ type: "stats", data: stats });
    } catch (err) {
      self.postMessage({
        type: "error",
        data: { message: err?.message || String(err) },
      });
    }
  } else if (type === "decodeMask") {
    try {
      const { points, maskArray } = data;
      const startTime = performance.now();
      const res = await sam.decode(points, maskArray);
      stats.decodeTimes.push(performance.now() - startTime);

      self.postMessage(
        { type: "decodeMaskResult", data: res },
        [res.masks.buffer, res.iouPredictions.buffer]
      );
      self.postMessage({ type: "stats", data: stats });
    } catch (err) {
      self.postMessage({
        type: "error",
        data: { message: err?.message || String(err) },
      });
    }
  } else if (type === "stats") {
    self.postMessage({ type: "stats", data: stats });
  } else {
    throw new Error(`Unknown message type: ${type}`);
  }
};
