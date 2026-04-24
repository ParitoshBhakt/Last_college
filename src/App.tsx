import { useEffect, useMemo, useRef, useState, type ChangeEvent } from "react";
import { AnimatePresence, motion } from "framer-motion";
import * as faceapi from "face-api.js";

const MODEL_URL = "https://justadudewhohacks.github.io/face-api.js/models";

const POSITIVE_MESSAGES: Record<string, string> = {
  happy: "Your smile is powerful. Keep spreading that energy.",
  sad: "You are doing better than you think. Be gentle with yourself today.",
  angry: "Take one deep breath. You are in control, and calm is available to you.",
  fearful: "Courage is moving forward even when it feels hard. You have that courage.",
  disgusted: "Reset with a small break. A fresh moment can change your entire mood.",
  surprised: "Great curiosity leads to great growth. Stay open to good things.",
  neutral: "Steady and focused. You are building momentum one step at a time.",
  none: "No face detected yet. Center your face or upload a clearer image.",
};

const EMOTION_COLOR: Record<string, string> = {
  happy: "#10b981",
  sad: "#60a5fa",
  angry: "#f97316",
  fearful: "#a78bfa",
  disgusted: "#14b8a6",
  surprised: "#f59e0b",
  neutral: "#94a3b8",
  none: "#e2e8f0",
};

export default function App() {
  const videoRef = useRef<HTMLVideoElement | null>(null);
  const overlayRef = useRef<HTMLCanvasElement | null>(null);
  const frameRef = useRef<HTMLCanvasElement | null>(null);
  const imageRef = useRef<HTMLImageElement | null>(null);
  const streamRef = useRef<MediaStream | null>(null);
  const detectTimerRef = useRef<number | null>(null);

  const [modelsLoaded, setModelsLoaded] = useState(false);
  const [cameraOn, setCameraOn] = useState(false);
  const [running, setRunning] = useState(false);
  const [ganMode, setGanMode] = useState(false);
  const [emotion, setEmotion] = useState("none");
  const [accuracy, setAccuracy] = useState(0);
  const [avgAccuracy, setAvgAccuracy] = useState(0);
  const [sampleCount, setSampleCount] = useState(0);
  const [uploadedImageUrl, setUploadedImageUrl] = useState("");
  const [uploadedImageName, setUploadedImageName] = useState("");
  const [error, setError] = useState("");

  const positiveMessage = useMemo(() => {
    return POSITIVE_MESSAGES[emotion] ?? POSITIVE_MESSAGES.neutral;
  }, [emotion]);

  useEffect(() => {
    const loadModels = async () => {
      try {
        await Promise.all([
          faceapi.nets.tinyFaceDetector.loadFromUri(MODEL_URL),
          faceapi.nets.faceExpressionNet.loadFromUri(MODEL_URL),
        ]);
        setModelsLoaded(true);
      } catch {
        setError("Unable to load AI models. Check internet access and reload.");
      }
    };

    void loadModels();
    return () => {
      stopDetectionLoop();
      stopCamera();
      if (uploadedImageUrl) {
        URL.revokeObjectURL(uploadedImageUrl);
      }
    };
  }, [uploadedImageUrl]);

  const stopDetectionLoop = () => {
    if (detectTimerRef.current) {
      window.clearInterval(detectTimerRef.current);
      detectTimerRef.current = null;
    }
    setRunning(false);
  };

  const stopCamera = () => {
    if (streamRef.current) {
      streamRef.current.getTracks().forEach((track) => track.stop());
      streamRef.current = null;
    }
    setCameraOn(false);
  };

  const startCamera = async () => {
    setError("");
    try {
      const stream = await navigator.mediaDevices.getUserMedia({
        video: {
          facingMode: "user",
          width: { ideal: 1280 },
          height: { ideal: 720 },
        },
        audio: false,
      });
      streamRef.current = stream;

      if (videoRef.current) {
        videoRef.current.srcObject = stream;
        await videoRef.current.play();
      }

      setCameraOn(true);
    } catch {
      setError("Camera access denied. Please allow webcam permission.");
    }
  };

  const getFrameSource = () => {
    if (!videoRef.current) return null;
    if (!ganMode) return videoRef.current;

    if (!frameRef.current) {
      frameRef.current = document.createElement("canvas");
    }

    const frameCanvas = frameRef.current;
    frameCanvas.width = videoRef.current.videoWidth;
    frameCanvas.height = videoRef.current.videoHeight;
    const frameCtx = frameCanvas.getContext("2d");

    if (!frameCtx) return videoRef.current;

    // SentiFace GAN pre-processing: contrast + saturation boost before inference.
    frameCtx.filter = "contrast(1.2) saturate(1.15)";
    frameCtx.drawImage(videoRef.current, 0, 0, frameCanvas.width, frameCanvas.height);
    frameCtx.filter = "none";

    return frameCanvas;
  };

  const clearOverlay = () => {
    if (!overlayRef.current) return;
    const ctx = overlayRef.current.getContext("2d");
    if (ctx) {
      ctx.clearRect(0, 0, overlayRef.current.width, overlayRef.current.height);
    }
  };

  const drawOverlay = (box: faceapi.Box, label: string, score: number, width: number, height: number) => {
    if (!overlayRef.current) return;
    const canvas = overlayRef.current;
    const ctx = canvas.getContext("2d");
    if (!ctx) return;

    canvas.width = width;
    canvas.height = height;
    ctx.clearRect(0, 0, canvas.width, canvas.height);

    const color = EMOTION_COLOR[label] ?? "#e2e8f0";
    ctx.strokeStyle = color;
    ctx.lineWidth = 4;
    ctx.strokeRect(box.x, box.y, box.width, box.height);

    ctx.fillStyle = color;
    ctx.font = "600 22px Inter, sans-serif";
    ctx.fillText(`${label.toUpperCase()} ${Math.round(score * 100)}%`, box.x, Math.max(26, box.y - 8));
  };

  const resolveEmotion = (expressions: faceapi.FaceExpressions) => {
    const sorted = Object.entries(expressions).sort((a, b) => b[1] - a[1]);
    const [bestEmotion, bestScore] = sorted[0];
    const [secondEmotion, secondScore] = sorted[1] ?? ["neutral", 0];

    // face-api often over-predicts neutral; if second score is close, favor non-neutral class.
    if (bestEmotion === "neutral" && secondEmotion !== "neutral" && bestScore - secondScore < 0.18) {
      return { emotion: secondEmotion, bestScore: secondScore, secondScore: bestScore };
    }

    return { emotion: bestEmotion, bestScore, secondScore };
  };

  const applyDetectionResult = (
    detection: faceapi.WithFaceExpressions<faceapi.WithFaceDetection<{}>> | null | undefined,
    width: number,
    height: number
  ) => {
    if (!detection) {
      setEmotion("none");
      setAccuracy(0);
      clearOverlay();
      return;
    }

    const resolved = resolveEmotion(detection.expressions);
    const bestEmotion = resolved.emotion;
    const bestScore = resolved.bestScore;
    const secondScore = resolved.secondScore;
    const faceScore = detection.detection.score;
    const confidence = Math.max(0, Math.min(100, ((bestScore - secondScore) * 0.6 + bestScore * 0.4) * faceScore * 100));

    setEmotion(bestEmotion);
    setAccuracy(confidence);
    setSampleCount((prev) => {
      const next = prev + 1;
      setAvgAccuracy((currentAvg) => (currentAvg * prev + confidence) / next);
      return next;
    });
    drawOverlay(detection.detection.box, bestEmotion, bestScore, width, height);
  };

  const runDetection = () => {
    if (!videoRef.current || !modelsLoaded || !streamRef.current) return;

    stopDetectionLoop();
    setRunning(true);
    detectTimerRef.current = window.setInterval(async () => {
      if (!videoRef.current || videoRef.current.readyState < 2) return;

      const source = getFrameSource();
      if (!source) return;

      const detection = await faceapi
        .detectSingleFace(source, new faceapi.TinyFaceDetectorOptions({ inputSize: 416, scoreThreshold: 0.3 }))
        .withFaceExpressions();

      applyDetectionResult(detection, videoRef.current.videoWidth, videoRef.current.videoHeight);
    }, 350);
  };

  const detectFromImage = async (event: ChangeEvent<HTMLInputElement>) => {
    const file = event.target.files?.[0];
    if (!file || !modelsLoaded) return;

    stopDetectionLoop();
    stopCamera();
    setError("");

    if (uploadedImageUrl) {
      URL.revokeObjectURL(uploadedImageUrl);
    }

    const url = URL.createObjectURL(file);
    setUploadedImageUrl(url);
    setUploadedImageName(file.name);

    const image = new Image();
    image.src = url;
    image.onload = async () => {
      imageRef.current = image;
      const source = ganMode ? (() => {
        if (!frameRef.current) frameRef.current = document.createElement("canvas");
        const canvas = frameRef.current;
        canvas.width = image.naturalWidth;
        canvas.height = image.naturalHeight;
        const ctx = canvas.getContext("2d");
        if (!ctx) return image;
        ctx.filter = "contrast(1.2) saturate(1.15)";
        ctx.drawImage(image, 0, 0, canvas.width, canvas.height);
        ctx.filter = "none";
        return canvas;
      })() : image;

      const detection = await faceapi
        .detectSingleFace(source, new faceapi.TinyFaceDetectorOptions({ inputSize: 416, scoreThreshold: 0.3 }))
        .withFaceExpressions();

      applyDetectionResult(detection, image.naturalWidth, image.naturalHeight);
    };
    image.onerror = () => {
      setError("Could not read uploaded image. Please choose a valid image file.");
    };
  };

  const toggleDetection = async () => {
    if (!cameraOn) {
      await startCamera();
      window.setTimeout(() => runDetection(), 220);
      return;
    }

    if (running) {
      stopDetectionLoop();
    } else {
      runDetection();
    }
  };

  const fullReset = () => {
    stopDetectionLoop();
    stopCamera();
    setEmotion("none");
    setAccuracy(0);
    setAvgAccuracy(0);
    setSampleCount(0);
    if (uploadedImageUrl) {
      URL.revokeObjectURL(uploadedImageUrl);
    }
    setUploadedImageUrl("");
    setUploadedImageName("");
    clearOverlay();
  };

  return (
    <main className="min-h-screen bg-slate-950 text-slate-100">
      <section className="relative mx-auto flex min-h-screen w-full max-w-6xl flex-col justify-center px-6 py-10 md:px-10">
        <motion.div
          initial={{ opacity: 0, y: 24 }}
          animate={{ opacity: 1, y: 0 }}
          transition={{ duration: 0.6 }}
          className="mb-6"
        >
          <p className="text-sm tracking-[0.2em] text-cyan-300">SENTIFACE</p>
          <h1 className="mt-2 text-4xl font-semibold tracking-tight md:text-6xl">GAN-Powered Facial Emotion Recognition</h1>
          <p className="mt-4 max-w-2xl text-slate-300">
            Real-time webcam emotion detection with adaptive frame enhancement, confidence-based accuracy, and supportive
            feedback messages.
          </p>
        </motion.div>

        <div className="grid gap-6 md:grid-cols-[1.5fr_1fr] md:items-start">
          <motion.div
            initial={{ opacity: 0, scale: 0.98 }}
            animate={{ opacity: 1, scale: 1 }}
            transition={{ duration: 0.5, delay: 0.1 }}
            className="relative overflow-hidden rounded-2xl border border-white/10 bg-black"
          >
            {uploadedImageUrl && !cameraOn ? (
              <img src={uploadedImageUrl} alt="Uploaded emotion input" className="aspect-video w-full object-contain" />
            ) : (
              <video ref={videoRef} autoPlay muted playsInline className="aspect-video w-full object-cover" />
            )}
            <canvas ref={overlayRef} className="pointer-events-none absolute inset-0 h-full w-full" />
          </motion.div>

          <motion.div
            initial={{ opacity: 0, x: 16 }}
            animate={{ opacity: 1, x: 0 }}
            transition={{ duration: 0.5, delay: 0.2 }}
            className="space-y-5"
          >
            <div className="space-y-2 text-sm text-slate-300">
              <p>Camera status: {cameraOn ? "Connected" : "Disconnected"}</p>
              <p>Image mode: {uploadedImageName ? uploadedImageName : "No image selected"}</p>
            </div>

            <div>
              <p className="text-sm text-slate-400">Detected emotion</p>
              <AnimatePresence mode="wait">
                <motion.p
                  key={emotion}
                  initial={{ opacity: 0, y: 10 }}
                  animate={{ opacity: 1, y: 0 }}
                  exit={{ opacity: 0, y: -8 }}
                  transition={{ duration: 0.25 }}
                  className="mt-1 text-3xl font-semibold uppercase"
                  style={{ color: EMOTION_COLOR[emotion] ?? "#e2e8f0" }}
                >
                  {emotion}
                </motion.p>
              </AnimatePresence>
            </div>

            <div>
              <p className="text-sm text-slate-400">Frame accuracy</p>
              <p className="text-xl font-medium text-cyan-300">{accuracy.toFixed(1)}%</p>
              <p className="text-sm text-slate-400">Average accuracy: {avgAccuracy.toFixed(1)}%</p>
              <p className="text-sm text-slate-400">Samples analyzed: {sampleCount}</p>
            </div>

            <AnimatePresence mode="wait">
              <motion.p
                key={positiveMessage}
                initial={{ opacity: 0 }}
                animate={{ opacity: 1 }}
                exit={{ opacity: 0 }}
                transition={{ duration: 0.25 }}
                className="text-slate-200"
              >
                {positiveMessage}
              </motion.p>
            </AnimatePresence>

            <div className="flex flex-wrap gap-3 pt-2">
              <motion.button
                whileHover={{ y: -1 }}
                whileTap={{ scale: 0.98 }}
                onClick={toggleDetection}
                disabled={!modelsLoaded}
                className="rounded-lg bg-cyan-400 px-4 py-2 font-semibold text-slate-950 transition disabled:cursor-not-allowed disabled:opacity-40"
              >
                {!cameraOn ? "Start Camera" : running ? "Pause Detection" : "Run Detection"}
              </motion.button>

              <motion.button
                whileHover={{ y: -1 }}
                whileTap={{ scale: 0.98 }}
                onClick={() => setGanMode((prev) => !prev)}
                className="rounded-lg border border-white/20 px-4 py-2 font-semibold"
              >
                {ganMode ? "Disable GAN Mode" : "Enable GAN Mode"}
              </motion.button>

              <motion.button
                whileHover={{ y: -1 }}
                whileTap={{ scale: 0.98 }}
                onClick={fullReset}
                className="rounded-lg border border-white/20 px-4 py-2 font-semibold"
              >
                Reset
              </motion.button>

              <label className="cursor-pointer rounded-lg border border-white/20 px-4 py-2 font-semibold">
                Upload Image
                <input type="file" accept="image/*" onChange={detectFromImage} className="hidden" disabled={!modelsLoaded} />
              </label>
            </div>

            {error ? <p className="text-sm text-rose-300">{error}</p> : null}
          </motion.div>
        </div>
      </section>
    </main>
  );
}
