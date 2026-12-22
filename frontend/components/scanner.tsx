"use client";

import { type PointerEvent, useEffect, useEffectEvent, useRef, useState } from "react";
import { Scramble } from "./scramble";

const MAX_BYTES = 10 * 1024 * 1024;
const TIMEOUT_MS = 30_000;
const SAMPLES = [
  { src: "/samples/tumor-1.jpg", label: "Tumor" },
  { src: "/samples/healthy-1.jpg", label: "Healthy" },
  { src: "/samples/tumor-2.jpg", label: "Tumor" },
  { src: "/samples/healthy-2.jpg", label: "Healthy" },
];

type Status =
  | { state: "empty" | "working" }
  | { state: "done"; tumor: boolean; score: number; heatmap?: string }
  | { state: "error"; message: string };

export function Scanner() {
  const [status, setStatus] = useState<Status>({ state: "empty" });
  const [preview, setPreview] = useState<string | null>(null);
  const [size, setSize] = useState("");
  const [showHeatmap, setShowHeatmap] = useState(true);
  const [dragging, setDragging] = useState(false);
  const tile = useRef<HTMLElement>(null);
  const latest = useRef(0); // ignores replies for a scan that has since been replaced

  // Free each preview once it is replaced.
  useEffect(() => () => { if (preview) URL.revokeObjectURL(preview); }, [preview]);

  function fail(message: string) {
    setStatus({ state: "error", message });
  }

  function reject(message: string) {
    setPreview(null);
    fail(message);
  }

  async function analyze(file: Blob) {
    const id = ++latest.current;
    if (!["image/jpeg", "image/png"].includes(file.type)) {
      return reject("That file type won't work. Use a JPG or PNG.");
    }
    if (file.size > MAX_BYTES) return reject("That image is over 10 MB. Try a smaller one.");

    setSize("");
    setPreview(URL.createObjectURL(file));
    setStatus({ state: "working" });
    tile.current?.scrollIntoView({ block: "nearest" });

    try {
      const body = new FormData();
      body.append("file", file, "scan");
      const signal = AbortSignal.timeout(TIMEOUT_MS);
      const res = await fetch("/predict", { method: "POST", body, signal });
      if (id !== latest.current) return;
      if (res.status === 400) {
        return reject("That file couldn't be read as an image. Try another one.");
      }
      if (!res.ok) throw new Error(`Status ${res.status}`);
      const { tumor, prediction, heatmap } = await res.json();
      if (id === latest.current) setStatus({ state: "done", tumor, score: prediction, heatmap });
    } catch {
      // Never show a result the model did not produce.
      if (id === latest.current) {
        fail("The model can't be reached right now, so there is no result. Try again in a minute.");
      }
    }
  }

  async function analyzeSample(src: string) {
    const id = ++latest.current;
    try {
      const res = await fetch(src);
      if (!res.ok) throw new Error(`Status ${res.status}`);
      const blob = await res.blob();
      if (id === latest.current) analyze(blob);
    } catch {
      if (id === latest.current) {
        fail("That sample didn't load. Check your connection and try again.");
      }
    }
  }

  // Accept a drop anywhere, so a near miss doesn't navigate away to the image.
  const onDrop = useEffectEvent((event: DragEvent) => {
    event.preventDefault();
    setDragging(false);
    const file = event.dataTransfer?.files[0];
    if (file) analyze(file);
  });
  useEffect(() => {
    const events = new AbortController();
    const { signal } = events;
    const over = (event: DragEvent) => { event.preventDefault(); setDragging(true); };
    const leave = (event: DragEvent) => { if (!event.relatedTarget) setDragging(false); };
    window.addEventListener("dragover", over, { signal });
    window.addEventListener("dragleave", leave, { signal });
    window.addEventListener("drop", (event) => onDrop(event), { signal });
    return () => events.abort();
  }, []);

  return (
    <div className="space-y-3">
      <section
        ref={tile}
        aria-label="Scan"
        className={`relative flex h-[82svh] max-h-[900px] min-h-[560px] scroll-mt-3 flex-col overflow-hidden rounded-3xl bg-black text-white outline-offset-3 has-[input:focus-visible]:outline-2 has-[input:focus-visible]:outline-ink ${
          dragging ? "ring-4 ring-ink ring-offset-2" : ""
        }`}
      >
        <input
          id="file"
          type="file"
          accept="image/jpeg,image/png"
          className="sr-only"
          onChange={(event) => {
            const file = event.target.files?.[0];
            event.target.value = ""; // lets the same file be chosen again
            if (file) analyze(file);
          }}
        />
        {!preview && <Prompt />}

        <div className="pointer-events-none relative grid grid-cols-[1fr_auto_1fr] items-start gap-3 p-5">
          <span className="pt-0.5 font-mono text-xs tracking-normal text-white/70">{preview && size}</span>
          <h1 className="font-semibold">Diagnosica</h1>
          {preview && (
            <label
              htmlFor="file"
              className="pointer-events-auto cursor-pointer justify-self-end text-right font-medium text-white/80 underline-offset-3 hover:text-white hover:underline"
            >
              New scan
            </label>
          )}
        </div>

        <div className="pointer-events-none relative min-h-0 flex-1">
          {preview && (
            <img
              src={preview}
              alt="Your scan"
              onLoad={({ currentTarget: img }) => setSize(`${img.naturalWidth} × ${img.naturalHeight}`)}
              className="absolute inset-0 size-full object-contain"
            />
          )}
          {status.state === "done" && status.heatmap && (
            <img
              src={status.heatmap}
              alt=""
              className={`absolute inset-0 size-full object-contain transition-opacity duration-500 motion-reduce:transition-none starting:opacity-0 ${
                showHeatmap ? "" : "opacity-0"
              }`}
            />
          )}
        </div>

        <div aria-live="polite" className="pointer-events-none relative p-5">
          <Result
            status={status}
            showHeatmap={showHeatmap}
            onToggleHeatmap={() => setShowHeatmap(!showHeatmap)}
          />
        </div>

        {status.state === "working" && (
          <div className="pointer-events-none absolute inset-0 animate-sweep bg-linear-to-b from-transparent from-70% via-white/20 via-99% to-white/80 motion-reduce:hidden" />
        )}
      </section>

      <div className="grid grid-cols-2 gap-3 md:grid-cols-4">
        {SAMPLES.map(({ src, label }) => (
          <button
            key={src}
            type="button"
            onClick={() => analyzeSample(src)}
            className="scanlines group relative aspect-square overflow-hidden rounded-3xl bg-black text-left text-white outline-ink!"
          >
            <img
              src={src}
              alt=""
              className="absolute inset-0 size-full object-contain p-6 pt-12 opacity-70 transition duration-300 group-hover:scale-105 group-hover:opacity-100 motion-reduce:transform-none"
            />
            <span className="absolute top-4 left-5 z-10 font-semibold">
              <span className="sr-only">Try a sample: </span>
              {label}
            </span>
          </button>
        ))}
      </div>
      <p className="px-5 text-quiet">
        No scan? Pick one of these four. They come from the training set, so the model has seen them.
      </p>
    </div>
  );
}

/** The empty tile: a dimmed scan with a lens that follows the pointer. */
function Prompt() {
  function moveLens(event: PointerEvent<HTMLLabelElement>) {
    const { left, top } = event.currentTarget.getBoundingClientRect();
    event.currentTarget.style.setProperty("--x", `${event.clientX - left}px`);
    event.currentTarget.style.setProperty("--y", `${event.clientY - top}px`);
  }

  const image = "absolute inset-0 size-full object-cover object-[50%_35%]";
  return (
    <label
      htmlFor="file"
      onPointerMove={moveLens}
      className="absolute inset-0 grid cursor-pointer place-items-center text-center"
    >
      <span className="scanlines absolute inset-0">
        <img src="/hero.jpg" alt="" className={`${image} opacity-45`} />
        <img src="/hero.jpg" alt="" className={`${image} lens opacity-70`} />
        <span className="absolute inset-0 bg-linear-to-t from-black/80 to-transparent to-35%" />
      </span>
      <span className="relative px-5">
        <span className="block text-xl font-medium">
          Drop a brain MRI here,
          <br />
          or <span className="underline decoration-white/50 underline-offset-4">choose a file</span>
        </span>
        <span className="mt-2 block text-white/80">JPG or PNG, up to 10 MB</span>
      </span>
    </label>
  );
}

function Result({ status, showHeatmap, onToggleHeatmap }: {
  status: Status;
  showHeatmap: boolean;
  onToggleHeatmap: () => void;
}) {
  const heading = "text-[32px] leading-tight font-medium tracking-[-0.04em]";

  switch (status.state) {
    case "empty":
      return (
        <p className="font-semibold text-white/90">
          A student project,
          <br />
          not a medical tool
        </p>
      );
    case "working":
      return (
        <h2 className={heading}>
          <Scramble text="Looking at your scan" />
        </h2>
      );
    case "error":
      return (
        <div className="max-w-md rounded-xl bg-black/80">
          <h2 className={heading}>No result</h2>
          <p className="mt-1 text-pretty text-white/80">{status.message}</p>
        </div>
      );
    case "done":
      return (
        <div className="grid items-end gap-x-10 gap-y-4 md:grid-cols-2">
          <div>
            <h2 className={`${heading} ${status.tumor ? "text-tumor" : "text-clear"}`}>
              <Scramble text={status.tumor ? "Tumor detected" : "No tumor detected"} />
            </h2>
            <p className="mt-1 text-pretty text-white/80">
              {status.heatmap &&
                "Red areas pushed the score toward a tumor. They aren't an outline of one. "}
              The model can be wrong either way, so don&apos;t rely on it for health decisions.
            </p>
          </div>
          <div>
            <div className="mb-3 flex justify-between text-white/80">
              <p>
                Score{" "}
                <span className="font-mono tracking-normal text-white">{status.score.toFixed(3)}</span>
              </p>
              {status.heatmap && (
                <button
                  type="button"
                  onClick={onToggleHeatmap}
                  className="pointer-events-auto font-medium underline-offset-3 hover:text-white hover:underline"
                >
                  {showHeatmap ? "Hide heatmap" : "Show heatmap"}
                </button>
              )}
            </div>
            <Scale score={status.score} />
          </div>
        </div>
      );
  }
}

/** Shows where the score falls between 0 and 1, with a gap at the 0.5 cutoff. */
function Scale({ score }: { score: number }) {
  return (
    <div aria-hidden>
      <div className="relative flex h-1 gap-1.5">
        <div className="flex-1 rounded-full bg-clear" />
        <div className="flex-1 rounded-full bg-tumor" />
        <div
          className="absolute top-1/2 size-4 -translate-1/2 rounded-full border-3 border-black bg-white"
          style={{ left: `${score * 100}%` }}
        />
      </div>
      <div className="mt-2 flex justify-between text-sm text-white/70">
        <span>No tumor</span>
        <span>Tumor</span>
      </div>
    </div>
  );
}
