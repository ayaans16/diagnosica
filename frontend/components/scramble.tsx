"use client";

import { useEffect, useState } from "react";

const NOISE = "abcdefghjkmnopqrstuvwxyz0123456789#%&*<>/";
const DURATION_MS = 600;

/** Text that decodes from noise, left to right. Screen readers get the plain text. */
export function Scramble({ text }: { text: string }) {
  const [shown, setShown] = useState("");

  useEffect(() => {
    if (matchMedia("(prefers-reduced-motion: reduce)").matches) {
      setShown(text);
      return;
    }
    const start = performance.now();
    const timer = setInterval(() => {
      const settled = Math.floor(((performance.now() - start) / DURATION_MS) * text.length);
      setShown(
        text.replace(/\S/g, (char, i: number) =>
          i < settled ? char : NOISE[Math.floor(Math.random() * NOISE.length)],
        ),
      );
      if (settled >= text.length) clearInterval(timer);
    }, 40);
    return () => clearInterval(timer);
  }, [text]);

  return (
    <>
      <span className="sr-only">{text}</span>
      <span aria-hidden>{shown || "\u00a0"}</span>
    </>
  );
}
