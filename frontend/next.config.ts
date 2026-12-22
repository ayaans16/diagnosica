import type { NextConfig } from "next";

const isDev = process.env.NODE_ENV === "development";

// Production is a static site, and vercel.json forwards /predict to the API.
// Static exports don't support rewrites, so the local one is for dev only.
const config: NextConfig = isDev
  ? {
      rewrites: async () => [
        { source: "/predict", destination: "http://127.0.0.1:5001/predict" },
      ],
    }
  : { output: "export" };

export default config;
