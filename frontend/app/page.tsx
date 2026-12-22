import type { ReactNode } from "react";
import { Scanner } from "@/components/scanner";

// From backend/model/metrics.json (cross-validation).
const RESULTS = [
  ["Tumors caught", "89.5%"],
  ["Healthy scans correctly cleared", "87.1%"],
  ["Right overall", "88.5%"],
  ["Different scans tested", "201"],
];

const LINKS = [
  ["Website", "https://ayaanshaikh.ca"],
  ["GitHub", "https://github.com/ayaans16"],
];

const STACK = ["TensorFlow and MobileNetV2", "Flask", "Next.js", "Tailwind CSS"];

function Section({ title, children }: { title: string; children: ReactNode }) {
  return (
    <section className="grid gap-x-6 gap-y-3 px-5 md:grid-cols-[1fr_3fr]">
      <h2 className="font-semibold text-quiet">{title}</h2>
      {children}
    </section>
  );
}

export default function Home() {
  return (
    <>
      <main className="space-y-24 p-3 pb-24">
        <Scanner />

        <Section title="About">
          <div className="gap-6 space-y-3 text-pretty sm:columns-2">
            <p>
              Diagnosica looks at a brain MRI and says whether it sees a tumor. Your scan is cropped
              to the brain, then passed through <em>MobileNetV2</em>, a network that learned to see
              from everyday photos.
            </p>
            <p>
              A final layer, trained on <em>253 MRI images</em>, turns what it finds into a score
              from 0 to 1. Scores of 0.5 and up are called a tumor.
            </p>
            <p>
              The <em>red areas</em> on a result are the parts of the scan that raised the score
              more than they would on a typical scan. They often land on the tumor, but they can
              also miss it or pick up the skull.
            </p>
            <p>
              It&apos;s a student project and <em>not a medical tool</em>. Expect it to do worse on
              scans from other sources, and to give an answer even when the picture isn&apos;t a
              brain.
            </p>
          </div>
        </Section>

        <Section title="Test results">
          <dl className="space-y-1.5">
            {RESULTS.map(([label, value]) => (
              <div key={label} className="flex items-baseline gap-2">
                <dt className="font-serif text-[17px] tracking-normal">{label}</dt>
                <dd className="text-[17px] text-quiet">{value}</dd>
              </div>
            ))}
          </dl>
        </Section>
      </main>

      <footer className="grid gap-x-6 gap-y-10 bg-[#0a0a0a] px-8 py-16 text-white sm:grid-cols-[2fr_1fr_1fr]">
        <div>
          <p className="font-semibold">Diagnosica</p>
          <p className="text-white/60">Made by Ayaan Shaikh</p>
        </div>
        <div>
          <h2 className="mb-2 font-semibold text-white/60">Links</h2>
          <ul className="space-y-1">
            {LINKS.map(([label, href]) => (
              <li key={href}>
                <a href={href} className="underline-offset-3 hover:underline">{label}</a>
              </li>
            ))}
          </ul>
        </div>
        <div>
          <h2 className="mb-2 font-semibold text-white/60">Built with</h2>
          <ul className="space-y-1">
            {STACK.map((item) => <li key={item}>{item}</li>)}
          </ul>
        </div>
      </footer>
    </>
  );
}
