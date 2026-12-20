import "./style.css";
export const metadata = { title: "Vincent Qwen Coding Studio", description: "Qwen-only, zero-cost-gated coding workspace", manifest: "/manifest.webmanifest" };
export const viewport = { themeColor: "#111827", width: "device-width", initialScale: 1 };
export default function RootLayout({ children }) {
  return <html lang="en"><body>{children}</body></html>;
}
