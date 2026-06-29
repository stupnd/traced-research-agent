import type { Metadata } from "next";
import "./globals.css";

export const metadata: Metadata = {
  title: "Traced Research Agent",
  description: "Research agent frontend",
};

export default function RootLayout({
  children,
}: Readonly<{
  children: React.ReactNode;
}>) {
  return (
    <html lang="en">
      <body>{children}</body>
    </html>
  );
}
