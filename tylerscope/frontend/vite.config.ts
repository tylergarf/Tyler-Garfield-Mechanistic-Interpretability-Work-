// This file configures Vite, the tool that serves our frontend while we develop it.
// Vite watches our files and instantly reloads the browser whenever we save a change.

// First we'll import Vite's helper for writing a config with type checking and autocomplete.
import { defineConfig } from "vite";
// Next we'll import the React plugin, which teaches Vite how to turn JSX (HTML-like syntax in .tsx files) into JavaScript.
import react from "@vitejs/plugin-react";

// "export default" makes this config object the one thing this file hands to Vite when Vite imports it.
export default defineConfig({
  // Turn on the React plugin (JSX support plus "fast refresh", which keeps page state when we edit a component).
  plugins: [react()],
  // Settings for the dev server that runs at http://localhost:5173.
  server: {
    // Forward every request whose path starts with /api to our FastAPI backend on port 8000.
    // This lets the frontend code simply call "/api/..." without knowing the backend's address,
    // and it avoids browser cross-origin restrictions because the browser only ever talks to port 5173.
    proxy: { "/api": "http://127.0.0.1:8000" },
  },
});
