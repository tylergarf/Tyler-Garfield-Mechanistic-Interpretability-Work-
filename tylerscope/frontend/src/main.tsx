// This is the entry point: the first of our files the browser runs.
// Its only job is to draw the <App /> component inside the empty #root div in index.html.

// First we'll import StrictMode, a development helper that runs some checks twice to surface bugs early.
import { StrictMode } from "react";
// Next we'll import createRoot, which connects React to a real element on the page.
import { createRoot } from "react-dom/client";
// Now we'll import our top-level component (App.tsx). Every other component lives inside it.
import App from "./App";
// Next we'll import KaTeX's stylesheet, which the typeset equations in the explanations section need.
import "katex/dist/katex.min.css";
// Finally we'll import our stylesheet. Vite sees this import and adds the CSS to the page.
import "./styles.css";

// Find the <div id="root"> from index.html. The "!" tells TypeScript "trust me, this element exists"
// (getElementById could return null if the id were missing, and strict mode makes us acknowledge that).
const rootElement = document.getElementById("root")!;
// Hand that element to React so React can manage everything inside it.
const reactRoot = createRoot(rootElement);
// Draw the app. The angle-bracket syntax is JSX: it looks like HTML but it's really a function call.
reactRoot.render(
  // Wrap the app in StrictMode so React warns us about common mistakes while we develop.
  <StrictMode>
    {/* Our whole application. */}
    <App />
  </StrictMode>,
);
