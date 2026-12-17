// A ".d.ts" file holds only type declarations: it describes things to TypeScript but contains no running code.
// This one pulls in Vite's built-in declarations, which tell TypeScript that importing a .css file (and images,
// and import.meta.env) is valid. Without it, `import "./styles.css"` in main.tsx is an error (TS2882), because
// TypeScript on its own has no idea what a .css file is; Vite is the tool that actually handles it.
/// <reference types="vite/client" />
