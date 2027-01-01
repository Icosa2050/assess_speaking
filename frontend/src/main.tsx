import React from "react";
import ReactDOM from "react-dom/client";
import { QueryClientProvider } from "@tanstack/react-query";
import { BrowserRouter } from "react-router-dom";

import App from "./App";
import { createQueryClient } from "./lib/query/queryClient";
import { applyAppearance, readAppearance, systemPrefersDark } from "./lib/state/appearance";
import { INTERNAL_V5 } from "./lib/navigation";
import "./styles/base.css";
import "./styles/v5.css";

if (INTERNAL_V5) document.documentElement.dataset.v5 = "";
applyAppearance(readAppearance(), systemPrefersDark());

const queryClient = createQueryClient();

ReactDOM.createRoot(document.getElementById("root") as HTMLElement).render(
  <React.StrictMode>
    <QueryClientProvider client={queryClient}>
      <BrowserRouter>
        <App />
      </BrowserRouter>
    </QueryClientProvider>
  </React.StrictMode>,
);
