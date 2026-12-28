import React from "react";
import ReactDOM from "react-dom/client";
import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { BrowserRouter } from "react-router-dom";

import App from "./App";
import { localBackendOptions } from "./lib/query/queryClient";
import { applyAppearance, readAppearance, systemPrefersDark } from "./lib/state/appearance";
import "./styles/base.css";

applyAppearance(readAppearance(), systemPrefersDark());

const queryClient = new QueryClient({ defaultOptions: localBackendOptions });

ReactDOM.createRoot(document.getElementById("root") as HTMLElement).render(
  <React.StrictMode>
    <QueryClientProvider client={queryClient}>
      <BrowserRouter>
        <App />
      </BrowserRouter>
    </QueryClientProvider>
  </React.StrictMode>,
);
