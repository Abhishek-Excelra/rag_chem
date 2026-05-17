import React, { useState } from "react";
import QueryBox from "./components/QueryBox.jsx";
import ResponseBox from "./components/ResponseBox.jsx";
import { askQuery } from "./services/api.js";

export default function App() {
  const [query, setQuery] = useState("");
  const [result, setResult] = useState(null);
  const [error, setError] = useState("");
  const [loading, setLoading] = useState(false);

  async function handleSubmit() {
    setLoading(true);
    setError("");
    setResult(null);
    try {
      const data = await askQuery(query);
      setResult(data);
    } catch (err) {
      const msg =
        err?.response?.data?.detail ||
        err?.message ||
        "Something went wrong calling the backend.";
      setError(String(msg));
    } finally {
      setLoading(false);
    }
  }

  return (
    <div className="container">
      <h1>RAG Chem</h1>
      <div className="subtitle">
        Local RAG demo · FastAPI + ChromaDB + Ollama · for learning
      </div>

      <QueryBox
        value={query}
        onChange={setQuery}
        onSubmit={handleSubmit}
        loading={loading}
      />

      <ResponseBox result={result} error={error} loading={loading} />
    </div>
  );
}
