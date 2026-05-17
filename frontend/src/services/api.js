// Tiny axios wrapper around the FastAPI backend.
import axios from "axios";

const baseURL = import.meta.env.VITE_API_BASE_URL || "http://localhost:8000";

const client = axios.create({
  baseURL,
  headers: { "Content-Type": "application/json" },
  timeout: 120000, // local LLMs can be slow on first call
});

// POST /api/query  ->  { answer, retrieved }
export async function askQuery(query) {
  const { data } = await client.post("/api/query", { query });
  return data;
}
