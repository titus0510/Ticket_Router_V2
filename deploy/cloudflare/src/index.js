import model from "./model.json";
import { predict } from "./predict.js";

export default {
  async fetch(request, env) {
    const { pathname } = new URL(request.url);

    if (request.method === "GET" && pathname === "/health") {
      return Response.json({ status: "ok" });
    }
    if (request.method !== "POST" || pathname !== "/predict") {
      return Response.json({ error: "Use POST /predict or GET /health" }, { status: 404 });
    }
    // Enforced only once you set the API_KEY secret.
    if (env.API_KEY && request.headers.get("x-api-key") !== env.API_KEY) {
      return Response.json({ error: "Unauthorized" }, { status: 401 });
    }

    let body;
    try {
      body = await request.json();
    } catch {
      return Response.json({ error: "Body must be JSON" }, { status: 400 });
    }
    const { subject = "", description = "" } = body ?? {};
    if (typeof subject !== "string" || typeof description !== "string" || !(subject + description).trim()) {
      return Response.json({ error: "Send subject and/or description as text" }, { status: 400 });
    }
    if (subject.length + description.length > 5000) {
      return Response.json({ error: "Ticket text is limited to 5000 characters" }, { status: 413 });
    }
    return Response.json(predict(model, subject, description));
  },
};
