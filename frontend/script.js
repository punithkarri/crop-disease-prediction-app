const API_BASE =
    window.location.protocol.startsWith("http") && window.location.port === "5000"
        ? ""
        : "http://127.0.0.1:5000";

let futureRisk = "";

function clearElement(el) {
    while (el.firstChild) {
        el.removeChild(el.firstChild);
    }
}

function appendLabeledLine(parent, label, value) {
    const p = document.createElement("div");
    const strong = document.createElement("strong");
    strong.textContent = label + ": ";
    p.appendChild(strong);
    p.appendChild(document.createTextNode(String(value)));
    parent.appendChild(p);
}

function appendList(parent, heading, items) {
    const title = document.createElement("div");
    title.style.marginTop = "8px";
    const strong = document.createElement("strong");
    strong.textContent = heading + ":";
    title.appendChild(strong);
    parent.appendChild(title);

    const ul = document.createElement("ul");
    (items || []).forEach((item) => {
        const li = document.createElement("li");
        li.textContent = String(item);
        ul.appendChild(li);
    });
    parent.appendChild(ul);
}

async function checkHealth() {
    const badge = document.getElementById("healthBadge");
    try {
        const res = await fetch(`${API_BASE}/health`);
        if (!res.ok) throw new Error(`HTTP ${res.status}`);
        const data = await res.json();
        if (data.image_model_loaded) {
            badge.className = "badge badge-ok";
            badge.textContent = "Backend Ready (CNN Active)";
        } else {
            badge.className = "badge badge-demo";
            badge.textContent = "Backend Ready (Demo Heuristic Mode)";
        }
    } catch {
        badge.className = "badge badge-error";
        badge.textContent = "Backend Offline (Start port 5000)";
    }
}

async function predictCurrent() {
    const fileInput = document.getElementById("imageInput");
    const out = document.getElementById("currentResult");
    const btn = document.getElementById("detectBtn");

    if (!fileInput.files.length) {
        out.textContent = "Please upload a leaf image first.";
        return;
    }

    const formData = new FormData();
    formData.append("image", fileInput.files[0]);

    btn.disabled = true;
    out.textContent = "Analyzing leaf image...";
    try {
        const res = await fetch(`${API_BASE}/predict/current`, {
            method: "POST",
            body: formData,
        });
        const data = await res.json();
        if (!res.ok) {
            throw new Error(data.error || `Request failed (${res.status})`);
        }
        clearElement(out);
        appendLabeledLine(out, "Disease", data.current_disease);
        appendLabeledLine(out, "Confidence", data.confidence);
        appendLabeledLine(out, "Cause", data.cause);
        appendList(out, "Cure", data.cure);
        appendList(out, "Prevention", data.prevention);
        if (data.note) {
            const note = document.createElement("div");
            note.className = "note";
            note.textContent = data.note;
            out.appendChild(note);
        }
    } catch (err) {
        out.textContent = "Error: " + (err.message || "Disease detection failed.");
    } finally {
        btn.disabled = false;
    }
}

async function predictFuture() {
    const soil = document.getElementById("soil").value;
    const temp = document.getElementById("temp").value;
    const humidity = document.getElementById("humidity").value;
    const chl = document.getElementById("chl").value;
    const out = document.getElementById("futureResult");
    const btn = document.getElementById("futureBtn");

    if (!soil || !temp || !humidity || !chl) {
        out.textContent = "Please fill in all sensor fields.";
        return;
    }

    btn.disabled = true;
    out.textContent = "Computing 10-day forecast...";
    try {
        const res = await fetch(`${API_BASE}/predict/future`, {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({
                soil_moisture: Number(soil),
                temperature: Number(temp),
                humidity: Number(humidity),
                chlorophyll_index: Number(chl),
            }),
        });
        const data = await res.json();
        if (!res.ok) {
            throw new Error(data.error || `Request failed (${res.status})`);
        }
        futureRisk = data.future_risk;
        clearElement(out);
        appendLabeledLine(out, "10-Day Risk Level", futureRisk);
        appendLabeledLine(out, "Source", data.prediction_source);
    } catch (err) {
        out.textContent = "Error: " + (err.message || "Future risk prediction failed.");
    } finally {
        btn.disabled = false;
    }
}

async function simulate() {
    const out = document.getElementById("simulationResult");
    const btn = document.getElementById("simBtn");

    if (!futureRisk) {
        out.textContent = "Run 10-Day Risk prediction first.";
        return;
    }

    btn.disabled = true;
    out.textContent = "Running progression simulation...";
    try {
        const res = await fetch(`${API_BASE}/simulate`, {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({ future_risk: futureRisk }),
        });
        const data = await res.json();
        if (!res.ok) {
            throw new Error(data.error || `Request failed (${res.status})`);
        }
        clearElement(out);
        appendLabeledLine(out, "Severity (10 days)", data.severity_after_10_days);
        appendLabeledLine(out, "Estimated Yield Loss", data.yield_loss);
        if (data.recommended_action) {
            appendList(out, "Recommended Actions", data.recommended_action);
        }
    } catch (err) {
        out.textContent = "Error: " + (err.message || "Simulation failed.");
    } finally {
        btn.disabled = false;
    }
}

document.addEventListener("DOMContentLoaded", checkHealth);
