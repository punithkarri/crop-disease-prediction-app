let futureRisk = "";

function predictCurrent() {
    const fileInput = document.getElementById("imageInput");

    if (!fileInput.files.length) {
        alert("Upload a leaf image first");
        return;
    }

    const formData = new FormData();
    formData.append("image", fileInput.files[0]);

    fetch("http://127.0.0.1:5000/predict/current", {
        method: "POST",
        body: formData
    })
    .then(res => res.json())
    .then(data => {
        document.getElementById("currentResult").innerHTML = `
            <b>Disease:</b> ${data.current_disease}<br>
            <b>Confidence:</b> ${data.confidence}<br><br>
            <b>Cause:</b> ${data.cause}<br><br>
            <b>Cure:</b>
            <ul>${data.cure.map(c => `<li>${c}</li>`).join("")}</ul>
            <b>Prevention:</b>
            <ul>${data.prevention.map(p => `<li>${p}</li>`).join("")}</ul>
        `;
    })
    .catch(() => alert("Disease detection failed"));
}

function predictFuture() {
    const soil = document.getElementById("soil").value;
    const temp = document.getElementById("temp").value;
    const humidity = document.getElementById("humidity").value;
    const chl = document.getElementById("chl").value;

    if (!soil || !temp || !humidity || !chl) {
        alert("Fill all sensor values");
        return;
    }

    fetch("http://127.0.0.1:5000/predict/future", {
        method: "POST",
        headers: {"Content-Type": "application/json"},
        body: JSON.stringify({
            soil_moisture: Number(soil),
            temperature: Number(temp),
            humidity: Number(humidity),
            chlorophyll_index: Number(chl)
        })
    })
    .then(res => res.json())
    .then(data => {
        futureRisk = data.future_risk;
        document.getElementById("futureResult").innerHTML =
            `<b>10-Day Risk Level:</b> ${futureRisk}`;
    })
    .catch(() => alert("Future risk prediction failed"));
}

function simulate() {
    if (!futureRisk) {
        alert("Predict future risk first");
        return;
    }

    fetch("http://127.0.0.1:5000/simulate", {
        method: "POST",
        headers: {"Content-Type": "application/json"},
        body: JSON.stringify({future_risk: futureRisk})
    })
    .then(res => res.json())
    .then(data => {
        document.getElementById("simulationResult").innerHTML = `
            <b>Severity:</b> ${data.severity_after_10_days}<br>
            <b>Estimated Yield Loss:</b> ${data.yield_loss}
        `;
    })
    .catch(() => alert("Simulation failed"));
}
