// =====================================================
// SmartSolar Home - Predict page logic
// Sends the form values to the Flask API (/api/predict)
// and shows the result without reloading the page.
// If JavaScript is off, the form still works with a normal POST.
// =====================================================

document.addEventListener("DOMContentLoaded", function () {
    const form = document.getElementById("predict-form");
    if (!form) return;   // we are not on the Predict page

    const resultArea = document.getElementById("result-area");
    const button = document.getElementById("predict-btn");
    const fieldNames = ["Temperature", "Humidity", "Light", "CO2", "HumidityRatio"];

    // ----- "Example" buttons fill the form with real rows from the dataset -----
    document.querySelectorAll("[data-example]").forEach(function (exampleButton) {
        exampleButton.addEventListener("click", function () {
            const values = JSON.parse(exampleButton.dataset.example);
            fieldNames.forEach(function (name) {
                form.elements[name].value = values[name];
                form.elements[name].classList.remove("is-invalid");
            });
        });
    });

    // ----- Submit: validate in the browser, then call the API -----
    form.addEventListener("submit", async function (event) {
        event.preventDefault();

        // Browser-side check (the server checks again)
        let valid = true;
        fieldNames.forEach(function (name) {
            const input = form.elements[name];
            const ok = input.value.trim() !== "" && input.checkValidity();
            input.classList.toggle("is-invalid", !ok);
            if (!ok) valid = false;
        });
        if (!valid) return;

        // Build the JSON body: { "Temperature": 21.6, ... }
        const payload = {};
        fieldNames.forEach(function (name) {
            payload[name] = parseFloat(form.elements[name].value);
        });

        setLoading(true);
        try {
            const response = await fetch("/api/predict", {
                method: "POST",
                headers: { "Content-Type": "application/json" },
                body: JSON.stringify(payload),
            });
            const data = await response.json();

            if (!response.ok) {
                showServerErrors(data);
            } else {
                showResult(data);
            }
        } catch (error) {
            showMessage("danger", "Could not reach the server. Is the Flask app running?");
        } finally {
            setLoading(false);
        }
    });

    // ----- Helper functions -----
    function setLoading(isLoading) {
        button.disabled = isLoading;
        button.querySelector(".btn-label").classList.toggle("d-none", isLoading);
        button.querySelector(".btn-loading").classList.toggle("d-none", !isLoading);
    }

    function showResult(data) {
        const occupied = data.prediction === 1;
        let html =
            '<div class="result-card ' + (occupied ? "occupied" : "unoccupied") + '">' +
            '  <div class="result-icon"><i class="bi ' + (occupied ? "bi-person-fill-check" : "bi-house-dash") + '"></i></div>' +
            '  <div class="small text-uppercase fw-semibold opacity-75">Prediction</div>' +
            '  <div class="result-label">' + escapeHtml(data.label) + "</div>";

        if (data.confidence !== null && data.confidence !== undefined) {
            html += '<div class="small opacity-75">Model confidence: ' + (data.confidence * 100).toFixed(1) + "%</div>";
        }
        html += '<p class="mt-3 mb-0">' + escapeHtml(data.advice) + "</p>";

        if (data.outside_training_range && data.outside_training_range.length > 0) {
            html += '<p class="small mt-3 mb-0 opacity-75"><i class="bi bi-info-circle"></i> ' +
                    "Outside the range seen in training: " + escapeHtml(data.outside_training_range.join(", ")) +
                    ". This prediction is less reliable.</p>";
        }
        html += "</div>";
        resultArea.innerHTML = html;
    }

    function showServerErrors(data) {
        // Mark each invalid field with the server's message
        if (data.fields) {
            Object.keys(data.fields).forEach(function (name) {
                const input = form.elements[name];
                const feedback = form.querySelector('[data-error-for="' + name + '"]');
                if (input) input.classList.add("is-invalid");
                if (feedback) feedback.textContent = data.fields[name];
            });
        }
        showMessage("danger", data.error || "Something went wrong. Please try again.");
    }

    function showMessage(type, text) {
        resultArea.innerHTML = '<div class="alert alert-' + type + ' rounded-4">' + escapeHtml(text) + "</div>";
    }

    function escapeHtml(text) {
        const div = document.createElement("div");
        div.textContent = String(text);
        return div.innerHTML;
    }
});
