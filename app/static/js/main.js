// Navbar: become solid with a shadow once the page is scrolled (all pages)
document.addEventListener("DOMContentLoaded", function () {
    const nav = document.getElementById("siteNav");
    if (!nav) return;
    const update = function () { nav.classList.toggle("scrolled", window.scrollY > 10); };
    update();
    window.addEventListener("scroll", update, { passive: true });
});

// =====================================================
// SmartHome Energy - Predict page
// 1. Collect the five values from the form
// 2. Send them to the Flask API with fetch()
// 3. Show the prediction (or the error messages)
// =====================================================

document.addEventListener("DOMContentLoaded", function () {
    const form = document.getElementById("predict-form");
    if (!form) return;   // this script only does something on the Predict page

    const resultArea = document.getElementById("result-area");
    const button = document.getElementById("predict-btn");
    const fieldNames = ["Temperature", "Humidity", "Light", "CO2", "HumidityRatio"];

    // "Example" buttons fill the form with a real row from the dataset
    document.querySelectorAll("[data-example]").forEach(function (exampleButton) {
        exampleButton.addEventListener("click", function () {
            const values = JSON.parse(exampleButton.dataset.example);
            fieldNames.forEach(function (name) {
                form.elements[name].value = values[name];
                form.elements[name].classList.remove("is-invalid");
            });
        });
    });

    form.addEventListener("submit", async function (event) {
        event.preventDefault();   // stay on the page instead of reloading it

        // Check the values in the browser first (the server checks them again)
        let allValid = true;
        fieldNames.forEach(function (name) {
            const input = form.elements[name];
            const feedback = form.querySelector('[data-error-for="' + name + '"]');
            feedback.textContent = feedback.dataset.default;
            const ok = input.value.trim() !== "" && input.checkValidity();
            input.classList.toggle("is-invalid", !ok);
            if (!ok) allValid = false;
        });
        if (!allValid) {
            showMessage("warning", "Please correct the highlighted fields.");
            return;
        }

        // Build the JSON body, e.g. {"Temperature": 21.6, ...}
        const payload = {};
        fieldNames.forEach(function (name) {
            payload[name] = parseFloat(form.elements[name].value);
        });

        setLoading(true);
        try {
            const response = await fetch("/predict", {
                method: "POST",
                headers: { "Content-Type": "application/json" },
                body: JSON.stringify(payload),
            });
            const data = await response.json();

            if (response.ok) {
                showResult(data);
            } else {
                showServerErrors(data);
            }
        } catch (error) {
            showMessage("danger", "Could not reach the server. Is the Flask app running?");
        } finally {
            setLoading(false);
        }
    });

    function setLoading(isLoading) {
        button.disabled = isLoading;
        button.querySelector(".btn-label").classList.toggle("d-none", isLoading);
        button.querySelector(".btn-loading").classList.toggle("d-none", !isLoading);
    }

    function showResult(data) {
        const occupied = data.prediction === 1;
        let html =
            '<div class="result-card ' + (occupied ? "occupied" : "unoccupied") + '">' +
            '<div class="result-icon"><i class="bi ' + (occupied ? "bi-person-fill-check" : "bi-house-dash") + '"></i></div>' +
            '<div class="small text-uppercase fw-semibold opacity-75">Prediction</div>' +
            '<div class="result-label">' + escapeHtml(data.status) + "</div>";

        if (data.probability_occupied !== undefined) {
            html += '<div class="small opacity-75">Probability occupied: ' +
                    (data.probability_occupied * 100).toFixed(1) + "%</div>";
        }
        html += '<p class="mt-3 mb-0">' + escapeHtml(data.recommendation) + "</p></div>";
        resultArea.innerHTML = html;
    }

    function showServerErrors(data) {
        // Highlight each field the server rejected, with the server's message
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

    // Prevents any text from the server being run as HTML
    function escapeHtml(text) {
        const div = document.createElement("div");
        div.textContent = String(text);
        return div.innerHTML;
    }
});
