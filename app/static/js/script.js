document.addEventListener("DOMContentLoaded", () => {
    const form         = document.getElementById("newsForm");
    const textarea     = document.getElementById("newsText");
    const charCount    = document.getElementById("charCount");
    const analyzeBtn   = document.getElementById("analyzeBtn");
    const btnText      = document.getElementById("btnText");
    const btnSpinner   = document.getElementById("btnSpinner");
    const resultSec    = document.getElementById("resultSection");
    const resultCard   = document.getElementById("resultCard");
    const resultIcon   = document.getElementById("resultIcon");
    const resultLabel  = document.getElementById("resultLabel");
    const confBar      = document.getElementById("confidenceBar");
    const confText     = document.getElementById("confidenceText");
    const probaDetails = document.getElementById("probaDetails");
    const errorSec     = document.getElementById("errorSection");
    const errorMsg     = document.getElementById("errorMessage");

    // Character counter
    textarea.addEventListener("input", () => {
        charCount.textContent = textarea.value.length;
    });

    form.addEventListener("submit", async (e) => {
        e.preventDefault();
        const text = textarea.value.trim();

        if (!text) {
            showError("Please enter a news article before analyzing.");
            return;
        }

        setLoading(true);
        hideResult();
        hideError();

        try {
            const response = await fetch("/predict", {
                method: "POST",
                headers: { "Content-Type": "application/json" },
                body: JSON.stringify({ text }),
            });

            const data = await response.json();

            if (!response.ok) {
                showError(data.error || "An unexpected error occurred.");
                return;
            }

            showResult(data);
        } catch (err) {
            showError("Network error. Please check your connection and try again.");
        } finally {
            setLoading(false);
        }
    });

    function setLoading(loading) {
        analyzeBtn.disabled = loading;
        btnText.classList.toggle("d-none", loading);
        btnSpinner.classList.toggle("d-none", !loading);
    }

    function hideResult() {
        resultSec.classList.add("d-none");
        resultCard.classList.remove("real", "fake");
        confBar.classList.remove("real", "fake");
        confBar.style.width = "0%";
        probaDetails.innerHTML = "";
    }

    function hideError() {
        errorSec.classList.add("d-none");
    }

    function showError(msg) {
        errorMsg.textContent = msg;
        errorSec.classList.remove("d-none");
        resultSec.classList.add("d-none");
    }

    function showResult(data) {
        const isReal       = data.prediction === "REAL";
        const cssClass     = isReal ? "real" : "fake";
        const icon         = isReal ? "fa-circle-check" : "fa-circle-xmark";
        const pct          = Math.round(data.confidence * 100);

        resultCard.classList.add(cssClass);
        resultIcon.className = `fa-solid ${icon} fa-3x`;
        resultLabel.textContent = data.label;
        confText.textContent = `${pct}% confidence`;

        confBar.classList.add(cssClass);

        resultSec.classList.remove("d-none");

        // Animate bar after brief delay so transition kicks in
        setTimeout(() => { confBar.style.width = `${pct}%`; }, 50);

        // Probability breakdown
        if (data.probabilities) {
            probaDetails.innerHTML = Object.entries(data.probabilities)
                .map(([cls, prob]) => {
                    const p = Math.round(prob * 100);
                    const badgeClass = cls === "REAL" ? "bg-success" : "bg-danger";
                    return `<div class="col-6">
                        <div class="card border-0 shadow-sm p-2 text-center">
                            <span class="badge ${badgeClass} mb-1">${cls}</span>
                            <strong>${p}%</strong>
                        </div>
                    </div>`;
                })
                .join("");
        }

        resultSec.scrollIntoView({ behavior: "smooth", block: "nearest" });
    }
});
