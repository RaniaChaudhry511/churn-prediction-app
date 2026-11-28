const form = document.getElementById("prediction-form");
const button = document.getElementById("submit-button");
const resultCard = document.getElementById("result-card");
const resultLabel = document.getElementById("result-label");
const resultProbability = document.getElementById("result-probability");

form.addEventListener("submit", async (event) => {
  event.preventDefault();
  button.disabled = true;
  button.textContent = "Predicting...";
  resultCard.hidden = true;

  const data = {};
  for (const [name, value] of new FormData(form).entries()) {
    const input = form.elements.namedItem(name);
    data[name] = input.type === "number"
      ? (input.step === "1" ? parseInt(value, 10) : parseFloat(value))
      : value;
  }

  try {
    const response = await fetch("/api/predict", {
      method: "POST",
      headers: {"Content-Type": "application/json"},
      body: JSON.stringify(data),
    });
    const result = await response.json();
    if (!response.ok) {
      throw new Error(result.error || "Prediction could not be completed.");
    }

    resultCard.className = `result-card ${result.churn ? "churn" : "stay"}`;
    resultLabel.textContent = result.label;
    resultProbability.textContent = `Estimated churn probability: ${result.probability.toFixed(2)}%`;
  } catch (error) {
    resultCard.className = "result-card error";
    resultLabel.textContent = "Prediction failed";
    resultProbability.textContent = error.message;
  } finally {
    resultCard.hidden = false;
    button.disabled = false;
    button.textContent = "Predict Churn";
  }
});
