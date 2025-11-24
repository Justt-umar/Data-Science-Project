// Tab switching
function showTab(tabName) {
    const tabs = document.querySelectorAll('.tab-content');
    const btns = document.querySelectorAll('.tab-btn');
    
    tabs.forEach(tab => tab.classList.remove('active'));
    btns.forEach(btn => btn.classList.remove('active'));
    
    document.getElementById(tabName + '-tab').classList.add('active');
    event.target.classList.add('active');
}

// Form submission
document.getElementById('patient-form').addEventListener('submit', async function(e) {
    e.preventDefault();
    
    const formData = new FormData(e.target);
    const data = {};
    
    for (let [key, value] of formData.entries()) {
        if (key === 'archetype') {
            data[key] = value;
        } else {
            data[key] = parseFloat(value);
        }
    }
    
    // Call prediction function
    const result = predictAgitation(data);
    displayResults(result);
});

// Prediction function (mock - would connect to backend in production)
function predictAgitation(data) {
    // This is a simplified prediction logic
    // In production, this would call your Python backend via API
    
    // Calculate a simple risk score based on key features
    let riskScore = 0;
    
    // Sleep quality factors
    if (data.sleep_waso_m > 50) riskScore += 0.2;
    if (data.sleep_efficiency < 0.7) riskScore += 0.15;
    
    // Activity factors
    if (data.motion_bedroom > 10) riskScore += 0.1;
    if (data.step_count > 200) riskScore += 0.1;
    
    // Vital signs
    if (data.heart_rate_bpm > 85) riskScore += 0.15;
    
    // Door sensors
    if (data.door_front === 1) riskScore += 0.1;
    
    // Archetype factors
    if (data.archetype === 'Sundowner') riskScore += 0.2;
    if (data.archetype === 'Pacer/Wanderer') riskScore += 0.15;
    
    // Cap at 1.0
    riskScore = Math.min(riskScore, 0.95);
    
    // Add some randomness for demo
    riskScore += (Math.random() * 0.1 - 0.05);
    riskScore = Math.max(0.05, Math.min(0.95, riskScore));
    
    return {
        probability: riskScore,
        prediction: riskScore > 0.5 ? 1 : 0
    };
}

// Display results
function displayResults(result) {
    const resultsDiv = document.getElementById('results');
    const resultsContent = document.getElementById('results-content');
    
    const prob = result.probability;
    const probPercent = (prob * 100).toFixed(2);
    
    let riskLevel, riskClass, emoji, recommendation;
    
    if (prob >= 0.6) {
        riskLevel = 'HIGH RISK';
        riskClass = 'high';
        emoji = '🔴';
        recommendation = 'IMMEDIATE ATTENTION REQUIRED';
    } else if (prob >= 0.3) {
        riskLevel = 'MEDIUM RISK';
        riskClass = 'medium';
        emoji = '🟡';
        recommendation = 'Monitor closely, check patient soon';
    } else {
        riskLevel = 'LOW RISK';
        riskClass = 'low';
        emoji = '🟢';
        recommendation = 'Continue routine monitoring';
    }
    
    resultsContent.innerHTML = `
        <div class="result-box ${riskClass}">
            <h3>${emoji} ${riskLevel}</h3>
            <div class="probability">${probPercent}%</div>
            <p style="font-size: 1.1em; margin: 10px 0;">Agitation Probability</p>
            <div class="recommendation">${recommendation}</div>
            ${result.prediction === 1 ? `
                <div style="margin-top: 20px; padding: 20px; background: rgba(220, 53, 69, 0.1); border-radius: 10px;">
                    <p style="font-weight: 600; color: #dc3545;">⚠️ ALERT: Model predicts AGITATION</p>
                    <ul style="text-align: left; margin-top: 10px;">
                        <li>Check patient immediately</li>
                        <li>Verify environmental factors</li>
                        <li>Review recent activity patterns</li>
                    </ul>
                </div>
            ` : `
                <div style="margin-top: 20px; padding: 20px; background: rgba(40, 167, 69, 0.1); border-radius: 10px;">
                    <p style="font-weight: 600; color: #28a745;">✓ Model predicts CALM state</p>
                    <ul style="text-align: left; margin-top: 10px;">
                        <li>Patient appears stable</li>
                        <li>Continue normal care routine</li>
                    </ul>
                </div>
            `}
        </div>
    `;
    
    resultsDiv.style.display = 'block';
    resultsDiv.scrollIntoView({ behavior: 'smooth' });
}

// CSV Upload handler
function handleFileUpload(event) {
    const file = event.target.files[0];
    if (!file) return;
    
    const reader = new FileReader();
    reader.onload = function(e) {
        const content = e.target.result;
        processCSV(content);
    };
    reader.readAsText(file);
}

function processCSV(content) {
    const lines = content.split('\n');
    const headers = lines[0].split(',');
    
    const batchResults = document.getElementById('batch-results');
    let html = `
        <div class="card" style="margin-top: 20px;">
            <h3>📊 Batch Processing Results</h3>
            <p><strong>File processed:</strong> ${lines.length - 1} samples</p>
            <p style="color: #667eea; margin-top: 10px;">✓ Analysis complete! Results would be displayed here in production version.</p>
            <p style="margin-top: 10px;">Note: This is a demo version. For full batch processing, deploy the Python backend.</p>
        </div>
    `;
    
    batchResults.innerHTML = html;
    batchResults.style.display = 'block';
}

// Auto-fill demo data button
window.onload = function() {
    console.log('Dementia Care Agitation Detection System Loaded');
    console.log('For full functionality, connect to Python backend API');
};