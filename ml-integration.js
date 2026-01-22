class MLIntegration {
    constructor() {
        this.apiBaseUrl = 'http://localhost:5000/api';
        this.uploadedImages = [];
        this.currentModel = 'efficientnet';
        this.initEventListeners();
    }

    initEventListeners() {
        // Single image upload
        const uploadArea = document.getElementById('uploadArea');
        const imageUpload = document.getElementById('imageUpload');
        
        uploadArea.addEventListener('click', () => imageUpload.click());
        imageUpload.addEventListener('change', (e) => this.handleImageUpload(e));
        
        // Multi-image upload
        const multiUpload = document.getElementById('multiUpload');
        const multiImageUpload = document.getElementById('multiImageUpload');
        
        multiUpload.addEventListener('click', () => multiImageUpload.click());
        multiImageUpload.addEventListener('change', (e) => this.handleMultiImageUpload(e));
        
        // Model selection
        document.querySelectorAll('.model-option').forEach(option => {
            option.addEventListener('click', (e) => this.selectModel(e));
        });
        
        // Analysis buttons
        document.getElementById('analyzeBtn').addEventListener('click', () => this.analyzeSingleImage());
        document.getElementById('advancedAnalyzeBtn').addEventListener('click', () => this.analyzeMultipleImages());
        document.getElementById('compareBtn').addEventListener('click', () => this.compareModels());
    }

    handleImageUpload(event) {
        const file = event.target.files[0];
        if (!file) return;

        const reader = new FileReader();
        reader.onload = (e) => {
            const uploadedImage = document.getElementById('uploadedImage');
            uploadedImage.src = e.target.result;
            uploadedImage.style.display = 'block';
            
            document.getElementById('uploadArea').classList.add('active');
            document.getElementById('analyzeBtn').disabled = false;
            
            // Store image for analysis
            this.uploadedImages = [file];
        };
        reader.readAsDataURL(file);
    }

    handleMultiImageUpload(event) {
        const files = Array.from(event.target.files);
        const previewsContainer = document.getElementById('uploadedPreviews');
        
        files.forEach(file => {
            if (file.type.startsWith('image/')) {
                const reader = new FileReader();
                reader.onload = (e) => {
                    const previewItem = document.createElement('div');
                    previewItem.className = 'preview-item';
                    previewItem.innerHTML = `
                        <img src="${e.target.result}" alt="Preview">
                        <button class="remove-btn">&times;</button>
                    `;
                    
                    previewItem.querySelector('.remove-btn').addEventListener('click', () => {
                        previewItem.remove();
                        this.uploadedImages = this.uploadedImages.filter(f => f !== file);
                    });
                    
                    previewsContainer.appendChild(previewItem);
                    this.uploadedImages.push(file);
                };
                reader.readAsDataURL(file);
            }
        });
    }

    selectModel(event) {
        document.querySelectorAll('.model-option').forEach(option => {
            option.classList.remove('active');
        });
        event.currentTarget.classList.add('active');
        this.currentModel = event.currentTarget.dataset.model;
    }

    async analyzeSingleImage() {
        if (this.uploadedImages.length === 0) return;

        const analyzeBtn = document.getElementById('analyzeBtn');
        analyzeBtn.disabled = true;
        analyzeBtn.innerHTML = '<i class="fas fa-spinner fa-spin"></i> Analyzing...';

        try {
            const formData = new FormData();
            formData.append('image', this.uploadedImages[0]);
            formData.append('model', this.currentModel);

            const response = await fetch(`${this.apiBaseUrl}/analyze`, {
                method: 'POST',
                body: formData
            });

            const result = await response.json();
            this.displayAnalysisResult(result);
            
            // Save to history
            this.saveToHistory(result);
            
        } catch (error) {
            console.error('Analysis error:', error);
            this.showError('Analysis failed. Please try again.');
        } finally {
            analyzeBtn.disabled = false;
            analyzeBtn.textContent = 'Analyze with ML';
        }
    }

    async analyzeMultipleImages() {
        if (this.uploadedImages.length === 0) return;

        const analyzeBtn = document.getElementById('advancedAnalyzeBtn');
        analyzeBtn.disabled = true;
        analyzeBtn.innerHTML = '<i class="fas fa-spinner fa-spin"></i> Running Advanced Analysis...';

        try {
            const formData = new FormData();
            this.uploadedImages.forEach((file, index) => {
                formData.append('images', file);
            });
            formData.append('model', this.currentModel);

            const response = await fetch(`${this.apiBaseUrl}/advanced-analyze`, {
                method: 'POST',
                body: formData
            });

            const results = await response.json();
            this.displayAdvancedResults(results);
            
        } catch (error) {
            console.error('Advanced analysis error:', error);
            this.showError('Advanced analysis failed. Please try again.');
        } finally {
            analyzeBtn.disabled = false;
            analyzeBtn.textContent = 'Run Advanced Analysis';
        }
    }

    displayAnalysisResult(result) {
        // Update risk level
        const riskLevel = document.getElementById('riskLevel');
        riskLevel.textContent = result.risk_level;
        riskLevel.className = `risk-level risk-${result.risk_level.toLowerCase()}`;

        // Update probability
        const probabilityValue = document.getElementById('probabilityValue');
        const probabilityBar = document.getElementById('probabilityBar');
        probabilityValue.textContent = `${result.probability}%`;
        probabilityBar.style.width = `${result.probability}%`;
        probabilityBar.className = `probability-fill probability-${this.getProbabilityClass(result.probability)}`;

        // Update confidence
        document.getElementById('confidenceValue').textContent = `${result.confidence}%`;

        // Update assessment
        document.getElementById('assessmentText').textContent = result.assessment;

        // Update features
        const featureList = document.getElementById('featureList');
        featureList.innerHTML = result.features.map(feature => 
            `<li>${feature}</li>`
        ).join('');
    }

    displayAdvancedResults(results) {
        const resultsContainer = document.getElementById('modelResults');
        resultsContainer.innerHTML = results.map(result => `
            <div class="model-result-card">
                <h4>Image Analysis Result</h4>
                <div class="result-details">
                    <p><strong>Risk Level:</strong> <span class="risk-${result.risk_level.toLowerCase()}">${result.risk_level}</span></p>
                    <p><strong>Probability:</strong> ${result.probability}%</p>
                    <p><strong>Confidence:</strong> ${result.confidence}%</p>
                    <p><strong>Model:</strong> ${result.model_used}</p>
                </div>
            </div>
        `).join('');
    }

    getProbabilityClass(probability) {
        if (probability <= 30) return 'low';
        if (probability <= 70) return 'medium';
        return 'high';
    }

    saveToHistory(result) {
        const history = JSON.parse(localStorage.getItem('skinAnalysisHistory') || '[]');
        history.unshift({
            id: Date.now(),
            timestamp: new Date().toISOString(),
            result: result,
            image: document.getElementById('uploadedImage').src
        });
        
        // Keep only last 50 analyses
        if (history.length > 50) history.pop();
        
        localStorage.setItem('skinAnalysisHistory', JSON.stringify(history));
    }

    loadHistory() {
        const history = JSON.parse(localStorage.getItem('skinAnalysisHistory') || '[]');
        const historyList = document.getElementById('historyList');
        
        historyList.innerHTML = history.map(item => `
            <div class="history-item">
                <img src="${item.image}" alt="Analysis" class="history-image">
                <div class="history-details">
                    <h4>Analysis - ${new Date(item.timestamp).toLocaleDateString()}</h4>
                    <p>Risk: <span class="risk-${item.result.risk_level.toLowerCase()}">${item.result.risk_level}</span></p>
                    <p>Probability: ${item.result.probability}%</p>
                </div>
                <button class="btn btn-secondary" onclick="mlIntegration.viewHistoryItem(${item.id})">View Details</button>
            </div>
        `).join('');
    }

    viewHistoryItem(id) {
        const history = JSON.parse(localStorage.getItem('skinAnalysisHistory') || '[]');
        const item = history.find(h => h.id === id);
        if (item) {
            this.displayAnalysisResult(item.result);
            document.querySelector('[data-page="detection"]').click();
        }
    }

    showError(message) {
        // Create error notification
        const errorDiv = document.createElement('div');
        errorDiv.className = 'error-notification';
        errorDiv.innerHTML = `
            <i class="fas fa-exclamation-circle"></i>
            <span>${message}</span>
        `;
        errorDiv.style.cssText = `
            position: fixed;
            top: 20px;
            right: 20px;
            background: var(--danger);
            color: white;
            padding: 1rem;
            border-radius: 10px;
            z-index: 10000;
            animation: slideIn 0.3s ease;
        `;
        
        document.body.appendChild(errorDiv);
        setTimeout(() => errorDiv.remove(), 5000);
    }
}

// Initialize ML Integration
const mlIntegration = new MLIntegration();