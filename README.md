# A2 – Model Tracking with MLflow and FastAPI

## Overview
This assignment adds model tracking and version control to our ML deployment using **MLflow Model Registry** and enhances the **FastAPI** application with better validation and testing.

---

## MLflow Model Registry Setup
Registered the linear regression model to MLflow for version tracking.

**Key steps**
- Created custom model wrapper with `.predict()` method for MLflow compatibility
- Registered model in MLflow tracking server
- Model appears in MLflow UI with version history


---

## Enhanced FastAPI Application
Updated the FastAPI app to load models from MLflow registry and added data validation.

**Key improvements**
- Input validation requiring exactly 13 numeric features
- Loads models from MLflow registry instead of local files
- Better error handling with proper HTTP status codes

**Local test**
```bash
cd A2/app
uvicorn main:app --reload
```
Then visit [http://127.0.0.1:8000/docs](http://127.0.0.1:8000/docs) to test the API.

---

## Testing
Added basic tests to verify API functionality.

**Test cases**
- Normal prediction with valid data
- Error handling for insufficient features
- Error handling for excessive features  
- Error handling for wrong data types

**Run tests**
```bash
pytest test_main.py
```

---

## Version Control
Added application and model version tracking.

**Version features**
- Application version: 0.1.0
- Model version selection in API requests
- Metadata in responses including timestamps

**Response format**
```json
{
  "prediction": 24.5,
  "metadata": {
    "app_version": "0.1.0",
    "model_version": "latest",
    "timestamp": "2024-01-15T10:30:00.123456"
  }
}
```

---

## References & Acknowledgment

* [MLflow Documentation](https://mlflow.org/docs/latest/ml/getting-started/registering-first-model/)
* [Pydantic Validation](https://fastapi.tiangolo.com/tutorial/body/)
* [FastAPI Testing Guide](https://fastapi.tiangolo.com/tutorial/testing/)

This assignment was completed by **Xiao Yang**.  
All code, MLflow setup, and testing implementations were done by the author.  
AI tools (ChatGPT) were used to help **understand MLflow model registration requirements**, **debug issues**, and **improve documentation clarity**.  
All actual implementation and deployment work was performed manually by the author.

---