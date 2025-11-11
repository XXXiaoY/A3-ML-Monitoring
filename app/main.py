import time

from typing import List
from fastapi import FastAPI, HTTPException
from opentelemetry.sdk.trace import TracerProvider
from prometheus_fastapi_instrumentator import Instrumentator
from pydantic import BaseModel, Field
from prometheus_client import Gauge
from datetime import datetime
import numpy as np
import joblib
import os
import sys
import logging
from opentelemetry.exporter.jaeger.thrift import JaegerExporter
from opentelemetry.sdk.trace.export import BatchSpanProcessor
from opentelemetry.instrumentation.fastapi import FastAPIInstrumentor
sys.path.append("/app")  # 确保能 import model.py
from model import LassoModel
from opentelemetry import trace


logging.basicConfig(level=logging.INFO)
app = FastAPI(title="Local Model API", version="1.0")

# Prometheus metric
PREDICTION_GAUGE = Gauge("model_prediction_value", "Prediction value from the model")

#initialize TracerProvider
provider = TracerProvider()
trace.set_tracer_provider(provider)

tracer = trace.get_tracer("fastapi.predict")

# config Jaeger exporter
jaeger_exporter = JaegerExporter(
    agent_host_name="jaeger",
    agent_port=6831,
)

# 添加处理器
span_processor = BatchSpanProcessor(jaeger_exporter)
provider.add_span_processor(span_processor)

FastAPIInstrumentor.instrument_app(app, tracer_provider=provider)

# Prometheus metrics
Instrumentator().instrument(app).expose(app)

# load model
model = None
try:
    model_path = "/app/model.joblib"
    logging.info(f"Attempting to load model from: {model_path}")
    model = joblib.load(model_path)
    logging.info(" Model loaded successfully.")
except Exception as e:
    logging.error(f" Failed to load model: {e}")

class InputData(BaseModel):
    features: List[float] = Field(..., min_items=13, max_items=13)

@app.post("/predict")
def predict(data: InputData):
    start_time = time.time()

    try:
        if model is None:
            raise ValueError("Model not loaded properly.")

        # 输入与预测
        X = np.array(data.features).reshape(1, -1)
        prediction = model.predict(X)
        prediction_float = float(prediction[0])

        # ✅ 获取当前 FastAPI 自动生成的 span
        span = trace.get_current_span()

        # ✅ 添加自定义 trace 属性（这些将直接显示在 Jaeger 的 Tags 中）
        span.set_attribute("model.input.features", str(data.features))
        span.set_attribute("model.prediction.value", prediction_float)
        span.set_attribute("request.timestamp", datetime.now().isoformat())

        duration_ms = (time.time() - start_time) * 1000
        span.set_attribute("request.duration_ms", duration_ms)

        # 更新 Prometheus 指标
        PREDICTION_GAUGE.set(prediction_float)

        return {
            "prediction": prediction_float,
            "timestamp": datetime.now().isoformat()
        }

    except Exception as e:
        span = trace.get_current_span()
        span.set_attribute("error", True)
        span.set_attribute("error.message", str(e))
        raise HTTPException(status_code=500, detail=f"Prediction failed: {e}")