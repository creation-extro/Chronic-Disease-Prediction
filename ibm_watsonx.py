from ibm_watsonx_ai.foundation_models import Model
from ibm_watsonx_ai.credentials import Credentials

# 🔐 Replace with your actual credentials
credentials = Credentials(
    url="https://us-south.ml.cloud.ibm.com",
    api_key="YOUR_IBM_API_KEY"
)

# Granite model (recommended)
model = Model(
    model_id="ibm/granite-13b-chat-v2",
    credentials=credentials,
    project_id="YOUR_PROJECT_ID"
)

def generate_explanation(context):
    prompt = f"""
You are a healthcare AI assistant.
Explain the chronic disease risk in simple terms.
Give preventive guidance.
Do NOT provide diagnosis.
Add a medical disclaimer.

Patient context:
{context}
"""

    response = model.generate_text(
        prompt=prompt,
        params={
            "max_new_tokens": 300,
            "temperature": 0.3
        }
    )

    return response
