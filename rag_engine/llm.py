import json

import boto3

# Claude Haiku 4.5 on Amazon Bedrock: the cheapest Claude model this AWS account can call.
# Credentials come from AWS_ACCESS_KEY_ID / AWS_SECRET_ACCESS_KEY (Streamlit secrets or .env).
BEDROCK_REGION = "us-east-1"
CLAUDE_MODEL_ID = "us.anthropic.claude-haiku-4-5-20251001-v1:0"

_bedrock = boto3.client("bedrock-runtime", region_name=BEDROCK_REGION)


def ask_claude(system: str, user: str, max_tokens: int, temperature: float) -> str:
    """Sends one question to Claude on Bedrock and returns the reply text."""
    response = _bedrock.invoke_model(
        modelId=CLAUDE_MODEL_ID,
        body=json.dumps({
            "anthropic_version": "bedrock-2023-05-31",
            "system": system,
            "messages": [{"role": "user", "content": user}],
            "max_tokens": max_tokens,
            "temperature": temperature,
        }),
        contentType="application/json",
        accept="application/json",
    )
    body = json.loads(response["body"].read())
    return "".join(block["text"] for block in body["content"] if block["type"] == "text").strip()
