from __future__ import annotations

import argparse
import os

import requests


DATASET_API_URL = "https://huggingface.co/api/datasets/ai4bharat/Shrutilipi"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Check access to AI4Bharat Shrutilipi metadata.")
    parser.add_argument("--hf-token-env", default="HF_TOKEN")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    headers = {}
    token = os.getenv(args.hf_token_env)
    if token:
        headers["Authorization"] = f"Bearer {token}"

    response = requests.get(DATASET_API_URL, headers=headers, timeout=30)
    response.raise_for_status()
    payload = response.json()
    configs = [
        item["config_name"]
        for item in payload.get("cardData", {}).get("dataset_info", [])
        if "config_name" in item
    ]

    print(f"dataset: {payload.get('id')}")
    print(f"gated: {payload.get('gated')}")
    print(f"configs: {', '.join(configs)}")
    print("access_note: file downloads require Hugging Face gate acceptance and HF_TOKEN")


if __name__ == "__main__":
    main()

