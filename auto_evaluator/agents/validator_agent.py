from __future__ import annotations

from pathlib import Path

import requests

from auto_evaluator.state import EvaluationState
from auto_evaluator.utils.file_handlers import (
    build_colab_download_url,
    build_drive_download_url,
    build_raw_github_url,
    detect_submission_type,
)


def validator_agent(state: EvaluationState) -> EvaluationState:
    student = state["current_student"]
    url = str(student.get("submission_link", "")).strip()
    timeout_seconds = state["config"]["app_config"].request_timeout_seconds
    submission_type = detect_submission_type(url)
    resolved_url = url
    if submission_type == "colab":
        resolved_url = build_colab_download_url(url)
    elif submission_type == "drive":
        resolved_url = build_drive_download_url(url)
    elif submission_type == "github" and "/blob/" in url:
        resolved_url = build_raw_github_url(url)

    result = {
        "valid": False,
        "validation_status": "invalid",
        "type": submission_type,
        "url": resolved_url,
        "remark": "",
    }
    if submission_type in {"local_text", "local_dir", "zip"} and not resolved_url.lower().startswith(("http://", "https://")):
        path = Path(resolved_url)
        if path.exists():
            result["valid"] = True
            result["validation_status"] = "valid"
            result["remark"] = "Local submission path is reachable"
        else:
            result["remark"] = "Submission link not accessible"
        state["validation_result"] = result
        return state
    try:
        response = requests.get(
            resolved_url,
            timeout=timeout_seconds,
            allow_redirects=True,
            headers={"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36"},
        )
        if response.status_code >= 400:
            result["remark"] = f"Submission link not accessible (HTTP {response.status_code})"
        elif submission_type == "other":
            result["remark"] = "Submission link not accessible (Unsupported link type)"
        else:
            # Additional check for notebooks/code: if it's HTML, it's likely a login or preview page
            content_type = response.headers.get("Content-Type", "").lower()
            if "text/html" in content_type or response.text.strip().startswith("<!DOCTYPE html"):
                if submission_type in {"colab", "drive", "github"}:
                    result["remark"] = "Link points to a web page instead of the raw file. Ensure the file is shared as 'Anyone with the link can view'."
                else:
                    result["valid"] = True
                    result["validation_status"] = "valid"
                    result["remark"] = "Link is reachable"
            else:
                result["valid"] = True
                result["validation_status"] = "valid"
                result["remark"] = "Link is reachable"
    except Exception as exc:
        result["remark"] = f"Submission link not accessible: {type(exc).__name__} - {str(exc)}"
    state["validation_result"] = result
    return state
