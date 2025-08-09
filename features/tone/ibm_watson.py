from typing import Dict, List
import os
from collections import defaultdict


def compute_ibm_tone_if_configured(user_to_texts: Dict[str, List[str]]) -> Dict[str, Dict[str, float]]:
    api_key = os.getenv("IBM_WATSON_TONE_API_KEY")
    url = os.getenv("IBM_WATSON_TONE_URL")
    if not api_key or not url:
        return {}

    try:
        from ibm_watson import ToneAnalyzerV3
        from ibm_cloud_sdk_core.authenticators import IAMAuthenticator
    except Exception:
        return {}

    authenticator = IAMAuthenticator(api_key)
    tone_analyzer = ToneAnalyzerV3(version="2021-08-01", authenticator=authenticator)
    tone_analyzer.set_service_url(url)

    result: Dict[str, Dict[str, float]] = {}
    for user_id, texts in user_to_texts.items():
        tone_acc = defaultdict(list)
        for t in texts:
            if not t or not t.strip():
                continue
            try:
                tone_analysis = tone_analyzer.tone(text=t, content_type="text/plain").get_result()
                tones = tone_analysis.get("document_tone", {}).get("tones", [])
                for tone in tones:
                    tone_name = tone.get("tone_name", "").lower().replace(" ", "_")
                    score = float(tone.get("score", 0.0))
                    if tone_name:
                        tone_acc[tone_name].append(score)
            except Exception:
                continue
        if not tone_acc:
            continue
        result[user_id] = {f"tone_ibm_{k}": sum(v) / max(1, len(v)) for k, v in tone_acc.items()}

    return result
