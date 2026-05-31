from typing import Any


class ContentDetector:
    def extract_features(self, messages: list[dict[str, Any]]) -> dict[str, Any]:
        features: dict[str, Any] = {}
        features["has_image"] = self._has_image(messages)
        return features

    def _has_image(self, messages: list[dict[str, Any]]) -> bool:
        for msg in messages:
            content = msg.get("content")
            if isinstance(content, list):
                for part in content:
                    if isinstance(part, dict) and part.get("type") == "image_url":
                        return True
        return False
