from src.router.detector import ContentDetector


def test_detect_has_image_with_image_url():
    detector = ContentDetector()
    messages = [
        {"role": "user", "content": [
            {"type": "text", "text": "describe this"},
            {"type": "image_url", "image_url": {"url": "data:image/png;base64,abc123"}},
        ]}
    ]
    features = detector.extract_features(messages)
    assert features["has_image"] is True


def test_detect_has_image_with_base64_image():
    detector = ContentDetector()
    messages = [
        {"role": "user", "content": [
            {"type": "image_url", "image_url": {"url": "data:image/jpeg;base64,/9j/4AAQ"}},
        ]}
    ]
    features = detector.extract_features(messages)
    assert features["has_image"] is True


def test_detect_no_image_pure_text():
    detector = ContentDetector()
    messages = [
        {"role": "system", "content": "You are helpful."},
        {"role": "user", "content": "Hello world"},
        {"role": "assistant", "content": "Hi there!"},
    ]
    features = detector.extract_features(messages)
    assert features["has_image"] is False


def test_detect_no_image_empty_messages():
    detector = ContentDetector()
    messages = []
    features = detector.extract_features(messages)
    assert features["has_image"] is False


def test_detect_has_image_multiple_messages():
    detector = ContentDetector()
    messages = [
        {"role": "user", "content": "Hello"},
        {"role": "user", "content": [
            {"type": "image_url", "image_url": {"url": "https://example.com/img.png"}},
        ]},
    ]
    features = detector.extract_features(messages)
    assert features["has_image"] is True
