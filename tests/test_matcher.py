import pytest
from src.router.matcher import RuleMatcher, NoRuleMatchedError
from src.config.schema import RouteRule, RuleCondition


def make_rule(name, conditions, target, fallback=None):
    return RouteRule(
        name=name,
        conditions=conditions or [],
        target=target,
        fallback=fallback or [],
    )


def test_match_first_rule_with_image():
    rules = [
        make_rule("r1", [RuleCondition(type="content_check", field="has_image", operator="equals", value=True)], "vision-model", ["fallback-1"]),
        make_rule("r2", [], "text-model"),
    ]
    matcher = RuleMatcher(rules)
    target, name, fallback = matcher.match({"has_image": True})
    assert target == "vision-model"
    assert fallback == ["fallback-1"]


def test_match_fallback_to_default_rule():
    rules = [
        make_rule("r1", [RuleCondition(type="content_check", field="has_image", operator="equals", value=True)], "vision-model"),
        make_rule("r2", [], "text-model", ["fallback-text"]),
    ]
    matcher = RuleMatcher(rules)
    target, name, fallback = matcher.match({"has_image": False})
    assert target == "text-model"
    assert fallback == ["fallback-text"]


def test_match_empty_conditions_is_catch_all():
    rules = [
        make_rule("catch-all", [], "default-model"),
    ]
    matcher = RuleMatcher(rules)
    target, name, fallback = matcher.match({"has_image": True})
    assert target == "default-model"


def test_match_respects_order():
    rules = [
        make_rule("first", [RuleCondition(type="content_check", field="has_image", operator="equals", value=True)], "vision-model"),
        make_rule("second", [RuleCondition(type="content_check", field="has_image", operator="equals", value=True)], "another-vision"),
    ]
    matcher = RuleMatcher(rules)
    target, name, _ = matcher.match({"has_image": True})
    assert target == "vision-model"


def test_no_rule_matched_raises_error():
    rules = [
        make_rule("r1", [RuleCondition(type="content_check", field="has_image", operator="equals", value=True)], "vision-model"),
    ]
    matcher = RuleMatcher(rules)
    with pytest.raises(NoRuleMatchedError):
        matcher.match({"has_image": False})


def test_condition_equals_with_string_value():
    rules = [
        make_rule("r1", [RuleCondition(type="content_check", field="language", operator="equals", value="zh")], "chinese-model"),
    ]
    matcher = RuleMatcher(rules)
    target, name, _ = matcher.match({"language": "zh"})
    assert target == "chinese-model"
