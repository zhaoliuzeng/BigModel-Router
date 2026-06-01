from src.config.schema import RouteRule


class NoRuleMatchedError(Exception):
    pass


class RuleMatcher:
    def __init__(self, rules: list[RouteRule]):
        self._rules = rules

    def match(self, features: dict) -> tuple[str, str, list[str]]:
        for rule in self._rules:
            if self._check_conditions(rule.conditions, features):
                return rule.target, rule.name, list(rule.fallback)
        raise NoRuleMatchedError("no rule matched for features: {}".format(features))

    def _check_conditions(self, conditions, features):
        for cond in conditions:
            field_val = features.get(cond.field)
            if cond.operator == "equals":
                if field_val != cond.value:
                    return False
        return True
