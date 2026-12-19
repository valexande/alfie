"""Plain-language ``summary`` string for the bias report, for agents to reuse."""

from __future__ import annotations

from typing import Any


def _group_name(group: dict[str, Any]) -> str:
    return ", ".join(f"{name}={value}" for name, value in group["group"].items())


def _gap(analyses: list[dict[str, Any]], key: str) -> dict[str, Any] | None:
    """The analysis with the widest measured gap for one disparity metric."""
    measured = [a for a in analyses if a["disparities"].get(key) is not None]
    return max(measured, key=lambda a: a["disparities"][key], default=None)


def _extremes(analysis: dict[str, Any], read: Any) -> tuple[str, float, str, float]:
    groups = [
        (read(group), _group_name(group))
        for group in analysis["groups"]
        if not group["below_minimum_group_size"] and read(group) is not None
    ]
    low, high = min(groups), max(groups)
    return high[1], high[0], low[1], low[0]


def summarize_bias(report: dict[str, Any]) -> str:
    """Describe the widest group gaps and the flags, without a fairness verdict."""
    overview, analyses = report["overview"], report["analyses"]
    observed = overview["outcome_source"] == "observed_target"
    source = "observed outcomes" if observed else "model predictions"
    task = overview["task_type"].replace("_", " ")
    lines = [
        f"The bias report compares {source} ({task}) across groups of "
        f"{', '.join(overview['sensitive_attributes'])} on {overview['rows']:,} rows."
    ]

    found = False
    selection = _gap(analyses, "demographic_parity_difference")
    if selection and overview["task_type"] == "binary_classification":
        found = True
        if selection["disparities"]["demographic_parity_difference"] == 0:
            lines.append("All compared groups have the same positive-outcome rate.")
        else:
            high, high_rate, low, low_rate = _extremes(selection, lambda g: g["selection_rate"])
            lines.append(
                f"The widest gap in positive outcomes ({overview['positive_label']}) is "
                f"{high_rate:.1%} for {high} against {low_rate:.1%} for {low}."
            )
    recall = _gap(analyses, "equal_opportunity_difference")
    if recall and recall["disparities"]["equal_opportunity_difference"] > 0:
        high, high_rate, low, low_rate = _extremes(
            recall, lambda g: g["performance"]["true_positive_rate"]
        )
        lines.append(
            f"Actual positive cases are recognised {high_rate:.1%} of the time for {high} "
            f"but {low_rate:.1%} for {low}."
        )
    if overview["task_type"] == "multiclass_classification":
        scored = [
            (a, *_extremes(a, lambda g: g.get("performance", {}).get("accuracy")))
            for a in analyses
            if sum(
                not g["below_minimum_group_size"] and "performance" in g for g in a["groups"]
            ) > 1
        ]
        if scored:
            found = True
            _, high, high_rate, low, low_rate = max(scored, key=lambda s: s[2] - s[4])
            lines.append(
                f"All compared groups have the same accuracy ({high_rate:.1%})."
                if high_rate == low_rate
                else f"The widest accuracy gap is {high_rate:.1%} for {high} against "
                f"{low_rate:.1%} for {low}."
            )
    error = _gap(analyses, "mae_difference")
    if error:
        found = True
        high, high_error, low, low_error = _extremes(error, lambda g: g["performance"].get("mae"))
        lines.append(
            f"The average prediction error is the same for all compared groups ({high_error:.4g})."
            if high_error == low_error
            else f"The average prediction error is largest for {high} ({high_error:.4g}) and "
            f"smallest for {low} ({low_error:.4g})."
        )
    if not found:
        lines.append("No group gaps could be measured with the supplied columns and group sizes.")

    if report["flags"]:
        attributes = dict.fromkeys(" × ".join(flag["attributes"]) for flag in report["flags"])
        count = len(report["flags"])
        lines.append(
            f"{count} review flag{'' if count == 1 else 's'} raised, for {', '.join(attributes)}: "
            "human review is recommended."
        )
    else:
        lines.append("No screening threshold was crossed.")
    lines.append("These are screening indicators, not proof of fairness or discrimination.")
    return " ".join(lines)
