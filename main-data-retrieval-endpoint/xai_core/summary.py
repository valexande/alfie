"""
Plain-language ``summary`` strings for the JSON reports.

An agent combines these into one overall report for the user, so each summary
stands on its own. The text is built only from numbers already in the report.
"""

from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

MAX_LISTED = 10          # names listed before "and N more"
SMALL_SAMPLE = 30        # fewer evaluation rows than this gets a caution
STRONG_CORRELATION = 0.7


def _join(names: Sequence[Any], limit: int = MAX_LISTED) -> str:
    items = [str(name) for name in names]
    if len(items) > limit:
        items = items[:limit] + [f'{len(items) - limit} more']
    if len(items) < 2:
        return ''.join(items)
    return f"{', '.join(items[:-1])} and {items[-1]}"


def _count(number: int, noun: str) -> str:
    return f"{number:,} {noun}{'' if number == 1 else 's'}"


def _confusion(metrics: Dict, charts: Dict) -> Optional[Tuple[List[str], np.ndarray]]:
    """Class names and counts (rows = actual), wherever this model type stores them."""
    chart = charts.get('confusion_matrix')
    if chart:
        labels, matrix = chart['labels'], chart['matrix']
    else:
        matrix = metrics.get('confusion_matrix')
        labels = metrics.get('class_names') or metrics.get('class_labels')
    if matrix is None or labels is None:
        return None
    matrix = np.asarray(matrix, dtype=float)
    if matrix.shape != (len(labels), len(labels)) or matrix.sum() == 0:
        return None
    return [str(label) for label in labels], matrix


def _top_feature(metrics: Dict, importance: Any, charts: Dict) -> Optional[str]:
    if metrics.get('model_type') == 'pytorch_vision':
        return None  # its "importance" table holds per-class accuracy, not features
    shap_rows = (charts.get('shap_summary') or {}).get('features')
    if shap_rows and (shap_rows[0]['mean_abs_shap'] or 0) > 0:
        return (f"The feature that contributes most to the result is "
                f"{shap_rows[0]['feature']} (from SHAP).")
    if not isinstance(importance, pd.DataFrame) or not {'feature', 'importance'} <= set(importance):
        return None
    ranked = importance.dropna(subset=['importance']).sort_values('importance', ascending=False)
    if ranked.empty or ranked.iloc[0]['importance'] <= 0:
        return None
    if metrics.get('has_text_explanations') and len(ranked) == 1:
        return None  # placeholder row: the text column itself
    noun = 'term' if metrics.get('has_text_explanations') else 'feature'
    return (f"The {noun} that contributes most to the result is "
            f"{ranked.iloc[0]['feature']} (from feature importance).")


def _classification(metrics: Dict, charts: Dict) -> List[str]:
    lines = []
    accuracy = metrics.get('accuracy')
    if accuracy is not None:
        lines.append(f"The model has {accuracy:.1%} accuracy on the supplied evaluation data.")
    confusion = _confusion(metrics, charts)
    if confusion is None:
        return lines

    labels, matrix = confusion
    support = matrix.sum(axis=1)
    seen = np.flatnonzero(support)
    recall = np.diag(matrix)[seen] / support[seen]
    worst = int(np.argmin(recall))
    if recall[worst] < 1:
        lines.append(f"The class it misses most often is {labels[seen[worst]]}: "
                     f"{1 - recall[worst]:.1%} of its {_count(int(support[seen[worst]]), 'sample')} "
                     "went to another class.")
    else:
        lines.append("It did not misclassify any evaluation sample.")
    if len(seen) < len(labels):
        missing = [labels[i] for i in np.flatnonzero(support == 0)]
        lines.append(f"The evaluation data has no samples of {_join(missing)}, "
                     "so performance there is unknown.")
    if len(seen) < 2:
        return lines  # nothing to tell apart: no verdict

    # Judge on mean per-class recall, so a dominant class cannot hide a missed one.
    baseline = support.max() / support.sum()
    balanced = recall.mean()
    if np.trace(matrix) / matrix.sum() <= baseline:
        lines.append(f"Overall that is a weak performance: always predicting the most common class "
                     f"would reach {baseline:.1%} accuracy.")
    else:
        verdict = ('a very good' if balanced >= 0.9 else 'a good' if balanced >= 0.75
                   else 'a moderate' if balanced >= 0.6 else 'a weak')
        lines.append(f"Overall that is {verdict} performance (average per-class recall "
                     f"{balanced:.1%}; always predicting the most common class would reach "
                     f"{baseline:.1%} accuracy).")
    return lines


def _regression(metrics: Dict) -> List[str]:
    lines = []
    r2, mae, rmse = metrics.get('r2'), metrics.get('mae'), metrics.get('rmse')
    if mae is not None:
        lines.append(f"Its predictions are off by {mae:.4g} on average (mean absolute error).")
    elif rmse is not None:
        lines.append(f"Its typical prediction error (RMSE) is {rmse:.4g}.")
    if r2 is None:
        return lines
    if r2 <= 0:
        lines.append(f"Overall that is a weak performance: it does no better than always "
                     f"predicting the average value (R² {r2:.2f}).")
    else:
        verdict = ('a very good' if r2 >= 0.9 else 'a good' if r2 >= 0.7
                   else 'a moderate' if r2 >= 0.4 else 'a weak')
        lines.append(f"It explains {r2:.1%} of the variation in the target. "
                     f"Overall that is {verdict} performance.")
    return lines


def _forecasting(metrics: Dict) -> List[str]:
    if metrics.get('forecast_mean') is None:
        return ["No forecast statistics were available."]
    return [f"It produced {_count(metrics['forecast_horizon'], 'forecast value')} averaging "
            f"{metrics['forecast_mean']:.4g}, between {metrics['forecast_min']:.4g} and "
            f"{metrics['forecast_max']:.4g}.",
            "Forecast accuracy was not measured."]


def summarize_model(explainer: Any, metrics: Dict[str, Any], importance: Any,
                    charts: Dict[str, Any]) -> str:
    """What the model does, what drives it, and how well it performs.

    ``metrics`` and ``charts`` are the JSON-ready dicts of the report."""
    problem = str(metrics.get('problem_type') or 'unknown')
    n_samples = metrics.get('n_samples') or 0
    classification = 'class' in problem or problem == 'binary'
    confusion = _confusion(metrics, charts) if classification else None

    task = 'classification' if classification else problem
    intro = f"The trained model performs {task}"
    target = getattr(explainer, 'config', {}).get('label') or getattr(explainer, 'label', None)
    if target is not None:
        intro += f" of {target}"
    if confusion:
        intro += f" between the classes {_join(confusion[0])}"
    if metrics.get('model_type') == 'pytorch_vision':
        intro += f", evaluating {_count(n_samples, 'image')}."
    else:
        columns = list(explainer.X.columns)
        intro += (f", evaluating {_count(len(columns), 'input feature')} ({_join(columns)}) "
                  f"on {_count(n_samples, 'sample')}.")

    lines = [intro]
    top = _top_feature(metrics, importance, charts)
    if top:
        lines.append(top)
    if classification:
        performance = _classification(metrics, charts)
    elif problem == 'forecasting':
        performance = _forecasting(metrics)
    else:
        performance = _regression(metrics)
    lines += performance or ["Performance metrics were not available for this model."]
    if n_samples < SMALL_SAMPLE and problem != 'forecasting':
        lines.append("Very few samples were evaluated, so these figures are uncertain.")
    return ' '.join(lines)


def summarize_data(data_info: Dict, column_info: Dict, analysis: Dict) -> str:
    """Size, column types, missing values, correlations and outliers of a dataset."""
    n_rows, n_cols = data_info['shape']
    types = pd.Series([info['type'] for info in column_info.values()], dtype=object).value_counts()
    lines = [f"The dataset has {_count(n_rows, 'row')} and {_count(n_cols, 'column')} "
             f"({_join([f'{count} {kind}' for kind, count in types.items()])})."]

    missing = {col: n for col, n in data_info['missing_values'].items() if n}
    if missing:
        worst = max(missing, key=missing.get)
        lines.append(f"{sum(missing.values()) / (n_rows * n_cols):.1%} of all values are missing, "
                     f"most of them in {worst} ({missing[worst] / n_rows:.1%} of its rows)."
                     if len(missing) > 1 else
                     f"Only {worst} has missing values ({missing[worst] / n_rows:.1%} of its rows).")
    else:
        lines.append("There are no missing values.")

    matrix = analysis.get('correlation_matrix')
    if matrix is not None:
        values = matrix.to_numpy(dtype=float)
        rows, cols = np.triu_indices(len(matrix), k=1)
        pairs = np.nan_to_num(values[rows, cols])
        best = int(np.argmax(np.abs(pairs)))
        if abs(pairs[best]) >= STRONG_CORRELATION:
            lines.append(f"The strongest correlation is between {matrix.columns[rows[best]]} and "
                         f"{matrix.columns[cols[best]]} ({pairs[best]:.2f}).")
        else:
            lines.append("No two numeric columns are strongly correlated.")

    outliers = {col: o for col, o in (analysis.get('outliers') or {}).items() if o['count']}
    if outliers:
        worst = max(outliers, key=lambda col: outliers[col]['percentage'])
        lines.append(f"{worst} has the most unusual values: {outliers[worst]['percentage']:.1f}% lie "
                     "more than 2 standard deviations from its mean.")
    return ' '.join(lines)
