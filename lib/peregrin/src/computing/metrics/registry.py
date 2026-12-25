from __future__ import annotations

from typing import Any, Callable

import polars as pl

from ...messages import log


class MetricRegistry:
    """Register metric builders and execute their aggregation expressions."""

    def __init__(self) -> None:
        self._builders: dict[str, Callable[[dict], dict[str, Any]]] = {}
        self._order: list[str] = []
        self._derived: dict[str, dict] = {}

    def add(self, metric: str, builder: Callable[[dict], dict[str, Any]]) -> None:
        if metric not in self._builders:
            self._order.append(metric)
        self._builders[metric] = builder

    def add_column(self, metric: str, expression: Callable[[dict], pl.Expr]) -> None:
        self.add(metric, lambda context, name=metric, func=expression: {name: func(context)})

    def add_derived(
        self,
        metric: str,
        dependencies: list[str],
        expression: Callable[[pl.DataFrame], pl.Expr],
    ) -> None:
        self.add(metric, lambda context: {})
        self._derived[metric] = {
            "dependencies": list(dependencies),
            "polars_expression": expression,
        }

    @property
    def metrics(self) -> list[str]:
        return list(self._order)

    def resolve(self, subset: str | list[str] | tuple[str, ...] | set[str] | None = None) -> list[str]:
        if subset is None:
            return self.metrics
        if isinstance(subset, str):
            subset = [subset]
        unknown = [metric for metric in subset if metric not in self._builders]
        if unknown:
            log(self._unknown_metrics_message(unknown), class_="ValueError")
        requested = set(subset)
        return [metric for metric in self._order if metric in requested]

    def _unknown_metrics_message(self, unknown_metrics: list[str]) -> str:
        lines = [
            f"Unknown metric(s): {unknown_metrics}. Available metrics: {self.metrics}."
        ]
        for unknown in unknown_metrics:
            base = next(
                (metric for metric in sorted(self._order, key=len, reverse=True)
                 if unknown.startswith(metric)),
                None,
            )
            if base is not None:
                lines.append(
                    f"'{unknown}' looks like a statistic derived from '{base}' -> request "
                    f"'{base}' instead. Descriptive statistics are always included; "
                    "SEM and bootstrap CI bounds are controlled by their settings."
                )
        return " ".join(lines)

    def compute(self, requested: list[str], context: dict) -> pl.DataFrame:
        aggregation: list[pl.Expr] = []
        postprocessors: list[Callable] = []
        order = [metric for metric in self._order if metric in requested]

        for metric in order:
            for column, item in self._builders[metric](context).items():
                if isinstance(item, pl.Expr):
                    aggregation.append(item.alias(column))
                elif callable(item):
                    postprocessors.append(item)

        for name, expression in context.get("extra_exprs", {}).items():
            aggregation.append(expression.alias(name))

        output = (
            context["data"]
            .group_by(
                context["group_by"],
                maintain_order=context.get("maintain_order", True),
            )
            .agg(aggregation)
        )
        for postprocess in postprocessors:
            output = postprocess(output, context)

        for metric in order:
            spec = self._derived.get(metric)
            if spec is not None:
                output = output.with_columns(
                    spec["polars_expression"](output).alias(metric)
                )

        helpers = [column for column in output.columns if column.startswith("__list_")]
        return output.drop(helpers) if helpers else output
