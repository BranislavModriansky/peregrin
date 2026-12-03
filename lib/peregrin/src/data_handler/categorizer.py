from __future__ import annotations

import polars as pl
from typing import Any

from .._pckg_log import log, CategorizerError


class Categorizer:

    DEFAULT_CATEGORIES = ['set', 'subset', 'group', 'subgroup', 'subsubgroup']


    def __self__(): pass

    def categorize(
        self,
        data: pl.DataFrame,
        keep_which: dict[str, list] | None = None,
        *,
        aggby: list | None = None,
        aggdict: dict[str, Any] | list[pl.Expr] | None = None,
        **kwargs
    ) -> pl.DataFrame:
        """
        Categorize and aggregate data.

        Parameters
        ----------
        data : pl.DataFrame
            The input DataFrame to be categorized and aggregated

        keep_which : dict[str, list], optional
            A dictionary containing the keys = columns with given keys that are to be retained `{<column>: list[<selected values>]}`.

        aggby : list, optional
            A list of columns to group by for aggregation. Default is an empty list.

        aggdict : dict | list[pl.Expr], optional
            Aggregations to apply. Either a dict `{<column>: <func name> | list[<func names>]}`
            (e.g. `{'speed': 'mean', 'dist': ['sum', 'max']}`) or a list of Polars expressions.
        """

        self.data = data
        self.keep_which = keep_which if keep_which is not None else {}
        self.aggby = aggby if aggby is not None else []
        self.aggdict = aggdict if aggdict is not None else {}

        self._checkcats()
        self._filter()

        if self.aggdict and self.aggby:
            self._aggregate()

        return self.data


    def _checkcats(self) -> None:
        """ Check for errors in the provided categories and values. """
        for cat, vals in self.keep_which.items():
            if cat not in self.data.columns:
                log(f"Column '{cat}' not found in DataFrame.", class_=CategorizerError)

            present = set(self.data[cat].unique().to_list())
            if not isinstance(vals, list):
                vals = [vals]
                self.keep_which[cat] = vals
            for val in vals:
                if val not in present:
                    log(f"Value '{val}' not found in column '{cat}'.", class_=CategorizerError)


    def _filter(self) -> None:
        """ Filter DataFrame categories so that they only retain the specified values. """
        for cat, vals in self.keep_which.items():
            try:
                self.data = self.data.filter(pl.col(cat).is_in(vals))
            except Exception as e:
                log(f"Error filtering data category: '{cat}' -> {e}", class_=CategorizerError)


    def _build_agg_exprs(self) -> list[pl.Expr]:
        """ Translate a pandas-style aggregation dict into Polars expressions. """

        if isinstance(self.aggdict, list):
            return self.aggdict

        exprs: list[pl.Expr] = []
        for col, funcs in self.aggdict.items():
            if isinstance(funcs, pl.Expr):
                exprs.append(funcs.alias(col))
                continue

            multiple = isinstance(funcs, (list, tuple))
            for func in (funcs if multiple else [funcs]):
                if not isinstance(func, str):
                    log(f"Unsupported aggregation for column '{col}': {func!r}. Use a string name or pl.Expr.", class_=CategorizerError)
                name = {'nunique': 'n_unique', 'size': 'len'}.get(func, func)
                try:
                    expr = getattr(pl.col(col), name)()
                except AttributeError:
                    log(f"Unknown aggregation '{func}' for column '{col}'.", class_=CategorizerError)
                exprs.append(expr.alias(f"{col}_{func}" if multiple else col))
        return exprs


    def _aggregate(self) -> None:
        """ Aggregate the filtered DataFrame. """

        try:
            self.data = (
                self.data
                .group_by(self.aggby, maintain_order=True)
                .agg(self._build_agg_exprs())
                .sort(self.aggby)
            )
        except CategorizerError:
            raise
        except Exception as e:
            log(f"Error aggregating data: {e}", class_=CategorizerError)



categorize = Categorizer().categorize