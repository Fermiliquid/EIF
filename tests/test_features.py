from pathlib import Path


from eif.catalog import DataCatalog
from eif.feature_registry import FeatureRegistry
from eif.features.daily import (
    DAILY_EXPRESSIONS, 
    build_daily_query
)



ROOT = Path(__file__).resolve().parents[1]
DATE = 20170103


def main():

    registry = FeatureRegistry()

    print("=== FEATURE REGISTRY ===")
    print(f"Total definitions: {len(registry.all())}")
    print(f"Daily implementations: {len(DAILY_EXPRESSIONS)}")  


    feature_ids = list(DAILY_EXPRESSIONS)

    for feature_id in feature_ids:
        spec = registry.get(feature_id)

        print(
            f"{spec.feature_id}: {spec.name}"
        )

    catalog = DataCatalog(ROOT)

    try:
        catalog.register()
        con = catalog.con
        sql = build_daily_query(
            feature_ids=feature_ids, 
            filter_by_date=True
            )

        print("\n=== Generated SQL ===")
        print(sql)

        df = con.execute(sql, [DATE]).df() 

        print("\n=== RESULT ===")
        print(f"Rows: {len(df)}")
        print(f"Columns: {len(df.columns)}")
      
        selected = [
            "date",
            "wind_code",
            "F07",
            "F16",
            "F19",
            "F31",
            "F34",
            "F39",
        ]

        print(df[selected].head(10).to_string(index=False))


        # 5. Validate basic mathematical constraints
        assert len(df) > 0

        assert not df.duplicated(
            ["date", "wind_code"]
        ).any()

        assert df["F07"].dropna().between(
            -1 - 1e-10, 1 + 1e-10
        ).all()

        assert (df["F16"].dropna() >= 0).all()
        assert (df["F17"].dropna() >= 0).all()
        assert (df["F34"].dropna() >= 0).all()

        assert df["F19"].dropna().between(
            -1e-10, 1 + 1e-10
        ).all()

        valid_rv = df[["F16", "F17"]].dropna()

        assert (
            valid_rv["F17"] <= valid_rv["F16"] + 1e-10
        ).all()

        # F28: Late-session activity share

        assert df["F28"].dropna().between(
            0.0, 1.0
        ).all()

        # F29: Intraday volume-direction pressure

        assert df["F29"].dropna().between(
            -1.0 - 1e-10,
            1.0 + 1e-10,
        ).all()

        # F05: Intraday log return

        assert len(df["F05"].dropna()) > 0



        # 6. Examine feature availability
        coverage = (
            df[feature_ids]
            .notna()
            .mean()
            .sort_values()
        )

        print(
            df[
                [
                    "date",
                    "wind_code",
                    "F05",
                    "F28",
                    "F29",
                ]
            ].head(20)
        )


        print("\n=== FEATURE COVERAGE ===")
        print(coverage.to_string())

        print("\nAll validation checks passed.")

    finally:
        catalog.close()


if __name__ == "__main__":
    main()
