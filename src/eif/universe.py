from duckdb import DuckDBPyConnection


# Provisional Shanghai and Shenzhen
# ordinary A-share code families.

SZ_EQUITY_PATTERN = (
    r"(000|001|002|003|300|301)[0-9]{3}[.]SZ"
)

SH_EQUITY_PATTERN = (
    r"(600|601|603|605|688)[0-9]{3}[.]SH"
)


def equity_predicate() -> str:
    """
    Return the SQL condition identifying
    candidate ordinary A-share equities.
    """

    return f"""
        (
            REGEXP_FULL_MATCH(
                UPPER(wind_code),
                '{SZ_EQUITY_PATTERN}'
            )
            OR
            REGEXP_FULL_MATCH(
                UPPER(wind_code),
                '{SH_EQUITY_PATTERN}'
            )
        )
    """


# Using WHERE to filter the universe
def register_equity_view(
    con: DuckDBPyConnection,
) -> None:
    """ 
    Register a logical equity-only view
    over the existing daily primitives.
    """

    condition = equity_predicate()

    con.execute(
        f"""
        CREATE OR REPLACE TEMP VIEW 
            equity_daily_primitives AS

        SELECT *
        FROM daily_primitives

        WHERE {condition}
    """
    )

