from pathlib import Path 
import duckdb 


# Build up the conection with data base
class DataCatalog:
    def __init__(self, project_root: Path):
        self.root = Path(project_root)
        self.data_root = self.root / "data"

        # One DuckDB connection for this catalog instance 
        self.con = duckdb.connect(database=":memory:")

    def register(self):
        """Expose exisiting Parquet datasets as DuckDB views"""

        datasets = {
            "daily_primitives": "daily/primitives",
            "intraday_5min": "intraday/5min",
            "spread_distribution": "intraday/spread_distribution"
        }

        for name, relative_path in datasets.items():
            folder = self.data_root / relative_path
            pattern = str(folder / "*.parquet")

            if not any(folder.glob("*.parquet")):
                raise FileNotFoundError(
                    f"No parquet files found in {folder}"
                )

            self.con.read_parquet(
                pattern,
                hive_partitioning=False,
            ).create_view(name, replace=True)

    def register_benchmark(self):

        """Register historical CSI 300 index prices."""

        path = (
            self.data_root
            / "reference/csi300_daily.parquet"
        )

        if not path.is_file():

            raise FileNotFoundError(
                f"Benchmark data not found: {path}"
            )

        self.con.read_parquet(
            str(path),
            hive_partitioning=False,
        ).create_view(
            "benchmark_daily",
            replace=True,
        )

        n_rows, n_dates, n_valid = self.con.execute("""
            SELECT
                COUNT(*),
                COUNT(DISTINCT date),
                COUNT(*) FILTER (
                    WHERE index_close > 0
                      AND ISFINITE(index_close)
                )
            FROM benchmark_daily
        """).fetchone()

        if n_rows == 0:
            raise ValueError("Empty benchmark dataset")

        if n_rows != n_dates:
            raise ValueError(
                "Missing or duplicate benchmark dates"
            )

        if n_rows != n_valid:
            raise ValueError("Invalid benchmark prices")


    def close(self):
            self.con.close()

            