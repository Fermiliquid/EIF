from dataclasses import dataclass



@dataclass(frozen=True)
class FeatureSpec:
    # This is for the metadata of features
    feature_id: str
    name: str
    family: str 


# Fixed identifiers from the research document.
# Never renumber existing features.
FEATURE_DEFINITIONS = (
    ("F01", "Normalized open"),
    ("F02", "Normalized high"),
    ("F03", "Normalized low"),
    ("F04", "Daily log return"),
    ("F05", "Intraday return"),
    ("F06", "20-day price efficiency ratio"),
    ("F07", "Close location value"),
    ("F08", "5-day momentum"),
    ("F09", "20-day momentum"),
    ("F10", "60-day momentum"),
    ("F11", "Moving-average deviation"),
    ("F12", "Close versus daily VWAP"),

    ("F13", "Daily log range"),
    ("F14", "5-day return volatility"),
    ("F15", "20-day return volatility"),
    ("F16", "Intraday realized volatility"),
    ("F17", "Intraday downside variation"),
    ("F18", "20-day overnight-gap volatility"),
    ("F19", "Intraday downside share"),
    ("F20", "60-day return skewness"),
    ("F21", "20-day maximum drawdown"),
    ("F22", "20-day return autocorrelation"),

    ("F23", "Log daily share volume"),
    ("F24", "Log daily traded notional"),
    ("F25", "Free-float turnover ratio"),
    ("F26", "Relative share volume"),
    ("F27", "Relative traded notional"),
    ("F28", "Late-session activity share"),
    ("F29", "Intraday volume-direction pressure"),
    ("F30", "Log free-float capitalization"),

    ("F31", "Mean relative quoted spread"),
    ("F32", "90th-percentile relative spread"),
    ("F33", "Normalized five-level depth"),
    ("F34", "Depth coefficient of variation"),
    ("F35", "20-day Amihud illiquidity"),
    ("F36", "Depth replenishment proxy"),
    ("F37", "High-spread time fraction"),

    ("F38", "Mean top-level imbalance"),
    ("F39", "Mean five-level imbalance"),
    ("F40", "Five-level imbalance persistence"),
    ("F41", "Late-session positive imbalance share"),
    ("F42", "Top-level depth concentration"),
    ("F43", "Bid-ask book slope asymmetry"),
    ("F44", "Spread-weighted microprice deviation"),

    ("F45", "CSI 300 daily return"),
    ("F46", "CSI 300 5-day return"),
    ("F47", "CSI 300 20-day return"),
    ("F48", "CSI 300 20-day volatility"),
    ("F49", "Advancing-stock fraction"),
    ("F50", "Fraction at 20-day highs"),
    ("F51", "Fraction above 20-day average"),
    ("F52", "Market turnover activity surprise"),
    ("F53", "Equal-weight market return"),
    ("F54", "Cross-sectional return dispersion"),
    ("F55", "Market median relative spread"),
    ("F56", "Market median Amihud illiquidity"),
    ("F57", "Daily benchmark-relative return"),
    ("F58", "20-day benchmark-relative momentum"),
    ("F59", "60-day market beta"),
    ("F60", "60-day residual volatility"),
    ("F61", "Industry daily return"),
    ("F62", "20-day industry excess momentum"),
    ("F63", "Market momentum percentile"),
    ("F64", "Industry momentum percentile"),
)


def feature_family(number: int) -> str:
    if number <= 12:
        return "price_momentum"
    if number <= 22:
        return "volatility"
    if number <= 30:
        return "activity"
    if number <= 37:
        return "liquidity"
    if number <= 44:
        return "microstructure"
    return "market_context"


class FeatureRegistry:

    def __init__(self):
        # dict to store the features as object, key is the feature id, e.g. F01.
        self._features = {}

        for feature_id, name in FEATURE_DEFINITIONS:
            number = int(feature_id[1:])

            if feature_id in self._features:
                raise ValueError(f"Duplicate ID: {feature_id}")

            self._features[feature_id] = FeatureSpec(
                feature_id=feature_id,
                name=name,
                family=feature_family(number=number)
            )

        expected = {
            f"F{i:02d}" for i in range(1, 65)
        }

        if set(self._features) != expected:
            raise ValueError("Feature IDs must be F01-F64")

    # return a list contains the different features as object
    def get(self, feature_id: str) -> FeatureSpec:
        return self._features[feature_id]

    def all(self) -> list[FeatureSpec]:
        return self._features.values()

    def ids(self) -> list[str]:
        return self._features.keys()


'''
registry = FeatureRegistry()
feature = registry.get("F63")

print(feature.name)
print(feature.family)
print(feature.feature_id)
'''


