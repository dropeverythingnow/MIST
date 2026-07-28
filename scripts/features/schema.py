from __future__ import annotations

DEFAULT_GRIB_FEATURES = [
    "t_850",
    "u_850",
    "v_850",
    "r_850",
    "t_700",
    "u_700",
    "v_700",
    "r_700",
    "t_500",
    "u_500",
    "v_500",
    "r_500",
]

METAR_EXCLUDE_COLUMNS = {
    "airport_code",
    "valid",
    "special_report_flag",
    "weather_codes",
    "raw_metar",
    "mslp_hpa",
    "wind_gust_mps",
    "cloud_cover_1",
    "cloud_cover_2",
    "cloud_cover_3",
    "cloud_cover_4",
    "cloud_height_ft_1",
    "cloud_height_ft_2",
    "cloud_height_ft_3",
    "cloud_height_ft_4",
    "ceiling_ft",
    "wx_snow_ice_flag",
    "wx_freezing_flag",
    "flight_category",
    "flight_category_id",
    "flight_category_valid",
    "precip_regime",
    "precip_regime_id",
}

REQUIRED_METAR_COLUMNS = {
    "gust_present_flag",
    "wx_missing_flag",
    "wx_precip_flag",
    "wx_rain_flag",
    "wx_snow_ice_flag",
    "wx_shower_flag",
    "wx_thunder_flag",
    "wx_fog_mist_flag",
    "wx_haze_smoke_flag",
    "wx_dust_sand_flag",
    "wx_nearby_flag",
    "wx_freezing_flag",
    "wx_intensity_id",
}

TARGET_TASKS = {"flight", "precip"}

FEATURE_TYPE_TO_ID = {
    "continuous": 0,
    "binary": 1,
    "categorical": 2,
    "circular": 3,
    "censored_continuous": 4,
    "missing_heavy": 5,
}

SOURCE_TO_ID = {"AWOS": 0, "METAR": 1, "GRIB": 2}


def is_awos_wx_feature(name: str) -> bool:
    return name.startswith("weather_")


def is_metar_wx_feature(name: str) -> bool:
    return name.startswith("wx_")


def infer_feature_type(name: str) -> str:
    lowered = name.lower()
    if "direction" in lowered or lowered.endswith("_dir"):
        return "circular"
    if "visibility" in lowered or "rvr" in lowered:
        return "censored_continuous"
    if "cloud" in lowered or "ceiling" in lowered:
        return "missing_heavy"
    if lowered.endswith("_mask") or lowered.endswith("_flag"):
        return "binary"
    if lowered.endswith("_code_id") or lowered.endswith("_code"):
        return "categorical"
    return "continuous"

