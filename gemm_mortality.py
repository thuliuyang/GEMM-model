"""Estimate PM2.5-attributable premature mortality with GEMM."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from netCDF4 import Dataset


BASE_DIR = Path(__file__).resolve().parent
INPUT_DIR = BASE_DIR / "input"
OUTPUT_DIR = BASE_DIR / "output"

YEARS = (2018, 2025, 2030, 2035, 2040, 2045, 2050, 2055, 2060)
COUNTERFACTUAL_PM25 = 2.4
ALL_AGE_CAUSES = ("COPD", "LC", "LRI")
AGE_SPECIFIC_CAUSES = ("IHD", "STROKE")
CAUSES = ALL_AGE_CAUSES + AGE_SPECIFIC_CAUSES
AGES = tuple(range(25, 85, 5))
SEXES = ("female", "male")
ESTIMATES = {"mean": 0.0, "lower": -2.0, "upper": 2.0}


def relative_risk(excess_pm25, theta, alpha, mu, gamma):
    """Return GEMM relative risk for PM2.5 above the counterfactual level."""
    concentration = np.asarray(excess_pm25, dtype=float)
    if np.any(~np.isfinite(concentration)) or np.any(concentration < 0):
        raise ValueError("Excess PM2.5 must contain finite, non-negative values.")
    if alpha <= 0 or gamma <= 0:
        raise ValueError("GEMM alpha and gamma must be positive.")

    with np.errstate(over="ignore", invalid="ignore"):
        risk = np.exp(
            theta
            * np.log1p(concentration / alpha)
            / (1.0 + np.exp(-(concentration - mu) / gamma))
        )
    if np.any(~np.isfinite(risk)):
        raise ValueError("GEMM relative risk is non-finite; check the input values.")
    return risk


def attributable_fraction(excess_pm25, theta, alpha, mu, gamma):
    """Return the population attributable fraction derived from GEMM risk."""
    risk = relative_risk(excess_pm25, theta, alpha, mu, gamma)
    return (risk - 1.0) / risk


def _age_label(value):
    text = str(value).strip().replace("AllAge", "All Age")
    try:
        number = float(text)
    except ValueError:
        return text
    return str(int(number)) if number.is_integer() else text


def _prepare_parameters(parameters):
    required = {
        "cause",
        "age",
        "Theta",
        "With standard error Theta",
        "alpha",
        "mu",
        "gamma",
    }
    missing = sorted(required.difference(parameters.columns))
    if missing:
        raise ValueError(f"Missing GEMM parameter columns: {missing}")

    table = parameters.copy()
    table["cause"] = table["cause"].astype(str).str.strip()
    table["age"] = table["age"].map(_age_label)
    numeric = ["Theta", "With standard error Theta", "alpha", "mu", "gamma"]
    table[numeric] = table[numeric].apply(pd.to_numeric, errors="raise")
    if not np.isfinite(table[numeric].to_numpy(dtype=float)).all():
        raise ValueError("GEMM parameters must be finite.")
    return table


def _parameter_row(parameters, cause, age):
    rows = parameters.loc[
        (parameters["cause"] == cause) & (parameters["age"] == _age_label(age))
    ]
    if len(rows) != 1:
        raise ValueError(
            f"Expected one GEMM parameter row for cause={cause}, age={age}; "
            f"found {len(rows)}."
        )
    return rows.iloc[0]


def _model_columns():
    return [f"{sex}.{age:02d}" for sex in SEXES for age in AGES]


def _validate_demographic_tables(population_structure, baseline_mortality):
    columns = _model_columns()
    missing_structure = sorted(set(columns).difference(population_structure.index))
    missing_bmr = sorted(set(columns).difference(baseline_mortality.columns))
    missing_causes = sorted(set(CAUSES).difference(baseline_mortality.index))
    if missing_structure:
        raise ValueError(f"Missing population-structure fields: {missing_structure}")
    if missing_bmr:
        raise ValueError(f"Missing baseline-mortality fields: {missing_bmr}")
    if missing_causes:
        raise ValueError(f"Missing baseline-mortality causes: {missing_causes}")

    shares = pd.to_numeric(population_structure, errors="raise")
    rates = baseline_mortality.loc[list(CAUSES), columns].apply(
        pd.to_numeric, errors="raise"
    )
    if not np.isfinite(shares.to_numpy(dtype=float)).all():
        raise ValueError("Population shares must be finite.")
    if not np.isfinite(rates.to_numpy(dtype=float)).all():
        raise ValueError("Baseline mortality rates must be finite.")
    if (shares < 0).any() or (rates < 0).any().any():
        raise ValueError("Population shares and baseline mortality rates cannot be negative.")
    if not np.isclose(float(shares.sum()), 1.0, atol=1e-3, rtol=0.0):
        raise ValueError("Population shares must sum to 1 within a tolerance of 0.001.")
    return shares, rates


def _attributable_fraction_fields(excess_pm25, parameter_row):
    theta = float(parameter_row["Theta"])
    standard_error = float(parameter_row["With standard error Theta"])
    alpha = float(parameter_row["alpha"])
    mu = float(parameter_row["mu"])
    gamma = float(parameter_row["gamma"])
    return {
        name: attributable_fraction(
            excess_pm25,
            theta + multiplier * standard_error,
            alpha,
            mu,
            gamma,
        )
        for name, multiplier in ESTIMATES.items()
    }


def calculate_year(
    year,
    pm25,
    population,
    mask,
    population_structure,
    baseline_mortality,
    parameters,
):
    """Calculate cause-specific national totals and the total mean grid."""
    pm25 = np.asarray(np.ma.filled(pm25, np.nan), dtype=float)
    population = np.asarray(np.ma.filled(population, np.nan), dtype=float)
    mask = np.asarray(np.ma.filled(mask, 0), dtype=float)
    if pm25.shape != population.shape or pm25.shape != mask.shape:
        raise ValueError("PM2.5, population, and mask grids must have the same shape.")

    parameters = _prepare_parameters(parameters)
    shares, rates = _validate_demographic_tables(
        population_structure, baseline_mortality
    )
    valid = (
        (mask > 0)
        & (mask != 71)
        & np.isfinite(pm25)
        & np.isfinite(population)
        & (population > 0)
    )
    population = np.where(valid, population, 0.0)
    excess_pm25 = np.where(
        valid, np.maximum(pm25 - COUNTERFACTUAL_PM25, 0.0), 0.0
    )

    total_grids = {name: np.zeros(pm25.shape, dtype=float) for name in ESTIMATES}
    summary_rows = []

    for cause in CAUSES:
        cause_grids = {name: np.zeros(pm25.shape, dtype=float) for name in ESTIMATES}

        if cause in ALL_AGE_CAUSES:
            parameter_row = _parameter_row(parameters, cause, "All Age")
            fractions = _attributable_fraction_fields(excess_pm25, parameter_row)
            cause_rate = sum(
                float(rates.at[cause, column]) * float(shares[column])
                for column in _model_columns()
            )
            for name in ESTIMATES:
                cause_grids[name] = fractions[name] * population * cause_rate
        else:
            for age in AGES:
                parameter_row = _parameter_row(parameters, cause, age)
                fractions = _attributable_fraction_fields(excess_pm25, parameter_row)
                age_rate = sum(
                    float(rates.at[cause, f"{sex}.{age:02d}"])
                    * float(shares[f"{sex}.{age:02d}"])
                    for sex in SEXES
                )
                for name in ESTIMATES:
                    cause_grids[name] += fractions[name] * population * age_rate

        summary_rows.append(
            {
                "year": int(year),
                "cause": cause,
                **{
                    name: float(np.sum(cause_grids[name], dtype=np.float64))
                    for name in ESTIMATES
                },
            }
        )
        for name in ESTIMATES:
            total_grids[name] += cause_grids[name]

    summary_rows.append(
        {
            "year": int(year),
            "cause": "TOTAL",
            **{
                name: float(np.sum(total_grids[name], dtype=np.float64))
                for name in ESTIMATES
            },
        }
    )
    return pd.DataFrame(summary_rows), total_grids["mean"]


def _required_file(path):
    if not path.is_file():
        raise FileNotFoundError(f"Required input file not found: {path}")
    return path


def _read_grid(path, variable):
    _required_file(path)
    with Dataset(path) as dataset:
        if variable not in dataset.variables:
            raise ValueError(f"Variable '{variable}' not found in {path.name}.")
        return np.asarray(np.ma.filled(dataset.variables[variable][:], np.nan), dtype=float)


def _read_pm25(path):
    _required_file(path)
    with Dataset(path) as dataset:
        required = {"PM25", "lat", "lon"}
        missing = sorted(required.difference(dataset.variables))
        if missing:
            raise ValueError(f"Missing variables in {path.name}: {missing}")
        pm25 = np.asarray(np.ma.filled(dataset.variables["PM25"][:], np.nan), dtype=float)
        lat = np.asarray(dataset.variables["lat"][:], dtype=float)
        lon = np.asarray(dataset.variables["lon"][:], dtype=float)
    if pm25.shape != (lat.size, lon.size):
        raise ValueError("PM2.5 dimensions do not match the latitude and longitude axes.")
    return pm25, lat, lon


def _write_grid(path, year, lat, lon, mortality):
    with Dataset(path, "w", format="NETCDF4") as dataset:
        dataset.createDimension("lat", lat.size)
        dataset.createDimension("lon", lon.size)
        latitude = dataset.createVariable("lat", "f8", ("lat",))
        longitude = dataset.createVariable("lon", "f8", ("lon",))
        deaths = dataset.createVariable("mortality_mean", "f8", ("lat", "lon"))
        latitude.units = "degrees_north"
        longitude.units = "degrees_east"
        deaths.units = "deaths year-1"
        deaths.long_name = "Mean annual PM2.5-attributable premature deaths"
        latitude[:] = lat
        longitude[:] = lon
        deaths[:] = mortality
        dataset.title = "GEMM PM2.5-attributable premature mortality"
        dataset.population_year = int(year)
        dataset.pm25_exposure_year = 2018
        dataset.counterfactual_pm25_ug_m3 = COUNTERFACTUAL_PM25
        dataset.uncertainty_method = "Theta plus or minus two standard errors"


def run(input_directory=INPUT_DIR, output_directory=OUTPUT_DIR, years=YEARS):
    """Run the complete calculation using the documented input directory."""
    input_directory = Path(input_directory)
    output_directory = Path(output_directory)
    output_directory.mkdir(parents=True, exist_ok=True)

    parameters = pd.read_csv(
        _required_file(input_directory / "gemm_parameters.csv")
    )
    structure = pd.read_csv(
        _required_file(input_directory / "population_structure.csv"), index_col=0
    )
    structure.index = pd.to_numeric(structure.index, errors="raise").astype(int)

    baseline_candidates = [
        input_directory / "baseline_mortality.xlsx",
        input_directory / "baseline_mortality.xls",
    ]
    baseline_path = next((path for path in baseline_candidates if path.is_file()), None)
    if baseline_path is None:
        raise FileNotFoundError(
            "Required input file not found: baseline_mortality.xlsx or "
            "baseline_mortality.xls"
        )

    pm25, lat, lon = _read_pm25(input_directory / "pm25_2018.nc")
    mask = _read_grid(input_directory / "china_mask.nc", "mask")
    missing_years = sorted(set(years).difference(structure.index))
    if missing_years:
        raise ValueError(f"Population structure is missing years: {missing_years}")

    summaries = []
    for year in years:
        population = _read_grid(
            input_directory / f"population_{year}.nc", "pop"
        )
        baseline_mortality = pd.read_excel(
            baseline_path, sheet_name=str(year), index_col=0
        )
        summary, mean_grid = calculate_year(
            year,
            pm25,
            population,
            mask,
            structure.loc[year],
            baseline_mortality,
            parameters,
        )
        summaries.append(summary)
        _write_grid(
            output_directory / f"mortality_grid_{year}.nc",
            year,
            lat,
            lon,
            mean_grid,
        )
        total = summary.loc[summary["cause"] == "TOTAL", "mean"].iloc[0]
        print(f"{year}: {total:,.3f} mean attributable deaths")

    pd.concat(summaries, ignore_index=True).to_csv(
        output_directory / "mortality_summary.csv", index=False
    )
    print(f"Results written to: {output_directory.resolve()}")


if __name__ == "__main__":
    run()
