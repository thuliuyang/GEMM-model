# GEMM Premature Mortality Calculation

## Function

`gemm_mortality.py` estimates annual premature deaths attributable to long-term
PM2.5 exposure using the Global Exposure Mortality Model (GEMM).

The script:

- calculates mortality for COPD, lung cancer (LC), lower respiratory infection
  (LRI), ischemic heart disease (IHD), and stroke;
- uses a fixed 2018 PM2.5 exposure field and population projections for 2018,
  2025, 2030, 2035, 2040, 2045, 2050, 2055, and 2060;
- reports mean, lower, and upper national mortality estimates by cause; and
- writes a total mean mortality grid for each year.

Run the model from this directory:

```bash
python gemm_mortality.py
```

## Input data

Place all input files directly in the `input/` directory.

| Filename | Content |
| --- | --- |
| `gemm_parameters.csv` | GEMM coefficients: `cause`, `age`, `Theta`, `With standard error Theta`, `alpha`, `mu`, and `gamma` |
| `pm25_2018.nc` | 2018 PM2.5 concentration with variables `lat`, `lon`, and `PM25` |
| `china_mask.nc` | China grid mask in variable `mask` |
| `population_structure.csv` | Age- and sex-specific population shares for every model year |
| `baseline_mortality.xlsx` or `baseline_mortality.xls` | Cause-, age-, sex-, and year-specific baseline mortality rates |
| `population_<year>.nc` | Population count in variable `pop` for each model year |

The PM2.5, population, and mask grids must have the same dimensions.

## References

1. Burnett, R. T., et al. (2018). Global estimates of mortality associated with
   long-term exposure to outdoor fine particulate matter. *Proceedings of the
   National Academy of Sciences*, 115(38), 9592-9597.
   https://doi.org/10.1073/pnas.1803222115
2. Rose, A. N., McKee, J. J., Urban, M. L., Bright, E. A., and Sims, K. M.
   (2019). *LandScan 2018*. Oak Ridge National Laboratory.
   https://landscan.ornl.gov/
3. Institute for Health Metrics and Evaluation. *Global Burden of Disease Study
   2019 Data Resources*.
   https://ghdx.healthdata.org/gbd-2019/datainput-sources
