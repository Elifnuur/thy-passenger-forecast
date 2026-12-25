# Forecasting Turkish Airlines' Monthly Passengers

Holt, Winters and SARIMA forecasts of the number of passengers Turkish Airlines carries each month, written step by step in Python.

I first built these models in Excel for my Forecasting Methods course (IENG 481, Pamukkale University, Fall 2026). This version rewrites them in Python and adds a hold-out test on 2019.

## Results

**One month ahead, January 2015 – December 2019.** The constants are chosen to fit this same history.

| Model | MAD (thousand) | RMSE (thousand) |
|---|---:|---:|
| **Winters** | **212.7** | **281.5** |
| SARIMA (0,1,1)(0,1,0)12 | 229.0 | 294.2 |
| Same month last year | 432.7 | 558.1 |
| Holt | 463.1 | 560.6 |

**A full year ahead.** The models see data only up to December 2018 and forecast all of 2019.

| Model | MAD (thousand) | Average error |
|---|---:|---:|
| **Same month last year** | **171.6** | **2.7%** |
| SARIMA | 197.2 | 3.1% |
| Winters | 478.2 | 7.5% |
| Holt | 884.1 | 13.4% |

![2019 hold-out test](results/holdout_2019.png)

The best model on past data was not the best forecaster. Winters kept adding the growth of earlier years, but passenger numbers fell by about 1% in 2019, the year operations moved to Istanbul Airport. Simply repeating last year was closer. Holt has no seasonal part, so it misses the summer peak in both tests.

For January and February 2020 the Winters and SARIMA forecasts were 1–6% above the actual figures. From March 2020 every forecast fails because of Covid-19, which is why the models stop at 2019.

## How to run

```bash
pip install -r requirements.txt
python forecast.py
```

This prints the tables and recreates everything in `results/`.

## Data

`data/thy_monthly_passengers.csv` has total passengers (domestic and international) per month from January 2013 to April 2020. The numbers were collected from the monthly traffic reports on the [Turkish Airlines Investor Relations](https://investor.turkishairlines.com/tr/mali-ve-operasyonel-veriler/trafik) site. The airline revises figures later, so each year is taken from the following year's report. The four 2020 months come from the 2020 report.

This is a student project and is not affiliated with Turkish Airlines.
