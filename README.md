# A/B Test: Email Campaign

[![tests](https://github.com/nopal-fz/AB-Test-Email-Campaign/actions/workflows/tests.yml/badge.svg)](https://github.com/nopal-fz/AB-Test-Email-Campaign/actions/workflows/tests.yml)
[![analysis](https://github.com/nopal-fz/AB-Test-Email-Campaign/actions/workflows/analysis.yml/badge.svg)](https://github.com/nopal-fz/AB-Test-Email-Campaign/actions/workflows/analysis.yml)

A retailer e-mailed 64,000 recent customers in a randomized test: one third got a campaign featuring men's merchandise, one third a campaign featuring women's merchandise, one third nothing. Visits, purchases and spend were tracked for the next two weeks ([Kevin Hillstrom's MineThatData challenge](https://blog.minethatdata.com/2008/03/minethatdata-e-mail-analytics-and-data.html), real data, checksum-verified on every run).

**Business question:** which e-mail should be sent, to whom, and does it pay after the cost of sending?

## Recommendation

**Send the men's e-mail to everyone.** It earns an estimated $0.26 of profit per customer over sending nothing (95% CI $0.14 to $0.37), about $16,500 per campaign at this list size, under the stated economics (40% gross margin, $0.05 per e-mail). The women's e-mail earns half as much. Targeting with an uplift model does not beat the simple rule here.

Full report with every table: [`reports/report.md`](reports/report.md).

## Findings

**1. The experiment is valid.** Arm sizes match the designed 1/3 split (sample ratio mismatch test p = 0.90) and every pre-treatment covariate is balanced (largest standardized mean difference 0.014).

**2. Both e-mails work; the men's e-mail works better.** All six tests stay significant after Holm correction.

| vs no e-mail | Visit rate | Conversion rate | Spend per customer |
| --- | --- | --- | --- |
| No e-mail (baseline) | 10.6% | 0.57% | $0.65 |
| Men's e-mail | +7.7 pts (95% CI 7.0 to 8.3) | +0.68 pts | +$0.77 ($0.49 to $1.06) |
| Women's e-mail | +4.5 pts (3.9 to 5.2) | +0.31 pts | +$0.42 ($0.17 to $0.68) |

99.1% of customers spent nothing, so the spend CIs were also checked with a bootstrap; they agree with Welch's t-test to within $0.02.

![Effects](reports/figures/effects.png)

**3. CUPED did not help, and the report says why.** Pre-period spend (`history`) correlates only 0.02 with two-week spend, so CUPED removes 0.04% of the variance; regression on all covariates narrows the CI by 0.1%. Variance reduction needs a covariate that predicts the outcome, and a year of past spend does not predict a mostly-zero two-week window.

**4. The women's e-mail barely reaches men's-only buyers.** Among customers who bought only men's merchandise last year, the women's e-mail lifts visits by 1.1 points versus 6.9 for the men's e-mail (interaction p < 0.0001). Among women's-only buyers the two e-mails are equal (+7.4 vs +7.1 points). So the men's e-mail is never meaningfully worse, and much better for men's buyers.

**5. An uplift model is not worth it here.** A cross-fitted T-learner (one gradient-boosting model per arm) chose an e-mail per customer and was valued by inverse propensity weighting on the randomized data:

| Policy | Profit gain per customer vs no e-mail (95% CI) |
| --- | --- |
| Men's e-mail if bought men's, else women's | $0.262 ($0.147 to $0.369) |
| Men's e-mail to everyone | $0.258 ($0.142 to $0.368) |
| Uplift model | $0.222 ($0.113 to $0.332) |
| Women's e-mail to everyone | $0.121 ($0.018 to $0.218) |

The rule and "men's to everyone" are practically identical, so the simpler one wins: one creative, no targeting logic. The model's ranking for the men's e-mail is no better than random (its uplift curve sits on or below the diagonal in the report), because predicting a spend that is zero for 99% of people mostly fits noise.

![Policies](reports/figures/policies.png)

**6. The decision holds unless e-mails are expensive and margins thin.** Across nine combinations of margin (25/40/55%) and cost per e-mail ($0.01/0.05/0.25), a men's-e-mail policy is best in eight; at 25% margin and $0.25 per e-mail, sending nothing is best.

## How it works

| Step | Where |
| --- | --- |
| Download + SHA-256 check of the original file | [`data.py`](src/abtest/data.py) |
| Arm and segment summaries in DuckDB SQL | [`sql/`](sql) |
| SRM test, covariate balance, MDE, Welch, bootstrap, Holm, CUPED, Lin regression adjustment | [`stats.py`](src/abtest/stats.py) |
| Effects in pre-defined segments with interaction tests | [`hte.py`](src/abtest/hte.py) |
| Cross-fitted T-learner, uplift curve, IPW policy value | [`uplift.py`](src/abtest/uplift.py) |
| Orchestration and report | [`run.py`](src/abtest/run.py), [`report.py`](src/abtest/report.py) |
| Tests: statistics against known answers, full pipeline on a synthetic fixture with planted effects | [`tests/`](tests) |
| CI: `tests` on every push; `analysis` downloads the real data, runs everything and commits `reports/` | [`.github/workflows`](.github/workflows) |

Segments, margin, cost and every other choice are fixed in [`config.yaml`](config.yaml) before the run.

## Limitations

- **Short window.** Outcomes cover two weeks; long-term effects such as unsubscribes or e-mail fatigue are not observed, which is why the cost per e-mail includes an allowance for them.
- **Assumed economics.** The data has no margin or cost; both are assumptions, with a sensitivity table.
- **Many segment tests.** 14 segment-by-arm tests per metric are reported; only effects with very small interaction p-values (like finding 4) should be acted on without a follow-up test.
- **2008 data.** E-mail response rates today differ; the methods carry over, the numbers do not.

## Run it

```bash
pip install -r requirements.txt && pip install -e .
pytest -q
python -m abtest.data --out data/hillstrom.csv     # downloads and verifies the original file
python -m abtest.run --data data/hillstrom.csv      # writes reports/
```
