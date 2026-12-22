# Explaining a loan decision

**Question:** Which factors push one synthetic applicant towards rejection?

## Result

![result](figure.png)

| factor | value | log_odds |
|---|---|---|
| income | 19.1905 | -1.3443 |
| debt_ratio | 0.4576 | -0.9159 |
| enquiries | 2.0 | -0.235 |
| credit_age_years | 8.8428 | 0.1819 |
| missed_payments | 0.0 | 0.5853 |

Income and debt ratio pull this applicant down most; having no missed payments helps.

## Run it

```bash
pip install -r requirements.txt
python -m unittest -v
python experiment.py
```

`notebook.ipynb` is the same thing as a self-contained Kaggle notebook. No downloads needed.

## Keep in mind

Synthetic data with rules I chose. It shows the method and says nothing about real lending.

This is a small teaching study. The numbers describe this setup only, and an explanation of a
model is not evidence that a feature causes anything.
