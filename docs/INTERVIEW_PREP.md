# CarScope: the hard questions, and honest answers

Numbers are from the Hyderabad snapshot of 2026-12-10 (2,237 listings after cleaning).
Regenerate them with `python -m carscope.pipeline` and `python -m carscope.ablation`.
If a number here and `models/metrics.json` ever disagree, the JSON is right.

Know every component well enough to rebuild it on a whiteboard. If you can't explain a
line of the code, expect that to be the line they ask about.

---

## 1. Problem and data

**"You predict asking prices, not sale prices. Isn't your target wrong?"**
Yes. That's the biggest limitation, and the project is built to measure it rather than
hide it. A daily scrape started on 2026-12-10. When a listing disappears, the car has
probably sold, so each car gets a time on market. The test: do cars the model calls
"Great deal" sell faster than "Fair price" cars of the same segment? I'll use
Kaplan–Meier curves and a Cox model, with still-listed cars censored. If they don't sell
faster, the "deal" signal is mostly model error or hidden condition, and that's a
finding too.

**"How do you know a disappeared listing was sold?"**
I don't, for certain. It could be withdrawn, or relisted under a new id. Two guards:
1. Each snapshot has a manifest of which brands were scraped completely. A brand whose
   requests failed that day is excluded, so it can't look like a mass sale.
2. `possible_relists()` pairs listings with identical spec and colour and odometers
   within 2%, so a relisted car isn't counted as sold plus a new arrival.

**"Selection bias?"**
- Only Cars24 stock, which is inspected and mostly mid-market; other dealers and private sales aren't covered.
- Only Hyderabad.
- Only cars listed on the scrape day.
- Cars that sell fast are under-represented in any single snapshot. That's another reason the time-on-market analysis uses daily snapshots.

**"Where did the data come from? Is scraping allowed?"**
- **Source:** the public JSON endpoint the Cars24 website itself calls, found in the browser's network tab.
- **Politeness:** one request per second, retries with backoff, about 120 requests a day.
- **Fields kept:** only public listing fields. The masked registration number is dropped, and no seller contact details are stored.
- **Use:** research and education, not resale of the data.
- *Before the interview:* read Cars24's terms of use and robots.txt yourself, so you can say what they allow.

**"What did cleaning remove?"**
4 of 2,241 rows: odometer readings over 400,000 km or over 60,000 km per year
(7 rule hits, some rows failed both). Nothing is dropped just for being expensive:
luxury cars are rare, not wrong.

**"Duplicates?"**
- No exact duplicates.
- 10 pairs (0.4% of rows) match on spec and colour with odometers within 2%. Some are probably the same car relisted, others popular new models.
- That's too few to inflate cross-validation, but the check is in the code and tested.

---

## 2. The model

**"Why log price?"**
Price errors scale with price: ₹50k is a big miss on a ₹3 L car and small on a ₹20 L
one. On a log scale, errors behave like percentages, depreciation becomes roughly
linear in age, and the model can't predict a negative price. It also makes the
explanation chart read in percentages.

**"Why a blend of ridge and LightGBM? Isn't LightGBM always better?"**
Not here. The original LightGBM did *worse* than a plain ridge baseline (12.6% vs
12.2% error). With 2,237 rows and a car model that explains about 83% of the price
variance, a regularised linear model is hard to beat.

What helped, measured on identical folds (`reports/ablation.md`):

| Change | Random-split error | Unseen-car-model error |
|---|---|---|
| Original ridge baseline | 12.2% | 22.8% |
| + listing feature count, seller type, seats, age², log km | 10.6% (ridge) | 20.6% |
| + variant words for ridge ("VXI PLUS 1.2 AMT" → VXI, PLUS, 1.2, AMT) | 10.0% | 19.9% |
| LightGBM with the same inputs | 10.1% | 18.8% |
| **50/50 blend (shipped)** | **9.5%** | **18.3%** |

The blend beat the baseline on 15/15 random folds and 5/5 unseen-model folds. It works
because the two models make different mistakes: ridge shares information through
variant words, while LightGBM captures non-linear depreciation. The 50/50 weight is
fixed rather than tuned on the test folds.

**"Did you try anything that failed?"**
Yes: hierarchical target encoding (brand → model → variant mean price, each level
shrunk toward its parent, computed out-of-fold). It helped slightly on random splits
but made unseen-car-model error *worse* (21.7% vs 18.8%). In training, every row has
an informative model-level encoding, so the trees rely on it. For an unseen model, the
encoding falls back to the brand mean, which is a much weaker signal than anything the
trees saw in training. That's a train/test mismatch, so I dropped it.

**"Why is unseen-car-model error so much higher (18% vs 9.5%)?"**
Because the car model is most of the price. Without having seen it, the model has to
work out a Creta's price from "Hyundai, SUV, diesel, 25 features". That test exists so
I don't overclaim: 9.5% applies to car models in the training data. Rare models get
wider ranges, as described below.

**"How do you prevent leakage?"**
- **Out-of-fold fair prices:** every fair price shown in the app comes from a model that never saw that car's price (5-fold).
- **Grouped CV:** GroupKFold by car model measures performance on models the training data hasn't seen.
- **Nested target encoding:** the rejected target encoding was itself computed out-of-fold inside each training fold.
- **Conformal calibration:** fitted on out-of-fold predictions, and its reported coverage is cross-fitted (each fold calibrated on the other folds only).
- **Calibration groups:** defined by the *predicted* price, never the actual one.

**"Why not tune hyperparameters harder?"**
The ablation showed inputs matter far more than settings. Gains from tuning would be
smaller than the fold-to-fold noise (about 0.4 pp sd), and tuning on the same folds
would make the reported error optimistic. The honest next step is nested CV.

---

## 3. Uncertainty: the P10–P90 range

**"What does your conformal calibration guarantee?"**
Split-conformal calibration guarantees *marginal* coverage: if new listings are
exchangeable with the calibration ones, about 80% of new prices fall inside their range.
- It doesn't guarantee coverage for any one car.
- It doesn't hold if the market shifts, because exchangeability breaks. That's why calibration is redone with every retrain.

**"Your raw ranges covered 65%. What did you change?"**
The LightGBM quantile models were overconfident (65% coverage instead of 80%). Then a
subtler problem: overall coverage was fine after a global fix, but lopsided.

| Predicted tier | Below P10 | Above P90 |
|---|---|---|
| Budget | 18% | 1% |
| Luxury | 0% | 25% |

The model pulls predictions toward the average, so the app labelled cheap cars "Great
deal" and expensive ones "Overpriced" far too often. That was a modelling artefact,
not market information.

The fix: Mondrian (group-wise) conformal calibration, with each side calibrated
separately. Groups are rare car models (4 or fewer listings) and otherwise the
predicted-price tier. Cross-fitted result: about 10% below and 10% above in every group.

**"Any group still off?"**
Luxury: 51 cars, 4% below and 6% above, so the ranges are too wide there. With so few
points, the finite-sample correction makes each fold's margin cautious. I'd rather
over-cover than mislabel, and the right fix is more data or merging Luxury into Premium.

---

## 4. Explanations

**"How do you explain a single car's fair price?"**
Exactly, not approximately. Ridge is linear, so its part is coefficient × (value −
training mean) per input. LightGBM's part is TreeSHAP. Both are summed per listing
field (age² is credited to age, log km to km driven, variant words to variant) and
blended with the same 50/50 weight. For every car, base + contributions = log fair
price; a unit test checks this.

**"Are those effects causal?"**
No. They describe what the *model* uses, relative to an average listing. Correlated
inputs (age and km driven, model and brand) share credit in ways that depend on the
model, so "age adds +49%" means "in this model, being new accounts for that much",
not "ageing this car by a year costs X". Explanations are for transparency, not
intervention.

---

## 5. The recommender

**"How is the value score built? Aren't the weights arbitrary?"**
Partly, and that's deliberate.
- **Deal:** 50% weight. It's linear in the discount to P50: 20% below gets full marks, 20% above gets zero.
- **Peer comparison:** 50% weight, split between mileage, age and owners. Each is a percentile among cars matching the same filters.
- **Weights:** they reflect preferences, not facts, so the user can change them.
- **Testing:** unit tests check the ranking responds correctly. Testing caught a real bug: the peer percentile was inverted, which ranked older, higher-mileage cars higher.

**"Could a seller game it?"**
- Listing just below the range earns a "Great deal" label. The model can't see condition, accidents or service history, so a big discount can also mean a hidden problem; the app says so.
- The time-on-market test is the check: if "deals" don't sell faster, the market disagrees with the model.

---

## 6. Engineering

- **Tests:** 20 tests (parsing, cleaning, ranking, calibration, exact explanations, unseen categories, scraper failure handling), run on every push by GitHub Actions.
- **Reproducibility:** `pipeline` rebuilds everything from raw snapshots, and `ablation` regenerates every comparison.
- **Robust daily scrape:**
  - per-brand completeness manifest
  - refuses to save an empty snapshot
  - non-zero exit codes visible in Task Scheduler
- **Found and fixed during review:**
  - inverted ranking
  - pandas deprecation that would crash on unseen car models
  - wrong deal-label rates by tier

---

## 7. Likely curveballs

**"What's the weakest part of the project?"**
Deal labels are still validated only against other asking prices. Until the
time-on-market analysis is done, "Great deal" means "cheap relative to similar
listings", not "good purchase".

**"What would you do with 10× the data?"**
- Add more cities, with city as a feature and calibration groups per city.
- Validate on time: train on earlier weeks, test on later ones, since random splits flatter a drifting market.
- Model the variant ladder per car model.
- Estimate a survival model of sale speed and recommend on expected time to sell, not just the discount.

**"Why would anyone use this instead of Cars24's own price?"**
Cars24 sets those prices. An independent fair-price range, with its uncertainty and
the reasons behind it, shows which of their listings are priced below their own peers.
