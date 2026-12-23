/**
 * Benchmark 12: Statistics
 * Deepbox vs SciPy / NumPy
 */

import { tensor } from "deepbox/ndarray";
import {
  anderson,
  bartlett,
  benjaminiHochberg,
  bonferroni,
  bootstrap,
  chi2_contingency,
  chisquare,
  corrcoef,
  cov,
  f_oneway,
  fisher_exact,
  fligner,
  friedmanchisquare,
  gaussian_kde,
  geometricMean,
  harmonicMean,
  holm,
  kendalltau,
  kruskal,
  ks_2samp,
  kstest,
  kurtosis,
  levene,
  mannwhitneyu,
  mean,
  meanConfidenceInterval,
  meanConfidenceIntervalZ,
  median,
  median_test,
  mode,
  moment,
  normaltest,
  pearsonr,
  percentile,
  quantile,
  runs_test,
  sem,
  shapiro,
  sidak,
  skewness,
  spearmanr,
  std,
  trimMean,
  tTestPower,
  ttest_1samp,
  ttest_ind,
  ttest_rel,
  variance,
  wilcoxon,
  zscore,
} from "deepbox/stats";
import { createSuite, footer, header, run } from "../utils";

const suite = createSuite("stats");
header("Benchmark 12: Statistics");

// ── Data ────────────────────────────────────────────────

function seededRng(seed: number) {
  let s = seed >>> 0;
  return () => {
    s = (s * 1664525 + 1013904223) >>> 0;
    return s / 2 ** 32;
  };
}

function makeArray(n: number, seed: number): number[] {
  const rand = seededRng(seed);
  return Array.from({ length: n }, () => rand() * 20 - 10);
}

function makePositiveArray(n: number, seed: number): number[] {
  const rand = seededRng(seed);
  return Array.from({ length: n }, () => rand() * 10 + 0.1);
}

/** Samples are float64 on both sides. */
const f64 = { dtype: "float64" } as const;
const a500 = tensor(makeArray(500, 42), f64);
const b500 = tensor(makeArray(500, 99), f64);
const a1k = tensor(makeArray(1000, 42), f64);
const b1k = tensor(makeArray(1000, 99), f64);
const a5k = tensor(makeArray(5000, 42), f64);
const b5k = tensor(makeArray(5000, 99), f64);
const a10k = tensor(makeArray(10000, 42), f64);
const pos500 = tensor(makePositiveArray(500, 42), f64);
const pos1k = tensor(makePositiveArray(1000, 42), f64);
const pvalues = [0.01, 0.04, 0.03, 0.005, 0.02, 0.15, 0.2, 0.001];
const observed = [
  [10, 20, 30],
  [6, 9, 17],
] as const;
const table2x2 = [
  [1, 9],
  [11, 3],
] as const;

// ── Descriptive Statistics ──────────────────────────────

run(suite, "mean", "500", () => mean(a500));
run(suite, "mean", "1K", () => mean(a1k));
run(suite, "mean", "10K", () => mean(a10k));
run(suite, "median", "500", () => median(a500));
run(suite, "median", "1K", () => median(a1k));
run(suite, "median", "10K", () => median(a10k));
run(suite, "mode", "500", () => mode(a500));
run(suite, "mode", "1K", () => mode(a1k));
run(suite, "std", "500", () => std(a500));
run(suite, "std", "1K", () => std(a1k));
run(suite, "std", "10K", () => std(a10k));
run(suite, "variance", "500", () => variance(a500));
run(suite, "variance", "1K", () => variance(a1k));
run(suite, "skewness", "500", () => skewness(a500));
run(suite, "skewness", "1K", () => skewness(a1k));
run(suite, "kurtosis", "500", () => kurtosis(a500));
run(suite, "kurtosis", "1K", () => kurtosis(a1k));
run(suite, "quantile (0.25)", "1K", () => quantile(a1k, 0.25));
run(suite, "quantile (0.75)", "1K", () => quantile(a1k, 0.75));
run(suite, "percentile (90)", "1K", () => percentile(a1k, 90));
run(suite, "geometricMean", "500", () => geometricMean(pos500));
run(suite, "geometricMean", "1K", () => geometricMean(pos1k));
run(suite, "harmonicMean", "500", () => harmonicMean(pos500));
run(suite, "harmonicMean", "1K", () => harmonicMean(pos1k));
run(suite, "trimMean (10%)", "1K", () => trimMean(a1k, 0.1));
run(suite, "moment (3rd)", "1K", () => moment(a1k, 3));

// ── Correlation ─────────────────────────────────────────

run(suite, "pearsonr", "500", () => pearsonr(a500, b500));
run(suite, "pearsonr", "1K", () => pearsonr(a1k, b1k));
run(suite, "pearsonr", "5K", () => pearsonr(a5k, b5k));
run(suite, "spearmanr", "500", () => spearmanr(a500, b500));
run(suite, "spearmanr", "1K", () => spearmanr(a1k, b1k));
run(suite, "kendalltau", "500", () => kendalltau(a500, b500));
run(suite, "corrcoef", "500", () => corrcoef(a500, b500));
run(suite, "corrcoef", "1K", () => corrcoef(a1k, b1k));
run(suite, "cov", "500", () => cov(a500, b500));
run(suite, "cov", "1K", () => cov(a1k, b1k));

// ── Hypothesis Tests ────────────────────────────────────

run(suite, "ttest_1samp", "500", () => ttest_1samp(a500, 0));
run(suite, "ttest_1samp", "1K", () => ttest_1samp(a1k, 0));
run(suite, "ttest_ind", "500", () => ttest_ind(a500, b500));
run(suite, "ttest_ind", "1K", () => ttest_ind(a1k, b1k));
run(suite, "ttest_rel", "500", () => ttest_rel(a500, b500));
run(suite, "ttest_rel", "1K", () => ttest_rel(a1k, b1k));

const g1 = tensor(makeArray(200, 1), f64);
const g2 = tensor(makeArray(200, 2), f64);
const g3 = tensor(makeArray(200, 3), f64);

run(suite, "f_oneway", "3×200", () => f_oneway(g1, g2, g3));
const chiObserved = tensor([16, 18, 16, 14, 12, 12, 9, 10, 11, 12], f64);
run(suite, "chisquare", "10 bins", () => chisquare(chiObserved));
run(suite, "shapiro", "500", () => shapiro(a500));
run(suite, "mannwhitneyu", "500", () => mannwhitneyu(a500, b500));
run(suite, "mannwhitneyu", "1K", () => mannwhitneyu(a1k, b1k));
run(suite, "kruskal", "3×200", () => kruskal(g1, g2, g3));
run(suite, "friedmanchisquare", "3×200", () => friedmanchisquare(g1, g2, g3));
run(suite, "anderson", "500", () => anderson(a500));
run(suite, "kstest", "500", () => kstest(a500, "norm"));
run(suite, "kstest", "1K", () => kstest(a1k, "norm"));
run(suite, "levene", "500", () => levene("median", a500, b500));
run(suite, "bartlett", "500", () => bartlett(a500, b500));
run(suite, "normaltest", "500", () => normaltest(a500));
run(suite, "normaltest", "1K", () => normaltest(a1k));
run(suite, "wilcoxon", "500", () => wilcoxon(a500));

// ── Advanced v1.0.0 Statistics ──────────────────────────

run(suite, "zscore", "1K", () => zscore(a1k));
run(suite, "sem", "1K", () => sem(a1k));
const bootstrapSample = makeArray(500, 42);
run(suite, "bootstrap(mean,500)", "500", () =>
  bootstrap(
    bootstrapSample,
    (sample) => sample.reduce((sum, value) => sum + value, 0) / sample.length,
    { nResamples: 500, seed: 42 }
  )
);
const kde = gaussian_kde(makePositiveArray(500, 42));
const kdeGrid = makePositiveArray(1000, 7);
run(suite, "gaussian_kde.evaluate", "1K grid", () => kde.evaluate(kdeGrid));
run(suite, "bonferroni", "8 pvals", () => bonferroni(pvalues));
run(suite, "holm", "8 pvals", () => holm(pvalues));
run(suite, "benjaminiHochberg", "8 pvals", () => benjaminiHochberg(pvalues));
run(suite, "sidak", "8 pvals", () => sidak(pvalues));
run(suite, "chi2_contingency", "2x3", () => chi2_contingency(observed));
run(suite, "fisher_exact", "2x2", () => fisher_exact(table2x2));
run(suite, "fligner", "3x200", () => fligner([g1, g2, g3]));
run(suite, "ks_2samp", "1K", () => ks_2samp(a1k, b1k));
run(suite, "median_test", "3x200", () => median_test(g1, g2, g3));
run(suite, "meanConfidenceInterval", "500", () => meanConfidenceInterval(makeArray(500, 42)), {
  comparable: false,
  tags: ["deepbox-only"],
});
run(
  suite,
  "meanConfidenceIntervalZ",
  "500",
  () => meanConfidenceIntervalZ(makeArray(500, 42), 2.0),
  { comparable: false, tags: ["deepbox-only"] }
);
run(
  suite,
  "tTestPower",
  "solve power",
  () => tTestPower({ effectSize: 0.5, nObs: 64, alpha: 0.05 }),
  { comparable: false, tags: ["deepbox-only"] }
);
run(suite, "runs_test", "1K", () => runs_test(a1k), { comparable: false, tags: ["deepbox-only"] });

// ── Extended coverage (v1.1 benchmark expansion) ────────
const a100 = tensor(makeArray(100, 42), f64);
const pos100 = tensor(makePositiveArray(100, 42), f64);
const pos5k = tensor(makePositiveArray(5000, 42), f64);
const descSizes: [string, typeof a100][] = [
  ["100", a100],
  ["5K", a5k],
];
const posSizes: [string, typeof pos100][] = [
  ["100", pos100],
  ["5K", pos5k],
];
for (const [sz, d] of descSizes) {
  run(suite, "mean", sz, () => mean(d));
  run(suite, "median", sz, () => median(d));
  run(suite, "std", sz, () => std(d));
  run(suite, "variance", sz, () => variance(d));
  run(suite, "skewness", sz, () => skewness(d));
  run(suite, "kurtosis", sz, () => kurtosis(d));
  run(suite, "mode", sz, () => mode(d));
  run(suite, "zscore", sz, () => zscore(d));
  run(suite, "sem", sz, () => sem(d));
}
for (const [sz, d] of posSizes) {
  run(suite, "geometricMean", sz, () => geometricMean(d));
  run(suite, "harmonicMean", sz, () => harmonicMean(d));
}
for (const [sz, d] of [
  ["500", a500],
  ["5K", a5k],
] as [string, typeof a100][]) {
  run(suite, "quantile (0.25)", sz, () => quantile(d, 0.25));
  run(suite, "quantile (0.75)", sz, () => quantile(d, 0.75));
  run(suite, "percentile (90)", sz, () => percentile(d, 90));
}

footer(suite, "deepbox-stats.json");
