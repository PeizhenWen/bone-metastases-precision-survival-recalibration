#!/usr/bin/env Rscript
# Independent R cross-verification of Left-Truncated Survival, C-index, and Calibration Slope
# using R survival::coxph(Surv(ENTRY_M, TIME_M, DEATH) ~ ...) and survival::concordance()

suppressPackageStartupMessages({
  library(survival)
  library(jsonlite)
})

args <- commandArgs(trailingOnly = FALSE)
script_path <- gsub("~\\+~", " ", sub("--file=", "", args[grep("--file=", args)]))
script_dir <- dirname(script_path)
if (dir.exists(file.path(script_dir, "..", "results")) && !dir.exists(file.path(script_dir, "..", "03_results"))) {
  res_dir <- normalizePath(file.path(script_dir, "..", "results"))
  ver_dir <- res_dir
} else {
  article_dir <- normalizePath(file.path(script_dir, "..", ".."))
  res_dir <- file.path(article_dir, "_WORK", "03_results")
  ver_dir <- file.path(article_dir, "_WORK", "06_verification")
}

df <- read.csv(gzfile(file.path(res_dir, "msk_bone_analytic_cohort.csv.gz")), stringsAsFactors = FALSE)
cat(sprintf("Loaded N = %d patients (%d deaths) for independent R survival verification.\n", nrow(df), sum(df$DEATH)))

# 1. Exact R Left-Truncated Concordance Index (survival::concordance with Surv(ENTRY_M, TIME_M, DEATH))
# Note: in survival::concordance(), higher predictor -> higher survival unless reversed, so pass -OOF_LP
c1 <- concordance(Surv(ENTRY_M, TIME_M, DEATH) ~ I(-OOF_LP_M1), data = df)
c2 <- concordance(Surv(ENTRY_M, TIME_M, DEATH) ~ I(-OOF_LP_M2), data = df)
cs <- concordance(Surv(ENTRY_M, TIME_M, DEATH) ~ I(-OOF_LP_STS), data = df)

# 2. Exact R Left-Truncated Calibration Slope
fit_s1 <- coxph(Surv(ENTRY_M, TIME_M, DEATH) ~ OOF_LP_M1, data = df)
fit_s2 <- coxph(Surv(ENTRY_M, TIME_M, DEATH) ~ OOF_LP_M2, data = df)

# 3. Exact R Left-Truncated Kaplan-Meier by Cancer Type (3, 6, 12, 24 months)
sf <- survfit(Surv(ENTRY_M, TIME_M, DEATH) ~ CANCER_TYPE, data = df)
sf_sum <- summary(sf, times = c(3, 6, 12, 24))
km_df <- data.frame(
  strata = sub("^CANCER_TYPE=", "", as.character(sf_sum$strata)),
  time = sf_sum$time,
  surv = round(sf_sum$surv, 4),
  lower = round(sf_sum$lower, 4),
  upper = round(sf_sum$upper, 4),
  n_risk = sf_sum$n.risk
)

# 4. Exact R Left-Truncated Likelihood Ratio Test (Full 33-parameter 18-subtype Model 2 vs 14-parameter Model 1; df = 19)
fit_m1 <- coxph(Surv(ENTRY_M, TIME_M, DEATH) ~ factor(CANCER_TYPE) + BL_LIVER + BL_LUNG + BL_CNS + BL_OTHER_VISC + BL_MULTIREGION_BONE + DE_NOVO_BONE + SEX_MALE + factor(BL_ECOG_CAT), data = df)
fit_m2 <- coxph(Surv(ENTRY_M, TIME_M, DEATH) ~ factor(MOL_SUBTYPE) + BL_LIVER + BL_LUNG + BL_CNS + BL_OTHER_VISC + BL_MULTIREGION_BONE + DE_NOVO_BONE + SEX_MALE + factor(BL_ECOG_CAT) + NON_BRCA_PRAD_TP53 + MUT_ESR1 + MUT_PIK3CA + ALT_BRCA12 + TMB_HIGH + DEL_CDKN2A_ANY, data = df)
lrt_stat <- 2 * (fit_m2$loglik[2] - fit_m1$loglik[2])
lrt_df <- length(coef(fit_m2)) - length(coef(fit_m1))
stopifnot(length(coef(fit_m1)) == 14L, length(coef(fit_m2)) == 33L, lrt_df == 19L)
lrt_p <- pchisq(lrt_stat, df = lrt_df, lower.tail = FALSE)

out <- list(
  n = nrow(df),
  deaths = sum(df$DEATH),
  r_c_index_m1 = round(as.numeric(c1$concordance), 4),
  r_c_index_m1_se = round(sqrt(as.numeric(c1$var)), 4),
  r_c_index_m2 = round(as.numeric(c2$concordance), 4),
  r_c_index_m2_se = round(sqrt(as.numeric(c2$var)), 4),
  r_c_index_pbm_sts = round(as.numeric(cs$concordance), 4),
  r_cal_slope_m1 = round(as.numeric(coef(fit_s1)[1]), 4),
  r_cal_slope_m2 = round(as.numeric(coef(fit_s2)[1]), 4),
  lrt_chi2_m2_vs_m1 = round(as.numeric(lrt_stat), 2),
  lrt_df = as.integer(lrt_df),
  lrt_p = as.numeric(lrt_p),
  km_by_cancer = km_df
)

write_json(out, file.path(res_dir, "r_crosscheck_results.json"), pretty = TRUE, auto_unbox = TRUE)
cat(sprintf("R Cross-Check C-index: M1 = %.4f (SE %.4f) | M2 = %.4f (SE %.4f) | PBM-STS = %.4f | LRT chi2 = %.1f (df=%d, P=%.2e)\n",
            out$r_c_index_m1, out$r_c_index_m1_se, out$r_c_index_m2, out$r_c_index_m2_se, out$r_c_index_pbm_sts,
            out$lrt_chi2_m2_vs_m1, out$lrt_df, out$lrt_p))

# Save R session info lock
sink(file.path(ver_dir, "r_session_info.txt"))
print(sessionInfo())
sink()
