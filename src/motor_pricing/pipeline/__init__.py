"""The pipeline steps, run in order (see the Makefile):

1. step1_download  the two OpenML tables
2. step2_prepare   cleaning, capping, groups and the train / valid / test split
3. step3_train     GLMs and gradient boosting: frequency, severity, pure premium
4. step4_evaluate  deviance, Gini, Lorenz curves, lift and double-lift charts
5. step5_explain   GLM relativities against the GBM's partial dependence and SHAP values
6. step6_tariff    impact of the new tariff on premiums, by customer segment
7. step7_report    the numbers of the results report, then report/report.pdf
"""
