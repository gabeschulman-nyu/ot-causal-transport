# Accuracy designs

RMSE over repetitions and evaluations for the summaries (earnings in $1,000s); mean TV. rel. = (TV - floor) / (no-change TV - floor).

## rows (sampling floors: tv_joint 0.0168, tv_cells 0.0481)

| method | share_working | mean_hours | share_40_hours | share_50_weeks | mean_earnings | median_earnings_workers | share_uninsured | share_medicaid | tv_joint | tv_cells | tv_joint rel. | tv_cells rel. |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| no change | 0.0051 | 0.3589 | 0.0038 | 0.0138 | 1.2542 | 1.2325 | 0.0867 | 0.0592 | 0.0952 | 0.1370 | 1.0000 | 1.0000 |
| OT map within cells | 0.0110 | 0.2168 | 0.0099 | 0.0052 | 0.5991 | 0.6253 | 0.0034 | 0.0050 | 0.0436 | 0.1066 | 0.3418 | 0.6573 |
| OT map given covariates | 0.0190 | 0.3330 | 0.0159 | 0.0047 | 0.7392 | 0.7005 | 0.0030 | 0.0067 | 0.0512 | 0.1118 | 0.4382 | 0.7167 |
| flow | 0.0047 | 0.2461 | 0.0066 | 0.0052 | 0.4446 | 0.4494 | 0.0040 | 0.0048 | 0.0410 | 0.1002 | 0.3087 | 0.5855 |

## states (sampling floors: tv_joint 0.0184, tv_cells 0.0528)

| method | share_working | mean_hours | share_40_hours | share_50_weeks | mean_earnings | median_earnings_workers | share_uninsured | share_medicaid | tv_joint | tv_cells | tv_joint rel. | tv_cells rel. |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| no change | 0.0081 | 0.4533 | 0.0064 | 0.0141 | 1.3924 | 1.3731 | 0.0814 | 0.0546 | 0.0948 | 0.1442 | 1.0000 | 1.0000 |
| OT map within cells | 0.0122 | 0.3911 | 0.0094 | 0.0098 | 0.7472 | 0.8499 | 0.0109 | 0.0090 | 0.0515 | 0.1218 | 0.4336 | 0.7556 |
| OT map given covariates | 0.0175 | 0.4549 | 0.0160 | 0.0090 | 0.8928 | 1.0961 | 0.0099 | 0.0112 | 0.0588 | 0.1272 | 0.5287 | 0.8142 |
| flow | 0.0082 | 0.4232 | 0.0087 | 0.0089 | 0.5976 | 0.5644 | 0.0099 | 0.0081 | 0.0488 | 0.1123 | 0.3978 | 0.6514 |

## cells (sampling floors: tv_joint 0.0140, tv_cells 0.0228)

| method | share_working | mean_hours | share_40_hours | share_50_weeks | mean_earnings | median_earnings_workers | share_uninsured | share_medicaid | tv_joint | tv_cells | tv_joint rel. | tv_cells rel. |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| no change | 0.0049 | 0.4074 | 0.0038 | 0.0138 | 1.5668 | 1.6365 | 0.0830 | 0.0575 | 0.0916 | 0.1029 | 1.0000 | 1.0000 |
| OT map within cells | 0.0220 | 0.6640 | 0.0172 | 0.0132 | 1.3244 | 1.9966 | 0.0164 | 0.0121 | 0.0624 | 0.0855 | 0.6230 | 0.7835 |
| OT map given covariates | 0.0383 | 1.0984 | 0.0298 | 0.0227 | 1.5901 | 2.6019 | 0.0204 | 0.0102 | 0.0823 | 0.1072 | 0.8794 | 1.0542 |
| flow | 0.0051 | 0.3351 | 0.0076 | 0.0066 | 0.4669 | 0.8124 | 0.0059 | 0.0074 | 0.0416 | 0.0566 | 0.3558 | 0.4216 |

## placebo (sampling floors: tv_joint 0.0112, tv_cells 0.0330)

| method | share_working | mean_hours | share_40_hours | share_50_weeks | mean_earnings | median_earnings_workers | share_uninsured | share_medicaid | tv_joint | tv_cells | tv_joint rel. | tv_cells rel. |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| no change | 0.0044 | 0.3109 | 0.0031 | 0.0112 | 1.1169 | 1.4600 | 0.0639 | 0.0141 | 0.0686 | 0.0964 | 1.0000 | 1.0000 |
| OT map within cells | 0.0132 | 0.2853 | 0.0089 | 0.0064 | 0.6711 | 0.8320 | 0.0101 | 0.0108 | 0.0465 | 0.1026 | 0.6140 | 1.0991 |
| OT map given covariates | 0.0212 | 0.4755 | 0.0150 | 0.0072 | 0.7334 | 1.0444 | 0.0107 | 0.0129 | 0.0550 | 0.1114 | 0.7632 | 1.2372 |
| flow | 0.0048 | 0.2647 | 0.0090 | 0.0045 | 0.4289 | 0.4645 | 0.0085 | 0.0098 | 0.0380 | 0.0775 | 0.4667 | 0.7019 |

## pre (sampling floors: tv_joint 0.0079, tv_cells 0.0233)

| method | share_working | mean_hours | share_40_hours | share_50_weeks | mean_earnings | median_earnings_workers | share_uninsured | share_medicaid | tv_joint | tv_cells | tv_joint rel. | tv_cells rel. |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| no change | 0.0042 | 0.1950 | 0.0020 | 0.0093 | 1.1001 | 0.8163 | 0.0053 | 0.0106 | 0.0352 | 0.0739 | 1.0000 | 1.0000 |
| OT map within cells | 0.0112 | 0.2906 | 0.0107 | 0.0089 | 0.7757 | 1.3384 | 0.0206 | 0.0201 | 0.0633 | 0.1080 | 2.0307 | 1.6734 |
| OT map given covariates | 0.0190 | 0.6816 | 0.0160 | 0.0123 | 0.8661 | 1.9438 | 0.0291 | 0.0320 | 0.0801 | 0.1219 | 2.6446 | 1.9477 |
| flow | 0.0053 | 0.2425 | 0.0066 | 0.0064 | 0.3330 | 0.5460 | 0.0147 | 0.0144 | 0.0420 | 0.0771 | 1.2490 | 1.0621 |

# Effects, 2013 to 2015

Estimate on the actual states (bootstrap sd over 19 state resamples).

## ATT

| method | share_medicaid | share_uninsured | share_working | mean_hours | mean_earnings | share_40_hours |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| difference in differences | +0.0710 (0.0110) | -0.0402 (0.0138) | -0.0004 (0.0024) | +0.0161 (0.1151) | +0.3071 (0.2423) | +0.0004 (0.0042) |
| OT map within cells | +0.0979 (0.0085) | -0.0677 (0.0085) | -0.0094 (0.0038) | -0.3798 (0.1635) | +1.4274 (0.2702) | -0.0126 (0.0061) |
| OT map given covariates | +0.1154 (0.0122) | -0.0704 (0.0082) | -0.0261 (0.0074) | -1.1327 (0.3593) | +1.2885 (0.2375) | -0.0207 (0.0062) |
| flow | +0.0907 (0.0093) | -0.0619 (0.0089) | -0.0023 (0.0029) | -0.3463 (0.1719) | -0.3546 (0.3294) | -0.0123 (0.0041) |

## ATC

| method | share_medicaid | share_uninsured | share_working | mean_hours | mean_earnings | share_40_hours |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| difference in differences | +0.0710 (0.0110) | -0.0402 (0.0138) | -0.0004 (0.0024) | +0.0161 (0.1151) | +0.3071 (0.2423) | +0.0004 (0.0042) |
| OT map within cells | +0.0919 (0.0071) | -0.0768 (0.0081) | +0.0115 (0.0050) | -0.1728 (0.2343) | +0.2664 (0.3167) | +0.0033 (0.0033) |
| OT map given covariates | +0.0953 (0.0069) | -0.0795 (0.0070) | +0.0177 (0.0063) | -0.1694 (0.3075) | +0.4061 (0.3157) | +0.0104 (0.0035) |
| flow | +0.0951 (0.0073) | -0.0753 (0.0079) | -0.0038 (0.0041) | -0.0191 (0.2646) | +0.3237 (0.4040) | +0.0013 (0.0042) |
