# Company A Telecom Dataset: Data Dictionary (cleaned)

**Source:** GCI World 2026 Winter, "Company A Dataset Overview" (anonymous telecom provider; the client shared limited detail due to data-protection rules, so some columns stay unclear).

## At a glance

| Item | Detail |
| --- | --- |
| Files | `Client.csv` (customer info) and `Record.csv` (usage history) |
| Size | ~100,000 customers, ~100 columns after merging |
| Join key | `Customer_ID` (one row per customer in each file) |
| Target | `churn` |
| Naming convention | `_Mean` = average monthly value over the recent observation window; `avg3…`/`avg6…` = average over the previous 3 / 6 months; `tot…`/`adj…`/`avg…` = lifetime totals or averages; `vce` = voice, `dat` = data, `mou` = minutes of use |

## 1. Identifier and target

| Column | Meaning |
| --- | --- |
| `Customer_ID` | Unique customer key (no description given; no predictive value, drop before modelling) |
| `churn` | **Target.** 1 = customer churned 31–60 days after the observation date, 0 = stayed |

## 2. Revenue and billing

| Column | Meaning |
| --- | --- |
| `rev_Mean` | Mean monthly revenue (charge amount); used to define "high-value" |
| `totmrc_Mean` | Mean total monthly recurring charge |
| `ovrrev_Mean` | Mean overage revenue |
| `vceovr_Mean` | Mean revenue of voice overage |
| `datovr_Mean` | Mean revenue of data overage |
| `change_rev` | % change in monthly revenue vs previous three-month average |
| `avg3rev` / `avg6rev` | Average monthly revenue, previous 3 / 6 months |
| `avgrev` | Average monthly revenue over the customer's life |
| `totrev` | Total revenue (lifetime) |
| `adjrev` | Billing-adjusted total revenue (lifetime) |

## 3. Usage volume (minutes)

| Column | Meaning |
| --- | --- |
| `mou_Mean` | Mean monthly minutes of use |
| `ovrmou_Mean` | Mean overage minutes |
| `change_mou` | % change in monthly minutes vs previous three-month average |
| `avg3mou` / `avg6mou` | Average monthly minutes, previous 3 / 6 months |
| `avgmou` | Average monthly minutes over the customer's life |
| `totmou` / `adjmou` | Total / billing-adjusted total minutes (lifetime) |
| `mou_cvce_Mean` | Minutes of completed voice calls |
| `mou_cdat_Mean` | Minutes of completed data calls |
| `mou_rvce_Mean` | Minutes of received voice calls |
| `mouowylisv_Mean` | Minutes of outbound wireless-to-wireless voice calls |
| `mouiwylisv_Mean` | Minutes of inbound wireless-to-wireless voice calls |
| `mou_peav_Mean` / `mou_pead_Mean` | Minutes of peak voice / data calls |
| `mou_opkv_Mean` / `mou_opkd_Mean` | Minutes of off-peak voice / data calls |

## 4. Call counts and calling behaviour

| Column | Meaning |
| --- | --- |
| `plcd_vce_Mean` / `plcd_dat_Mean` | Attempted voice / data calls placed |
| `recv_vce_Mean` | Received voice calls |
| `recv_sms_Mean` | *No description provided (NaN in the source)* |
| `comp_vce_Mean` / `comp_dat_Mean` | Completed voice / data calls |
| `attempt_Mean` / `complete_Mean` | Attempted / completed calls (all types) |
| `peak_vce_Mean` / `peak_dat_Mean` | Peak-time voice (inbound+outbound) / data calls |
| `opk_vce_Mean` / `opk_dat_Mean` | Off-peak voice / data calls |
| `owylis_vce_Mean` | Outbound wireless-to-wireless voice calls |
| `iwylis_vce_Mean` | *No description provided (NaN in the source)* |
| `inonemin_Mean` | Inbound calls shorter than one minute |
| `threeway_Mean` | Three-way calls |
| `callfwdv_Mean` | Call-forwarding calls |
| `callwait_Mean` | Call-waiting calls |
| `da_Mean` | Directory-assistance calls |
| `roam_Mean` | Roaming calls |
| `avg3qty` / `avg6qty` | Average monthly number of calls, previous 3 / 6 months |
| `avgqty` | Average monthly number of calls (lifetime) |
| `totcalls` / `adjqty` | Total / billing-adjusted total number of calls (lifetime) |

## 5. Service quality (failed calls)

| Column | Meaning |
| --- | --- |
| `drop_vce_Mean` / `drop_dat_Mean` | Dropped voice / data calls |
| `blck_vce_Mean` / `blck_dat_Mean` | Blocked voice / data calls |
| `unan_vce_Mean` / `unan_dat_Mean` | Unanswered voice / data calls |
| `drop_blk_Mean` | Dropped or blocked calls (combined) |

## 6. Customer care contact

| Column | Meaning |
| --- | --- |
| `custcare_Mean` | Mean number of customer-care calls (**not** `care_Mean`) |
| `ccrndmou_Mean` | Rounded minutes spent in customer-care calls |
| `cc_mou_Mean` | Unrounded minutes spent in customer-care calls |

## 7. Account and plan

| Column | Meaning |
| --- | --- |
| `months` | Total months in service (tenure) |
| `uniqsubs` | Unique subscribers in the household |
| `actvsubs` | Active subscribers in the household |
| `new_cell` | New cell-phone user |
| `crclscod` | Credit class code |
| `asl_flag` | Account spending limit |
| `creditcd` | Credit-card indicator |

## 8. Handset and equipment

| Column | Meaning |
| --- | --- |
| `eqpdays` | Age of current equipment in days |
| `refurb_new` | Handset refurbished or new |
| `hnd_price` | Current handset price |
| `hnd_webcap` | Handset web capability |
| `dualband` | Dual-band handset |
| `phones` | Number of handsets issued |
| `models` | Number of models issued |

## 9. Household and demographics (third-party enrichment; handle with care)

| Column | Meaning |
| --- | --- |
| `prizm_social_one` | Social-group letter |
| `area` | Geographic area |
| `ownrent` | Home owner / renter |
| `lor` | Length of residence |
| `dwlltype` / `dwllsize` | Dwelling type / size |
| `marital` | Marital status |
| `adults` | Number of adults in household |
| `kid0_2`, `kid3_5`, `kid6_10`, `kid11_15`, `kid16_17` | Child present in that age band |
| `infobase` | InfoBase data-match indicator |
| `income` | Estimated income |
| `numbcars` | Known number of vehicles |
| `truck`, `rv` | Truck / RV owner indicators |
| `HHstatin` | Premier household status indicator |
| `forgntvl` | Foreign-travel indicator |
| `ethnic` | Ethnicity roll-up code |

## Notes for modelling

1. **Wrong names to avoid:** the columns `care_Mean` and `drop_Mean` do **not** exist. Use `custcare_Mean` and `drop_vce_Mean` / `drop_dat_Mean` / `drop_blk_Mean`.
2. **Two undocumented columns:** `recv_sms_Mean`, `iwylis_vce_Mean` (and the source gives no description for `Customer_ID`).
3. **Near-duplicates:** many columns measure the same thing at different windows (`mou_Mean`, `avg3mou`, `avg6mou`, `avgmou`). Expect strong correlation; consider feature selection.
4. **Sensitive attributes:** `ethnic`, `marital`, `income`, `kid*` can create fairness problems if used to decide who gets an offer. Review before deployment.
5. **Target timing:** features describe behaviour *before* the observation date; `churn` is what happens in the 31–60 days *after*. This is what makes it a prediction task.
6. **Class balance:** about 50/50 churn in this data, far from typical real telecom churn, so the data was probably sampled.
