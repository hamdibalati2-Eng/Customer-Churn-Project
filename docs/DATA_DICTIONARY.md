# Data dictionary

[UCI Iranian Churn](https://doi.org/10.24432/C5JW3Z) uses the first nine months of activity to predict customer status at the end of month 12. Python simplifies repeated spaces in memory. The source headers Call  Failure, Subscription  Length and Charge  Amount contain double spaces.

| Column | Meaning |
|---|---|
| Call Failure | Number of failed calls |
| Complains | 0 for no complaint, 1 for a complaint |
| Subscription Length | Months subscribed |
| Charge Amount | Ordered charge level from 0 to 10 |
| Seconds of Use | Total usage in seconds |
| Frequency of use | Number of calls |
| Frequency of SMS | Number of text messages |
| Distinct Called Numbers | Number of different phone numbers called |
| Age Group | Age category from 1 to 5 |
| Tariff Plan | 1 for prepaid, 2 for contract |
| Status | 1 for active, 2 for inactive |
| Age | Recorded age value, limited to 15, 25, 30, 45 and 55 |
| Customer Value | Calculated value supplied by the provider |
| Churn | Target, 0 for staying and 1 for leaving |

Customer Value is float64. All other columns are int64. Numeric category codes do not necessarily represent distances. Use the provider's recorded values for Status and Customer Value.
