# The 2020 notebook

*Kept unchanged as the starting point of this project. It was written for a 2020 course on big-data analytics, on a sample of real Venmo payments that can't be published; the data and the two course dictionaries it reads are not in this repository, so it can't be run. The aggregates it printed are the calibration targets of the rebuild's synthetic data generator.*

## What the rebuild fixes

A review in 2026 found these problems. The rebuild's [analysis plan](../docs/analysis_plan.md) says how each is handled.

**It can't run from top to bottom**
- 14 Spark functions (`udf`, `col`, `lower`, `desc`, `explode`, …) are used without being imported. One of them, `max` in cell 179, silently falls back to Python's built-in.
- `friends_with_count_month` (cell 141) is never defined, and cell 147 joins on a `user1` column that doesn't exist.
- Six intermediate parquet files are read, but the cells that wrote them are commented out or absent: the notebook is several sessions stitched together.
- It needs Spark 2.3, Python 3.7, Scala 2.11 packages and an `emoji` API removed in 2022.

**Problems that change the results**
1. **Frequency is cumulated twice.** The transaction count is already a running count (cell 178), and cell 183 sums it again over months before dividing by days. At month 0 it divides by zero, and the gap is filled with 1.
2. **The target includes the past.** The target is all transactions in months 0–12, and the features at month *t* already contain the transactions so far, so the error falls partly because the features turn into the answer. There is no baseline to judge the errors against.
3. **Models are compared on different users.** Each feature set is inner-joined differently, so the same random split gives different test sets.
4. **The clustering coefficient is mismatched.** Whole-lifetime triangles are divided by one month's friend count (cell 120 overwrote the table first). The monthly versions use user-month nodes, which mix different users' lifetime clocks, and the "cumulative" one never accumulates.
5. **PageRank uses the future.** It is computed on the whole timeline.
6. **Late joiners look like churners.** Users who joined less than a year before the data ends can't be followed for a full year but are included.
7. **Month 0 is a single day,** because months are `ceil(days / 30)`.
8. **Smaller issues:**
   - "Friends of friends" includes direct friends.
   - `size(null)` gives −1: it is fixed for friends of friends but not for friends.
   - The dictionary collisions are silently resolved by whichever entry comes last.
   - A "Tavel" column sits beside "Travel".
   - Spending shares sum to 1 and are fit with an intercept, so their coefficients can't be read.
   - The bar labels in cell 65 are typed by hand in an assumed order, one with a typo.
