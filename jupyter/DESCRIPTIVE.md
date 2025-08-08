

## Column Analysis

| COLUMN              | DTYPE   | UNIQUE N | TAG         |
|---------------------|---------|----------|-------------|
| product_id          | object  | 2,176    | Numerical   |
| category            | object  | 6        | Categorical |
| brand               | object  | 8        | Categorical |
| season              | object  | 4        | Categorical |
| size                | object  | 7        | Categorical |
| color               | object  | 11       | Numerical   |
| original_price      | float64 | 2,061    | Numerical   |
| markdown_percentage | float64 | 458      | Numerical   |
| current_price       | float64 | 2,025    | Numerical   |
| purchase_date       | object  | 273      | Numerical   |
| stock_quantity      | int64   | 51       | Numerical   |
| customer_rating     | float64 | 42       | Numerical   |
| is_returned         | bool    | 2        | Binary      |
| return_reason       | object  | 7        | Categorical |

## Variable Type Summary

- **Categorical:** 5 columns → `category`, `brand`, `season`, `size`, `return_reason`
- **Numerical:** 8 columns → `product_id`, `color`, `original_price`, `markdown_percentage`, `current_price`, `purchase_date`, `stock_quantity`, `customer_rating`
- **Binary:** 1 column → `is_returned`

## Missing Values Analysis

| Column           | Missing Values |
|------------------|---------------:|
| size             |            491 |
| customer_rating  |            362 |
| return_reason    |          1,856 |
| *(all others)*   |              0 |

---

### Key Insights

- **Dataset Size:** 2,176 records across 14 features
- **Data Quality:** Most columns are complete, with only 3 columns having missing values
- **Return Analysis:** High number of missing values in `return_reason` (1,856) suggests most items weren't returned
- **Product Diversity:** 6 categories, 8 brands, covering 4 seasons
- **Price Range:** Extensive price variation with 2,061 unique original prices