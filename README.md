# Enhanced Schema Application

A powerful system for standardizing and applying schemas to retail product data. This tool helps normalize inconsistent attribute names, handle missing values, and create standardized data formats across different product categories.

## Overview

The Enhanced Schema Application is designed to solve common issues in retail product data:

1. **Inconsistent attribute naming** - Different data sources use different naming conventions (e.g., `productName` vs. `product_name`, `imageurl0` vs. `image_url0`).

2. **Missing or invalid values** - NaN values and other missing data need proper handling for downstream processing.

3. **Varying data structures** - Products across different categories have different attributes but need consistent formatting.

## Core Components

This system consists of several key components:

### 1. Schema Standardizer (`src/utils/schema_standardizer.py`)

- Standardizes attribute names to consistent snake_case format
- Implements word splitting algorithm for concatenated words
- Maps common attribute variants to standard names
- Converts NaN values to proper nulls

### 2. Schema Applier (`src/schema_application/schema_applier.py`)

- Applies appropriate schema based on product category
- Uses NLP techniques for improved attribute mapping
- Handles type conversion and validation
- Ensures consistent data format in output

### 3. Schema Update Script (`update_schemas.py`)

- Updates all schema files with standardized attribute names
- Generates detailed report of changes made
- Processes sample data files
- Clears output directory when requested

### 4. Category Matcher (`src/schema_application/category_matcher.py`)

- Matches products to the correct schema based on their category
- Uses a combination of exact, fuzzy, and NLP-based matching
- Handles ambiguous or missing category information

## Installation and Setup

1. **Clone the repository**:
```bash
git clone <repository-url>
cd enhanced-schema-application
```

2. **Install dependencies**:
```bash
pip install -r requirements.txt
```

3. **Verify installation**:
```bash
python test_installation.py
```

## Usage

### Schema Standardization

Standardize all schema files to use consistent attribute naming:

```bash
python update_schemas.py --schema-dir schemas --clear-output
```

This will:
- Process all schema files in the `schemas` directory
- Create backups of the original files (with `.bak` extension)
- Generate a report of all changes made in `schema_update_report.md`
- Clear the output directory if requested

### Process Test Data

To apply a schema to test data:

```bash
python src/schema_application/schema_applier.py schemas --sample output/test_data.json --output output/standardized_test_data.json --clear-output
```

This will:
- Apply the appropriate schema based on the product's category
- Standardize all attribute names
- Convert values to the correct types
- Write the standardized data to the output file
- Clear any existing output file if requested (with `--clear-output`)
- Clear the entire output directory if needed (with `--clear-all`)

### Batch Processing

For processing multiple products:

```bash
python src/schema_application/main.py --input your_data.csv --output processed_data.csv --workers 4
```

## Standardized Naming Convention

All attributes follow these naming rules:
- Use snake_case (lowercase with underscores separating words)
- Common attributes like product names, images, and prices use consistent names
- Special characters are removed from attribute names

### Key Standardizations

| Original Variations | Standardized Name |
|---------------------|-------------------|
| `name`, `productName`, `product_name`, `title` | `product_name` |
| `imageurl0`, `image0` | `image_url0` |
| `description`, `productDescription` | `product_description` |
| `shortDescription` | `short_description` |
| `price`, `priceAmount` | `price` |
| `color`, `colour` | `color` |

## Word Splitting Algorithm

The system includes an advanced word splitting algorithm that correctly handles concatenated words like:

- `numberofpieces` → `number_of_pieces`
- `assembledlength` → `assembled_length`
- `productwidth` → `product_width` 
- `itemheight` → `item_height`
- `warrantyinformation` → `warranty_information`

## Implementation Notes

1. **Backward Compatibility**: The system maintains backward compatibility by recognizing both old and new attribute names.

2. **Performance Optimization**: Various optimizations reduce processing time, including early mapping checks and caching.

3. **Error Handling**: Robust error handling ensures graceful failure and helpful error messages.

4. **Output Clearing**: Use the `--clear-output` or `--clear-all` flags to remove output files between runs.

## Troubleshooting

If you encounter any issues:

1. **Check Schema Backups**: Original schemas are backed up with `.bak` extension and can be restored if needed.

2. **Review the Report**: The `schema_update_report.md` file contains detailed information about all changes made.

3. **Log Analysis**: The scripts generate detailed logs that can help identify issues.

4. **UI Issues**: If a UI displays incorrect data, ensure it's looking for attributes with the standardized names.

## Contributing

1. Fork the repository
2. Create a feature branch (`git checkout -b feature/your-feature`)
3. Make your changes
4. Commit your changes (`git commit -m 'Add some feature'`)
5. Push to the branch (`git push origin feature/your-feature`)
6. Open a Pull Request

## License

[Specify your license here]
