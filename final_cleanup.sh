#!/bin/bash
echo "Final cleanup of old experiment results..."

# Remove old experiment directories (not needed for paper submission)
echo "Removing old experiment result directories..."
rm -rf results/clean_rebuild/
rm -rf results/summary/
rm -rf results/trials/
rm -rf results/plots/figures/

# Remove eICU partitioned files (can be regenerated)
echo "Removing eICU partitioned cache (can be regenerated)..."
rm -rf data/cache/eicu_partitioned/

# Remove MULTI_DATASET_COMPARISON.csv (old)
rm -f results/MULTI_DATASET_COMPARISON.csv

echo ""
echo "✓ Final cleanup complete!"
echo ""
echo "=== Files Kept for Submission ==="
echo ""
echo "Essential Data (cached cohorts):"
ls -lh data/cache/*.csv

echo ""
echo "Essential Results (3 CSV files for paper):"
ls -lh results/plots/*.csv

echo ""
echo "PDF Figures:"
ls -1 paper/figures/*.pdf | wc -l
echo "figures in paper/figures/"

