#!/bin/bash
echo "Cleaning up unnecessary files..."

# Remove old PNG figures
echo "Removing PNG figures (keeping only PDFs)..."
find paper/figures -name "*.png" -delete
find results/plots/figures -name "*.png" -delete 2>/dev/null || true

# Remove old/unnecessary CSV files (keep only the 3 main experiment results)
echo "Cleaning up old CSV files..."
cd results/plots
# Keep only these 3 essential files:
# - exp_table1_unified_5seed.csv
# - exp_external_val_frozen_mimic_to_eicu.csv
# - exp_dp_pareto_sweep.csv

# Remove everything else
for file in *.csv; do
    if [[ "$file" != "exp_table1_unified_5seed.csv" ]] && \
       [[ "$file" != "exp_external_val_frozen_mimic_to_eicu.csv" ]] && \
       [[ "$file" != "exp_dp_pareto_sweep.csv" ]]; then
        echo "  Removing: $file"
        rm -f "$file"
    fi
done

cd ../..

echo ""
echo "✓ Cleanup complete!"
echo ""
echo "Remaining files:"
echo "PDF Figures:"
ls -lh paper/figures/*.pdf 2>/dev/null | wc -l
echo "CSV Results:"
ls -1 results/plots/*.csv
