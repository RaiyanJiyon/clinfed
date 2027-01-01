#!/bin/bash
while true; do
    clear
    echo "════════════════════════════════════════════════════════════"
    echo "EXPERIMENT MONITOR - 5 ROUNDS (Corrected)"
    echo "════════════════════════════════════════════════════════════"
    date
    echo ""
    
    # Check process
    if ps -p 50620 > /dev/null 2>&1; then
        echo "✓ Running (PID: 50620)"
        ps -p 50620 -o %cpu,%mem,etime | tail -1
    else
        echo "✗ Process finished or crashed"
    fi
    
    echo ""
    echo "Phase 1: External Validation"
    if [ -f "results/plots/exp_external_val_frozen_mimic_to_eicu.csv" ]; then
        ROWS=$(wc -l < results/plots/exp_external_val_frozen_mimic_to_eicu.csv)
        echo "  ✓ $((ROWS-1))/20 results"
        [ $ROWS -ge 21 ] && echo "  ✓ COMPLETE"
    else
        echo "  ⏳ Waiting..."
    fi
    
    echo ""
    echo "Phase 2: DP Sweep (longest)"
    if [ -f "results/plots/exp_dp_pareto_sweep.csv" ]; then
        ROWS=$(wc -l < results/plots/exp_dp_pareto_sweep.csv)
        echo "  ✓ $((ROWS-1))/90 results ($((100*(ROWS-1)/90))%)"
        [ $ROWS -ge 91 ] && echo "  ✓ COMPLETE"
    else
        echo "  ⏳ Waiting..."
    fi
    
    echo ""
    echo "Phase 3: Table I"
    if [ -f "results/plots/exp_table1_unified_5seed.csv" ]; then
        ROWS=$(wc -l < results/plots/exp_table1_unified_5seed.csv)
        echo "  ✓ $((ROWS-1))/30 results"
        [ $ROWS -ge 31 ] && echo "  ✓ COMPLETE"
    else
        echo "  ⏳ Waiting..."
    fi
    
    echo ""
    echo "════════════════════════════════════════════════════════════"
    echo "Press Ctrl+C to stop monitoring"
    sleep 20
done
