#!/bin/bash
# Monitor experiment progress

echo "════════════════════════════════════════════════════════════"
echo "EXPERIMENT PROGRESS MONITOR"
echo "════════════════════════════════════════════════════════════"
echo ""

# Check if process is running
PID=34359
if ps -p $PID > /dev/null; then
    echo "✓ Experiment is RUNNING (PID: $PID)"
    CPU=$(ps -p $PID -o %cpu | tail -1)
    MEM=$(ps -p $PID -o %mem | tail -1)
    TIME=$(ps -p $PID -o time | tail -1)
    echo "  CPU: ${CPU}% | Memory: ${MEM}% | Runtime: ${TIME}"
else
    echo "✗ Experiment process not found (PID: $PID)"
    echo "  May have completed or crashed - check log below"
fi

echo ""
echo "────────────────────────────────────────────────────────────"
echo "PHASE 1: External Validation (MIMIC→eICU)"
echo "────────────────────────────────────────────────────────────"

if [ -f "results/plots/exp_external_val_frozen_mimic_to_eicu.csv" ]; then
    ROWS=$(wc -l < results/plots/exp_external_val_frozen_mimic_to_eicu.csv)
    echo "✓ Output file exists: $((ROWS-1)) results"
    if [ $ROWS -ge 21 ]; then
        echo "✓ PHASE 1 COMPLETE (expected: 20 rows, got: $((ROWS-1)))"
    else
        echo "⏳ In progress: $((ROWS-1))/20 results"
    fi
else
    echo "⏳ Waiting for Phase 1 to start..."
fi

echo ""
echo "────────────────────────────────────────────────────────────"
echo "PHASE 2: DP-Privacy Sweep (longest phase)"
echo "────────────────────────────────────────────────────────────"

if [ -f "results/plots/exp_dp_pareto_sweep.csv" ]; then
    ROWS=$(wc -l < results/plots/exp_dp_pareto_sweep.csv)
    EXPECTED=91  # 3 seeds × 5 epsilons × 2 scenarios × 3 strategies + header
    echo "✓ Output file exists: $((ROWS-1)) results"
    PROGRESS=$((100 * (ROWS-1) / (EXPECTED-1)))
    echo "⏳ Progress: $((ROWS-1))/${EXPECTED} results ($PROGRESS%)"
    
    if [ $ROWS -ge $EXPECTED ]; then
        echo "✓ PHASE 2 COMPLETE"
    else
        echo "  Estimated remaining: ~$((2 * (EXPECTED - ROWS) / 15)) hours"
    fi
else
    echo "⏳ Waiting for Phase 2 to start..."
fi

echo ""
echo "────────────────────────────────────────────────────────────"
echo "PHASE 3: Unified Table I (5 seeds × 6 configs)"
echo "────────────────────────────────────────────────────────────"

if [ -f "results/plots/exp_table1_unified_5seed.csv" ]; then
    ROWS=$(wc -l < results/plots/exp_table1_unified_5seed.csv)
    EXPECTED=31  # 5 seeds × 6 configs + header
    echo "✓ Output file exists: $((ROWS-1)) results"
    
    if [ $ROWS -ge $EXPECTED ]; then
        echo "✓ PHASE 3 COMPLETE (expected: 30 rows, got: $((ROWS-1)))"
    else
        echo "⏳ In progress: $((ROWS-1))/30 results"
    fi
else
    echo "⏳ Waiting for Phase 3 to start..."
fi

echo ""
echo "────────────────────────────────────────────────────────────"
echo "FIGURES"
echo "────────────────────────────────────────────────────────────"

if [ -f "paper/figures/figure_dp_pareto.pdf" ]; then
    SIZE=$(du -h paper/figures/figure_dp_pareto.pdf | cut -f1)
    echo "✓ figure_dp_pareto.pdf generated ($SIZE)"
else
    echo "⏳ Waiting for DP Pareto figure..."
fi

echo ""
echo "────────────────────────────────────────────────────────────"
echo "RECENT LOG OUTPUT (last 20 lines)"
echo "────────────────────────────────────────────────────────────"
tail -20 experiment_run.log 2>/dev/null || echo "(log file empty or buffered)"

echo ""
echo "════════════════════════════════════════════════════════════"
echo "Run again: ./check_progress.sh"
echo "Stop experiment: kill $PID"
echo "════════════════════════════════════════════════════════════"
